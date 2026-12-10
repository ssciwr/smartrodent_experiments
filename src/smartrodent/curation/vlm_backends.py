"""Backends that answer a vision-language model prompt per image.

Bare backend names in a filter configuration (``VLMFilter.from_yaml``) resolve
against this module.
"""

import base64
import gc
import logging
from abc import abstractmethod
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Protocol, cast, runtime_checkable

import ollama
import torch
from pydantic import validate_call
from tqdm.auto import tqdm

from smartrodent.core.config.settings import Count, Flag, Name, Nonblank


@runtime_checkable
class VLMBackend(Protocol):
    """A vision-language model that answers one prompt per image."""

    @abstractmethod
    def generate(
        self,
        image_paths: Sequence[Path],
        *,
        system_prompt: str,
        prompt: str,
        schema: dict[str, Any],
    ) -> list[str | None]:
        """Answer the prompt for each image, constrained to the JSON schema.

        Args:
            image_paths: On-disk images, each answered separately.
            system_prompt: System prompt sent with every image.
            prompt: User prompt sent with every image.
            schema: JSON schema the backend enforces on every answer.

        Returns:
            One raw answer per image, in input order; None if none was generated.
        """
        ...

    @abstractmethod
    def close(self) -> None:
        """Release the model; a later ``generate`` may load it again."""
        ...


class OllamaBackend(VLMBackend):
    """Generate answers through a running Ollama server.

    Args:
        model: Ollama model name.
        pull_model: Whether to download the model when the backend is created.
        num_workers: Number of concurrent requests.
        options: Ollama generation options (e.g. ``temperature``), passed as given.
    """

    @validate_call
    def __init__(
        self,
        *,
        model: Nonblank,
        pull_model: Flag = True,
        num_workers: Count = 1,
        options: dict[Name, Any] | None = None,
    ):
        self.model = model
        self.num_workers = num_workers
        self.options = {} if options is None else dict(options)
        self.client = ollama.Client()
        self.logger = logging.getLogger(__name__)
        self._closed = False
        if pull_model:
            self.logger.info(
                "Model download result: %s", self.client.pull(model, stream=False)
            )

    def generate(
        self,
        image_paths: Sequence[Path],
        *,
        system_prompt: str,
        prompt: str,
        schema: dict[str, Any],
    ) -> list[str | None]:
        """Answer each image with one request, keeping the input order.

        Args:
            image_paths: On-disk images, each answered separately.
            system_prompt: System prompt sent with every image.
            prompt: User prompt sent with every image.
            schema: JSON schema, passed as Ollama's structured-output ``format``.

        Returns:
            One raw answer per image, in input order.
        """
        # A later close() must unload the model again after it was reloaded here.
        self._closed = False

        def answer(path: Path) -> str:
            encoded = base64.b64encode(Path(path).read_bytes()).decode("utf-8")
            return self.client.generate(
                model=self.model,
                system=system_prompt,
                prompt=prompt,
                images=[encoded],
                format=schema,
                stream=False,
                think=False,
                options=dict(self.options),
            ).response

        progress = {"total": len(image_paths), "desc": "Ollama filtering images"}
        if self.num_workers > 1:
            with ThreadPoolExecutor(max_workers=self.num_workers) as pool:
                return list(tqdm(pool.map(answer, image_paths), **progress))
        else:
            return [answer(path) for path in tqdm(image_paths, **progress)]

    def close(self) -> None:
        """Unload the model, leaving the externally managed server running."""
        if self._closed:
            return
        try:
            self.client.generate(model=self.model, keep_alive=0)
        except (ollama.ResponseError, ConnectionError):
            # Unloading is cleanup; failing it must not hide the filter's result.
            self.logger.warning(
                "Could not unload Ollama model %s", self.model, exc_info=True
            )
        else:
            self._closed = True


class VllmBackend(VLMBackend):
    """Generate answers in batches with a local vLLM engine, loaded on first use.

    Args:
        model: Name or path of the vLLM model.
        batch_size: Number of images per engine request.
        engine: Keyword arguments for ``vllm.LLM`` (e.g. ``gpu_memory_utilization``,
            ``max_model_len``), passed as given.
        sampling: Keyword arguments for ``vllm.SamplingParams`` (e.g.
            ``temperature``, ``max_tokens``), passed as given.

    Raises:
        ValueError: ``engine`` or ``sampling`` sets an argument the backend supplies.
    """

    @validate_call
    def __init__(
        self,
        *,
        model: Nonblank,
        batch_size: Count = 64,
        engine: dict[Name, Any] | None = None,
        sampling: dict[Name, Any] | None = None,
    ):
        self.engine = {} if engine is None else dict(engine)
        self.sampling = {} if sampling is None else dict(sampling)
        supplied = {
            "engine": {"model", "limit_mm_per_prompt"} & set(self.engine),
            "sampling": {"structured_outputs"} & set(self.sampling),
        }
        for section, collisions in supplied.items():
            if collisions:
                raise ValueError(
                    f"{section} may not set {sorted(collisions)}; the backend does"
                )
        self.model = model
        self.batch_size = batch_size
        self.logger = logging.getLogger(__name__)
        self._llm: Any = None

    def generate(
        self,
        image_paths: Sequence[Path],
        *,
        system_prompt: str,
        prompt: str,
        schema: dict[str, Any],
    ) -> list[str | None]:
        """Answer the images in batches, keeping the input order.

        Args:
            image_paths: On-disk images; no engine is loaded when there are none.
            system_prompt: System prompt sent with every image.
            prompt: User prompt sent with every image.
            schema: JSON schema enforced through vLLM's structured outputs.

        Returns:
            One raw answer per image, in input order.
        """
        if not image_paths:
            return []
        # Imported here: vLLM is an optional, GPU-only dependency.
        from vllm import LLM, SamplingParams
        from vllm.sampling_params import StructuredOutputsParams

        if self._llm is None:
            self._llm = LLM(
                model=self.model, limit_mm_per_prompt={"image": 1}, **self.engine
            )
        sampling_params = SamplingParams(
            **self.sampling, structured_outputs=StructuredOutputsParams(json=schema)
        )
        answers = []
        for start in tqdm(
            range(0, len(image_paths), self.batch_size), desc="vLLM filtering images"
        ):
            conversations = [
                self._conversation(path, system_prompt, prompt)
                for path in image_paths[start : start + self.batch_size]
            ]
            outputs = self._llm.chat(
                cast(Any, conversations),
                sampling_params=sampling_params,
                use_tqdm=False,
            )
            answers.extend(output.outputs[0].text for output in outputs)
        return answers

    @staticmethod
    def _conversation(path: Path, system_prompt: str, prompt: str) -> list[dict]:
        """Build the chat messages for one image, sent inline as a data URL."""
        suffix = Path(path).suffix.lower().lstrip(".") or "jpeg"
        mime = "jpeg" if suffix == "jpg" else suffix
        encoded = base64.b64encode(Path(path).read_bytes()).decode("utf-8")
        return [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/{mime};base64,{encoded}"},
                    },
                    {"type": "text", "text": prompt},
                ],
            },
        ]

    def close(self) -> None:
        """Shut down the engine and release its GPU memory."""
        if self._llm is None:
            return
        try:
            # Older vLLM engines have no shutdown(); dropping the reference suffices.
            shutdown = getattr(self._llm.llm_engine, "shutdown", None)
            if callable(shutdown):
                shutdown()
        except Exception:
            # Cleanup must not hide the filter's own result or error; vLLM raises
            # backend-specific errors here that this module cannot enumerate.
            self.logger.warning("Could not shut down vLLM engine", exc_info=True)
        finally:
            self._llm = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
