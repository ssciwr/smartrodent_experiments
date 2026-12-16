# Augmentation hypothesis: the classifier reads background as a species cue

## Summary

The crop classifier calls a house mouse a brown rat when the crop is tight, and a house mouse when there is more background around it. The hypothesis is that mice are less compact than rats, so their bounding boxes hold more background, and the model learned that as a cue. Training augmentation never varies this in the zoom-out direction.

**Status: untested on the training data.** All measurements below come from a single photo.

## Observation

- Image: `tests/data/rodent.jpg` in `sentinel-rat-ml-pipeline`, a house mouse, 500×375 px.
- Classifier: `rodent-classifier-yolo-m-224` (YOLO26m-cls, 20 classes), from `runs_old/yolo_classify_reduced/full_data_classifier_m_224/weights/best.pt`.
- Detector box (`rodent-detector-yolo-n-640`): pixels (121, 126) to (351, 261), so 230×135.

| Classifier input | House mouse | Brown rat |
|---|---|---|
| Whole image | 0.78 | 0.03 |
| Detector crop | 0.00 | 1.00 |

## Hypothesis

Mice have a long tail and a stretched-out body, rats are more compact. A tight box around a mouse therefore holds more background than a tight box around a rat. The model has learned "much background around the animal" as evidence for mouse and "animal fills the frame" as evidence for rat.

## Evidence

### What changes the prediction

**Amount of background.** Crop padded to a square with grey, so every part of the mouse is visible, then given a grey border:

| Padded crop spans this much of the width | House mouse | Brown rat |
|---|---|---|
| 100% | 0.10 | 0.87 |
| 80% | 0.92 | 0.04 |
| 65% | 0.81 | 0.01 |
| 50% | 0.17 | 0.00 |
| 40% | 0.09 | 0.00 |

At 50% and below, house mouse drops again without brown rat returning, so too much border hurts too.

**Margin of real background around the box** (still center-cropped by the preprocessing):

| Margin per side | House mouse | Brown rat |
|---|---|---|
| 0% | 0.00 | 1.00 |
| 10% | 0.00 | 1.00 |
| 25% | 0.03 | 0.96 |
| 50% | 0.49 | 0.42 |

**The center crop.** The preprocessing resizes the shorter side to 224 and keeps the middle square. On this wide box that cuts off snout, eye and part of the tail. Greying out those same parts in the whole image drops house mouse from 0.78 to 0.16 (brown rat rises to 0.15).

Keeping all parts is not enough on its own:

| Variant with the whole mouse visible | House mouse | Brown rat |
|---|---|---|
| Crop stretched to a square | 0.03 | 0.97 |
| Crop padded to a square (grey) | 0.10 | 0.87 |
| Square cut around the box, real background | 0.32 | 0.63 |

### What was ruled out

- **Export or service bug:** Ultralytics running `best.pt` gives the same numbers as the ONNX bundle.
- **Normalization:** the model was trained with mean 0 and std 1, which the bundle matches. With ImageNet or 0.5 normalization the crop is still brown rat (0.82 and 0.98).
- **Border color:** eight colors tried (black, three greys, white, image mean, green, brown). At 100% width seven say brown rat and green is a toss-up (0.50 / 0.48). At 80% all say house mouse (0.86–0.99), at 65% too (0.63–0.86).
- **Color of the crop:** grayscale still gives brown rat (0.87). Changing saturation (×0.5, ×1.5) or brightness (×0.5 to ×1.25) leaves it at 0.99 or higher.
- **Resolution and blur:** brown rat down to 32 px wide (0.73). Only a Gaussian blur of radius 6 flips it.

## What the training does now

From the run's `args.yaml`, with behaviour read from the Ultralytics 8.4.231 source (the model was trained with 8.4.102):

- **Random resized crop, `scale: 0.5`:** keeps 50–100% of the image area. It only zooms in, so the model never sees an animal with more background than its original crop has.
- **`auto_augment: randaugment`:** already includes rotation, shear, translation, brightness, saturation and contrast. It does not change hue.
- **HSV jitter (`hsv_h`, `hsv_s`, `hsv_v`): not applied.** For classification, Ultralytics drops it whenever `auto_augment` is set. Set `auto_augment: null` to use it.

More rotation or shear is unlikely to help much, since neither changes the amount of background in a targeted way.

## Proposed steps

### 1. Confirm the bias

Run the validation images of the mouse and rat classes through the current model twice: as they are, and with a grey border so the image spans 80% of the width. If rat predictions often turn into mouse predictions, the bias is real. Keep the numbers as the baseline.

Also worth measuring: how much of its bounding box the animal fills, per class. This needs segmentation masks or a hand-checked sample.

### 2. Random margins when cutting the crops

When cutting training crops from the original images, widen each box by a random 0–30%, for all classes. The amount of background then says nothing about the species. This adds real background, which no transform can do, because a transform only sees the crop.

### 3. Pad to square instead of center-cropping

This keeps tail and head, so body shape stays usable. It works with built-in torchvision transforms, so it travels with the ONNX bundle (`config.yaml`):

```yaml
preprocessing:
  - name: Resize
    args: [null]
    kwargs: {max_size: 224}   # longer side to 224
  - name: CenterCrop
    args: [224]               # pads the shorter side with black
  - name: PILToTensor
  - name: ToDtype
    args: [float32]
    kwargs: {scale: true}
```

Training must use the same two geometric steps. With the current model this does not help (black padding still gives brown rat, 0.82), so it needs retraining.

Limitation: extremely thin crops (e.g. 1×300 px) raise an error because the short side rounds to zero.

### 4. Random zoom-out in training

A cheaper alternative or complement to step 2, using a solid fill instead of real background:

```python
from torchvision.transforms import v2

train_geometry = v2.Compose(
    [
        v2.Resize(size=None, max_size=224),
        v2.CenterCrop(224),
        v2.RandomZoomOut(fill=0, side_range=(1.0, 1.5), p=0.5),  # training only
        v2.Resize((224, 224)),
    ]
)
```

`fill=0` matches the black padding. `side_range=(1.0, 1.5)` lets the image span 67–100% of the width, the range where the table above looks healthy.

Ultralytics cannot be configured this way through its training YAML. It needs a custom trainer that replaces its transforms, including the zoom-in random crop.
