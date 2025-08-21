# Brain MRI FLAIR Segmentation (Mask R-CNN + EfficientViT-FPN)

> Instance segmentation of FLAIR abnormalities from brain MR images (LGG) using a custom **EfficientViT** backbone + **FPN** inside **Mask R-CNN**, trained end-to-end with Albumentations, mixed scheduling (warmup + exponential decay), and optional ONNX export.

---

## 🧠 Dataset

This project uses the **LGG MRI Segmentation** dataset:

- **Source:** The Cancer Imaging Archive (TCIA), TCGA Lower-Grade Glioma (LGG)
- **Content:** 110 patients with FLAIR sequences and manual abnormality masks
- **Kaggle:** [https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation)
- **Genomics paper:** _Comprehensive, Integrative Genomic Analysis of Diffuse Lower-Grade Gliomas_ (NEJM)

  - [https://www.nejm.org/doi/full/10.1056/NEJMoa1402121](https://www.nejm.org/doi/full/10.1056/NEJMoa1402121)

### Expected on-disk layout

The loader scans `kaggle_3m/` recursively and pairs each image with a mask by filename:

```
kaggle_3m/
└─ .../example_01.tif
└─ .../example_01_mask.tif      # same name, with `_mask.tif` suffix
```

Only `.tif` files are used in this script. Images may be grayscale or RGB; masks are binarized internally.

---

## ✨ Highlights

- **Model:** `Mask R-CNN` with a **custom EfficientViT-B2** backbone (head removed, stage-3 blocks ablated) + **FPN**
- **Anchors:** Compact, custom sizes tuned for lesion scales
- **Transforms:** Strong Albumentations pipeline (flip, color jitter, gamma, motion blur, optical distortion, affine)
- **Targets:** Automatic instance masks via connected components + bounding boxes per instance
- **Scheduler:** Warmup + exponential decay (+ optional cyclic modulation)
- **Metrics:** Optimizes model’s native multi-loss (RPN + ROI cls/reg + mask)
- **ONNX:** One-line export utility for deployment

---

## 🔧 Requirements

- Python 3.10+
- PyTorch and TorchVision (CUDA recommended)
- Albumentations + OpenCV
- timm
- tqdm

```bash
pip install -r requirements.txt
```

---

## 🚀 Quick Start

1. **Clone and enter the project**

```bash
git clone https://github.com/anto18671/brain-mri-segmentation
cd brain-mri-segmentation
```

2. **Place data**

Put the LGG dataset under `kaggle_3m/` (or edit `ROOT_PATH` in `train.py`).

3. **Run training**

```bash
python train.py
```

Defaults:

- Train/Val split = 90/10
- Image size = `432×768`
- Batch size = `6`
- Epochs = `20`
- Optimizer = `AdamW(lr=7.25e-5, weight_decay=1e-2)`
- Scheduler = `WarmupExponentialLR` (128 warmup steps, per-step exponential decay)

---

## 🧱 Project Structure

```
train.py                     # Full training/validation script
```

Key components inside `train.py`:

- **`BrainDataset`**
  Loads paired `(image, mask)`, applies Albumentations, returns tensors.

- **`BrainModel`**

  - `CustomBackbone`: EfficientViT-B2 from `timm`, head removed, stage-3 blocks ablated.
  - `BackboneWithFPN`: Wraps backbone with `FeaturePyramidNetwork`.
  - `Mask R-CNN`: Custom anchors, thresholds, and predictors (2 classes: background + lesion).

- **`WarmupExponentialLR`**
  Cosine warmup to initial LR, then per-step exponential decay with optional sinusoidal cycling.

- **`save_model_to_onnx`**
  Exports the inference graph with `input -> boxes/labels/scores`.

---

## 🧩 Data & Targets

- **Input images:**
  Grayscale images are upgraded to 3-channel RGB. Values are normalized via `ToFloat(max_value=255.0)`.

- **Masks → Instances:**
  Binary masks are split into connected components. Each component:

  - becomes an instance mask
  - yields a bounding box
  - is assigned class label `1` (lesion)

> Very small components (`< 8` pixels) are ignored to reduce noise.

---

## 🎛️ Transforms

**Train:**

- Horizontal/Vertical flips
- ColorJitter (mild)
- RandomGamma
- MotionBlur
- OpticalDistortion
- Affine (translate/scale/rotate)
- ToGray(p=0.1)
- ToFloat → ToTensorV2

**Validation:**

- ToFloat → ToTensorV2

---

## 🏗️ Model Details

- **Backbone:** `timm.create_model('efficientvit_b2', pretrained=True, num_classes=2)`

  - Head deleted (`del self.efficientvit.head`)
  - Stage 3 ablated (removes specific blocks for a leaner feature extractor)

- **FPN Inputs:** channels `[96, 192]` from selected stages → FPN out `96`

- **Anchors:** two scales per level, single aspect ratio

  ```python
  ORIGINAL_BOXES_SIZE = [13, 19, 25]
  SAFE_BOX_SIZE = [v + 4 for v in ORIGINAL_BOXES_SIZE]    # [17, 23, 29]
  ANCHORS_SIZE = ([v // 2 for v in SAFE_BOX_SIZE],        # [8, 11, 14]
                  [v // 1 for v in SAFE_BOX_SIZE])        # [17, 23, 29]
  aspect_ratios = ([1.0], [1.0], [1.0]) * 2               # match FPN maps
  ```

- **ROI Heads:**

  - `FastRCNNPredictor` with 2 classes
  - `MaskRCNNPredictor` with 2 classes

- **Key thresholds:**

  - `box_detections_per_img=120`
  - `box_nms_thresh=0.2`
  - `box_score_thresh=0.275`
  - `rpn_nms_thresh=0.75`

---

## 📈 Training & Validation Loop

- Batches are collated as `List[Tensor]` for images and masks.
- Targets are created **on the fly** from masks.
- The model returns a dict of losses (RPN, classification, regression, mask); we sum them and backprop.
- Validation reuses the same target-building logic and reports mean loss per epoch.

Sample epoch log:

```
Epoch 1/20 [Train]: ... avg_loss=1.105, lr=7.11e-05
Epoch [1/20] Training Loss: 1.105395
Epoch 1/20 [Valid]: ... val_loss=1.087
Epoch [1/20] Validation Loss: 1.087123
```

---

## 🧪 Inference

The model’s `forward(images)` returns predictions:

- `boxes`: `[N, 4]`
- `labels`: `[N]`
- `scores`: `[N]`
- `masks`: `[N, 1, H, W]` (threshold to obtain binary masks)

Minimal example (pseudo):

```python
model.eval()
with torch.no_grad():
    outputs = model([image_tensor.cuda()])
```

---

## 📦 ONNX Export

Use the helper to export the current weights to ONNX for deployment:

```python
save_model_to_onnx(model, "brain_maskrcnn_efficientvit.onnx")
```

It produces outputs: `boxes`, `labels`, `scores` for a dummy forward pass.

---

## ⚙️ Configuration Quick Reference

| Setting          | Value/Notes                           |
| ---------------- | ------------------------------------- |
| Input size       | 3×432×768                             |
| Classes          | 2 (background, lesion)                |
| Batch size       | 6                                     |
| Epochs           | 20                                    |
| Optimizer        | AdamW (7.25e-5, wd=1e-2)              |
| Scheduler        | Warmup 128 steps → per-step exp decay |
| Train/Val split  | 0.9 / 0.1 (file-based shuffle)        |
| Mask → Instances | Connected components, min size 8 px   |
| Anchors          | Two scales per level, AR=1.0          |

---

## 🧯 Troubleshooting

- **`AttributeError: 'list' object has no attribute 'values'` during validation**
  Ensure you are summing a **dict** of losses, not a list. In this script:

  ```python
  loss_dict = model.forward_train(images_valid, targets)
  losses = sum(loss for loss in loss_dict.values())
  ```

  If you modified the code and now return a list, either convert it back to a dict or sum the list directly.

- **No valid targets in a batch**
  The loop skips batches where no instances are found. If this happens often, verify your mask filenames and binarization.

- **CUDA OOM**
  Reduce `batch_size`, image size, or disable some augmentations. You can also set `torch.backends.cudnn.benchmark = False` for more deterministic memory.

- **Fewer detections than expected**
  Try increasing `box_detections_per_img` or relaxing `box_score_thresh` slightly.

---

## 📜 Citations & Acknowledgments

- Buda, M. (LGG MRI Segmentation), Kaggle Dataset: [https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation)
- Brennan et al., NEJM (2015): [https://www.nejm.org/doi/full/10.1056/NEJMoa1402121](https://www.nejm.org/doi/full/10.1056/NEJMoa1402121)
- PyTorch & TorchVision Mask R-CNN reference implementations
- `timm` EfficientViT models

---

## 🪪 License

This repository is for research and educational use. See the full license here: **[LICENSE](LICENSE)**.
