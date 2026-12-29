# KidneyCNN — Kidney Stone Classification in Ultrasound

KidneyCNN V11 uses a PyTorch CNN to classify ultrasound images as `normal` or `stone`. A separate CNN helps identify measurement annotations during dataset preparation. Earlier versions also estimated stone coordinates. The results below describe those earlier experiments.

**V6 made fewer classification errors. V7 localized stones more accurately on average.** On the same internal test split, V6 misclassified 2 of 398 images and V7 misclassified 7. On the 39 images with usable reference coordinates, V7 reduced mean localization error by 8.37 pixels (17.1%) relative to V6.

This is an exploratory project. It has not been clinically validated for diagnosis.

## Historical internal test results (V4, V6 and V7)

The test set contains 73 images labeled `stone` and 325 labeled `normal`. Classification metrics use all 398 images. Localization metrics measure the Euclidean distance from the predicted point to the reference point on a 512 × 512 image. Lower distances are better.

| Metric | V4 baseline | V6 | V7 |
|---|---:|---:|---:|
| Accuracy | 98.74% | **99.50%** | 98.24% |
| Sensitivity | **98.63%** | **98.63%** | 95.89% |
| Specificity | 98.77% | **99.69%** | 98.77% |
| Balanced accuracy | 98.70% | **99.16%** | 97.33% |
| False positives | 4 | **1** | 4 |
| False negatives | **1** | **1** | 3 |
| Mean localization error | **40.56 px** | 48.94 px | 40.57 px |
| Median localization error | **33.90 px** | 46.41 px | 38.79 px |

V7 brought mean localization error back to within 0.01 px of V4. V4 still had the lowest median error. On validation, V6 and V7 both reached 99.75% accuracy, so the difference in test accuracy was not apparent during model selection.

## Dataset and annotation handling

The classifier uses 2,656 original images after preprocessing. The notebook shuffles each class separately with seed 42 and splits the images approximately 70/15/15.

| Split | Normal | Stone | Total | Stone images with usable coordinates |
|---|---:|---:|---:|---:|
| Training | 1,516 | 343 | 1,859 | 195 |
| Validation | 325 | 74 | 399 | 48 |
| Test | 325 | 73 | 398 | 39 |
| **Total** | **2,166** | **490** | **2,656** | **282** |

V11 uses normal images and stone images labeled as unannotated, including those without an annotated counterpart. It ignores measurement coordinates. The last column above describes the historical reference data.

Earlier multi-task experiments used 195 of the 343 stone training images for localization. The reference points came from pixel differences between paired images.

## Model and training

V11 converts images to grayscale, masks the ultrasound field with OpenCV and standardizes each image. Each epoch includes original images and one random variant per image with rotation, scaling, translation and optional edge smoothing or trimming. Validation and test use the same masking and normalization without augmentation.

The CNN uses three convolutional blocks with 16, 32 and 64 filters and a single classification head. Training uses weighted cross-entropy, batches of 16 and 20 epochs. The notebook saves the highest validation balanced accuracy, breaking ties with lower validation loss.

### Historical augmentation experiment (V6 and V7)

Each epoch includes the original images and randomly transformed copies generated in memory. Rotation (±10°), scaling (0.95–1.05) and translation (±5%) also transform the reference coordinates. The notebook recalculates class weights from the resulting sample counts. Validation and test images receive no random augmentation.

| Version | Samples per normal image | Samples per stone image | Training samples per epoch |
|---|---:|---:|---:|
| V6 | 1 original + 1 variant | 1 original + 1 variant | 3,718 |
| V7 | 1 original + 1 variant | 1 original + 7 variants | 5,776 |

V7 increases the number of training examples per epoch while keeping the same 343 original stone images. The comparison reflects both the change in sampling and the recalculated class weights.

## Notebook workflow

| Notebook | Purpose |
|---|---|
| [01 · Validate images](notebooks/01_validate_images.ipynb) | Check file integrity, inspect samples, identify duplicates and compare brightness, contrast and sharpness. |
| [02 · Process images](notebooks/02_process_images.ipynb) | Remove duplicates, pair annotated and unannotated images, and cluster remaining images by appearance. |
| [03 · Annotation classifier](notebooks/03_annotation_classifier.ipynb) | Train a separate CNN to identify measurement annotations. It classified 115 of 116 internal test images correctly (99.14%). |
| [04 · Kidney classifier](notebooks/04_kidney_classifier.ipynb) | Train and evaluate V11, inspect Grad-CAM maps and classify new images. |

Shared image-processing functions live in [utils.py](notebooks/utils.py).

## Running locally

From the repository root on macOS or Linux, create a virtual environment and install the [pinned dependencies](requirements.txt).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

1. Supply your own dataset under `dataset/normal/` and `dataset/stone/`. The images are excluded from Git. Optional images for manual prediction go in `dataset/real/`.
2. Open the notebooks in VS Code, select the virtual environment as the kernel and use `notebooks/` as the working directory. The training code uses Apple MPS when available and otherwise runs on CPU.
3. Follow the notebooks in order for raw data. **Work on a copy.** Notebooks 02 and 03 include cells that permanently delete duplicates or rename files. For an already prepared dataset with the expected filenames, start at notebook 04.
4. Notebook 04 saves the V11 weights to `models/kidney_cnn_v11.pth` during training. Older multi-task checkpoints have an extra prediction head and require their original architecture.

## Interpretation and limitations

- Grad-CAM highlights regions associated with the predicted class. These maps cannot establish that the classifier uses stone features.
- Reference points are estimates derived from image differences. A single point cannot represent multiple stones. The 39 test references have not undergone independent clinical review.
- Splitting by image leaves potential overlap between patients or studies. Repeated comparisons on the same test set also limit conclusions about generalization. A stronger evaluation would use a fresh, patient-separated external dataset.
- The automatic mask can retain text inside the ultrasound field or remove dark regions. Check its behavior on new devices.

## Author

Ricardo Edgar Vásquez Pérez · Software Engineer and Technical Lead · [Personal website](https://ricardovasquezpe.github.io/)
