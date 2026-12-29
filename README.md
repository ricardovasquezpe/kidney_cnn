# KidneyCNN — Kidney Stone Classification and Localization in Ultrasound

KidneyCNN is a PyTorch research project that asks two questions about an ultrasound image. Does it contain a kidney stone? If so, where is it? A multi-task convolutional neural network (CNN) predicts a class and a single location. A separate CNN helps identify measurement annotations during dataset preparation.

**V6 made fewer classification errors. V7 localized stones more accurately on average.** On the same internal test split, V6 misclassified 2 of 398 images and V7 misclassified 7. On the 39 images with usable reference coordinates, V7 reduced mean localization error by 8.37 pixels (17.1%) relative to V6.

This is an exploratory project. It has not been clinically validated for diagnosis.

## Internal test results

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

The kidney classifier receives normal images and stone images labeled as unannotated. For example, `Stone_2804_non_annoted.JPG` is an input, while `Stone_2804_annoted.JPG` supplies a reference for localization. The filenames follow the spelling used in the notebooks.

Of the 343 stone training images, 198 have an annotated counterpart and 145 are unpaired. The pipeline estimates a marker center from the median coordinates of changed pixels after excluding peripheral regions. It filters out widely dispersed differences and points inside the masked margins. All 343 images contribute to classification, and 195 also contribute to localization.

## Model and training

The preprocessing pipeline converts images to grayscale, masks 80 pixels on each side and standardizes each image to zero mean and unit standard deviation. Three convolutional blocks with 16, 32 and 64 filters feed two prediction heads. One predicts the class and the other estimates normalized x and y coordinates.

Training combines weighted cross-entropy for classification with five times the mean squared error for localization. Only samples with usable coordinates contribute to the second term. The notebook trains for 20 epochs with batches of 16 and saves the checkpoint with the highest validation balanced accuracy. Lower validation localization error breaks ties.

### Augmentation experiment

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
| [04 · Kidney classifier](notebooks/04_kidney_classifier.ipynb) | Prepare the splits, train the multi-task CNN, evaluate both outputs and inspect Grad-CAM maps. |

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
4. Trained weights live in [models/](models/). Notebook 03 reads and writes [annotation_cnn.pth](models/annotation_cnn.pth). Notebook 04 defaults to [kidney_cnn_v8.pth](models/kidney_cnn_v8.pth). Set `model_path` to another checkpoint, such as `Path("../models/kidney_cnn_v6.pth")`, to evaluate that version. Choose a new filename before training to preserve existing weights.

## Interpretation and limitations

- Grad-CAM highlights regions associated with the classification score. The localization head produces a separate point prediction. Some maps highlight image borders or scanner markings, so high accuracy alone cannot establish that the classifier uses stone features.
- Reference points are estimates derived from image differences. A single point cannot represent multiple stones. The 39 test references have not undergone independent clinical review.
- Splitting by image leaves potential overlap between patients or studies. Repeated comparisons on the same test set also limit conclusions about generalization. A stronger evaluation would use a fresh, patient-separated external dataset.
- The optional `predict_images` cell currently blurs 65 pixels on each side, while training and internal evaluation mask 80 pixels. Align these preprocessing steps before comparing predictions on new images with the reported results.

## Author

Ricardo Edgar Vásquez Pérez · Software Engineer and Technical Lead · [Personal website](https://ricardovasquezpe.github.io/)
