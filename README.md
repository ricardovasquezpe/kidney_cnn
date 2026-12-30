# KidneyCNN — Renal Calculi Detection and Localization in Ultrasound Images

I started this project to learn how to train a convolutional neural network in PyTorch. My first goal was to classify kidney ultrasounds as `normal` or `stone`. Once the classifier started getting almost every test image right, I wanted to know what it was actually picking up.

Two things made me question the results. Some scans appeared several times with small changes in brightness or position. Others had measurement markers pointing directly at the stone. Even after I removed marked images from the classifier input, some Grad-CAM maps still highlighted the depth scale or the edge of the scan.

That led to a second experiment. Given an ultrasound known to contain a stone, could a separate CNN find the spot marked on the original scan?

## Preparing the images

I started with 9,416 images. I checked that the files could be decoded, compared brightness, contrast and sharpness across classes, and used SHA-256 hashes to find identical files. To catch near-duplicates, I compared grayscale thumbnails and checked likely matches at full resolution using pixel correlation.

The most useful duplicates were pairs of the same scan with and without measurement markers. I kept both versions. The unmarked image goes into the model. Comparing it with the marked version gives me an estimate of the measurement center. I also trained a small CNN to help sort images that had no matching pair.

After cleaning, I used 2,166 normal images and 490 unmarked stone images for classification. Of those 490, 282 had a paired image and a usable reference point for localization.

| Split | Normal | Stone | Total for classification | Stone subset for localization |
|---|---:|---:|---:|---:|
| Training | 1,516 | 343 | 1,859 | 195 |
| Validation | 325 | 74 | 399 | 48 |
| Test | 325 | 73 | 398 | 39 |

## Classification

I trained a CNN from scratch with three convolutional blocks (16, 32 and 64 filters). I converted each scan to grayscale, masked the ultrasound field with OpenCV and standardized the pixel values per image. Each training epoch included the original images and one randomly transformed copy of each. I used weighted cross-entropy because normal scans outnumbered stone scans by more than four to one.

For training images with a reference point, I added a second loss that encouraged an auxiliary attention map to concentrate inside a square region of interest (ROI). The classifier still sees the full masked scan at prediction time.

I tried reducing the ROI width from 128 to 64 pixels while keeping the loss weight at 0.1. On the same 398 test images, the smaller ROI missed four of the 73 stone cases, compared with one for the larger ROI.

| Saved model | ROI | Accuracy | Sensitivity | Specificity | False positives | False negatives |
|---|---|---:|---:|---:|---:|---:|
| [V12](models/kidney_cnn_v12.pth) | 128 × 128 | 99.25% | 98.63% | 99.38% | 2 | 1 |
| [V14](models/kidney_cnn_v14.pth) | 64 × 64 | 97.99% | 94.52% | 98.77% | 4 | 4 |

One result still bothers me. On 38 paired test scans, I covered a circular area with a radius of 64 pixels around the estimated stone center. V12's average score for `stone` fell from 96.19% to 95.33%. None of the correctly classified scans changed class. The model may be using other cues, and the high accuracy alone can't tell me which ones.

## Localization

I trained a separate CNN on the 195 paired training scans. Each reference point becomes a small Gaussian heatmap. The network predicts a 128 × 128 map from a 512 × 512 ultrasound, and I map its highest-scoring cell back to the original image. When I rotate, flip, scale or shift a scan during training, I move the reference point with it.

On the 39 test scans with usable coordinates, [the saved V5 model](models/stone_localizer_v5.pth) placed **35 of 39 predictions within 20 pixels** of the estimated reference. The median error was 7.38 pixels and the mean was 12.57 pixels. Always predicting the image center gave a mean error of 97.60 pixels.

This model always returns a point, even on a normal scan. I evaluate it only on images labeled `stone`. The classifier runs independently.

## What I would check next

I split the data by image with a fixed seed of 42. Scans from the same patient or study could appear in more than one split. I also compared several versions on the same test set. My next step would be to evaluate on scans from a different source, keeping each patient's images together.

The reference points come from image differences and haven't been independently reviewed by a clinician. A single point can also miss additional stones. This is a learning project and has not been validated for clinical use.

## Notebooks

| Notebook | What I used it for |
|---|---|
| [01 · Validate images](notebooks/01_validate_images.ipynb) | Inspect image quality, class differences and duplicates. |
| [02 · Process images](notebooks/02_process_images.ipynb) | Remove duplicates, match pairs and group scans by appearance. |
| [03 · Annotation classifier](notebooks/03_annotation_classifier.ipynb) | Identify scans with measurement markers. |
| [04 · Kidney classifier](notebooks/04_kidney_classifier.ipynb) | Train the binary classifier and inspect predictions with Grad-CAM. |
| [05 · Kidney localization](notebooks/05_kidney_localization.ipynb) | Train the localizer and compare predicted points with the marked scans. |

## Running locally

From the repository root on macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

I used VS Code with the `.venv` kernel and `notebooks/` as the working directory. The models run on Apple MPS when available and fall back to CPU.

The repository includes the weights. You need to supply the images separately. Prepared data follows this naming convention, including the spelling of `annoted` in the filenames:

```text
dataset/
├── normal/
│   └── Normal_1.JPG
├── stone/
│   ├── Stone_1_non_annoted.JPG
│   └── Stone_1_annoted.JPG
└── real/                     # Optional scans for manual predictions
```

**Work on a copy of the raw data.** Notebooks 02 and 03 contain cells that delete or rename files. With prepared images, start at notebook 04 or 05.

To evaluate the saved weights, run Steps 0–2, then run only the function definitions in Step 3 before running Step 4. Running the training call in Step 3 can overwrite the selected checkpoint. Set a new `model_path` before retraining.

The current notebook settings differ from two saved runs. Notebook 04 sets `roi_size = 128`, while the saved V14 used 64. Notebook 05 sets `epochs = 40`, while the saved V5 trained for 80 epochs and kept the weights from epoch 75.

## Author

[Ricardo Edgar Vásquez Pérez](https://ricardovasquezpe.github.io/) · Software Engineer and Technical Lead
