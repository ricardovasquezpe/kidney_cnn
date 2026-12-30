# KidneyCNN — Renal Calculi Detection and Localization in Ultrasound Images

I started this project to learn how to train a convolutional neural network in PyTorch. My first goal was to classify kidney ultrasounds as `normal` or `stone`. Once the classifier started getting almost every test image right, I wanted to know what it was actually picking up.

Two things made me question the results. Some scans appeared several times with small changes in brightness or position. Others had measurement markers pointing directly at the stone. Even after I removed marked images from the classifier input, some Grad-CAM maps still highlighted the depth scale or the edge of the scan.

That led to a second experiment. Given an ultrasound known to contain a stone, could a separate CNN find the spot marked on the original scan?

## Results on the internal test sets

| CNN | Task | Test images | Result |
|---|---|---:|---|
| [Annotation classifier](models/annotation_cnn.pth) | Identify scans with measurement markers | 116 | 115 correct · **99.14% accuracy** |
| [Kidney classifier V18](models/kidney_cnn_v18.pth) | Classify scans as `normal` or `stone` | 398 | 390 correct · **97.99% accuracy** · **98.24% balanced accuracy** |
| [Stone localizer V5](models/stone_localizer_v5.pth) | Estimate the marked stone center | 39 | **7.38 px median error** · 35 predictions within 20 px (89.74%) |

I used the first CNN to prepare the dataset. The other two run independently. The localizer uses a subset of the classifier's test images with a usable reference point. Its 89.74% measures how often the predicted point fell within a chosen distance of that reference.

## Preparing the images

I started with 9,416 images. I checked that the files could be decoded, compared brightness, contrast and sharpness across classes, and used SHA-256 hashes to find identical files. To catch near-duplicates, I compared grayscale thumbnails and checked likely matches at full resolution using pixel correlation.

The most useful duplicates were pairs of the same scan with and without measurement markers. I kept both versions. The unmarked image goes into the model. Comparing it with the marked version gives me an estimate of the measurement center. I also trained a small CNN to help sort images that had no matching pair.

After cleaning, I used 2,166 normal images and 490 unmarked stone images for classification. Of those 490, 282 had a paired image and a usable reference point for localization.

| Split | Normal | Stone | Total for classification | Stone subset for localization |
|---|---:|---:|---:|---:|
| Training | 1,516 | 343 | 1,859 | 195 |
| Validation | 325 | 74 | 399 | 48 |
| Test | 325 | 73 | 398 | 39 |

## 1. Annotation classifier

I wanted to keep the measurement markers out of the kidney classifier. I used the paired scans and individually labeled examples to teach a separate CNN what those markers look like.

1. **Prepare the labels.** I read the labels from the filename suffixes `_annoted` and `_non_annoted`. I split the image IDs into training, validation and test groups (70/15/15), keeping both versions of each scan together.
2. **Train on RGB images.** I randomly varied brightness, contrast and saturation and occasionally converted a scan to grayscale. This gave the network examples of the same label under different color conditions.
3. **Classify each scan.** Three convolutional blocks with 16, 32 and 64 filters use ReLU and max pooling. Adaptive max pooling reduces each feature map to 4 × 4. A 128-unit hidden layer with 30% dropout feeds the two output scores.
4. **Select and inspect predictions.** I trained with Adam and cross-entropy for 20 epochs, keeping the weights with the lowest validation loss. I used Grad-CAM to inspect predictions and the classifier to help label unpaired images.

The model made **one error in 116 test images**. This score measures agreement with the annotation labels. It doesn't tell me how many of the automatically renamed files were labeled correctly.

## 2. Kidney classifier V18

I used the full ultrasound field for both classes. Only unmarked images from the `stone` folder enter the classifier. When a marked copy exists, I use it to estimate a reference point for training.

1. **Prepare each scan.** I converted it to grayscale, masked the ultrasound field with OpenCV and standardized pixel values using the image's own mean and standard deviation.
2. **Augment the training set.** Each epoch included the originals and one randomly transformed copy per scan. I varied rotation (±10°), zoom (±5%), horizontal and vertical shifts (±5%) and the treatment of the scan edges. I applied the same geometric changes to the region of interest (ROI).
3. **Weight the features.** After three convolutional blocks (16, 32 and 64 filters), a 1 × 1 convolution produces a spatial attention map. I multiply the feature maps by `sigmoid(attention / 2)` before adaptive max pooling and classification. The classifier uses a 128-unit hidden layer and 30% dropout.
4. **Guide attention during training.** For scans with a reference point, I centered a 128 × 128 pixel ROI on it. A spatial softmax measures how much attention falls inside that region. The loss increases when that share is small. The model needs no coordinates at prediction time.
5. **Select the checkpoint.** I trained for 20 epochs with Adam. I used `weighted cross-entropy + 0.1 × ROI loss` to account for class imbalance and guide attention. I kept the highest validation balanced accuracy, breaking ties with lower validation loss.

| V18 test metric | Result |
|---|---:|
| True positives / false negatives | 72 / 1 |
| True negatives / false positives | 318 / 7 |
| Accuracy | 97.99% |
| Sensitivity | 98.63% |
| Specificity | 97.85% |
| Balanced accuracy | 98.24% |
| Classification loss | 0.0405 |

I inspected the learned attention map alongside Grad-CAM. On 33 of the 39 test images with a reference point, the highest attention value fell inside the ROI (84.62%). That tells me where attention peaked. It doesn't establish which features drove the decision.

### Earlier classification experiments

V12 and V14 used the ROI as an auxiliary training signal. V18 also uses the learned spatial weights directly in the classifier. V12 still had fewer false positives on this test set.

I tried reducing the ROI width from 128 to 64 pixels while keeping the loss weight at 0.1. On the same 398 test images, the smaller ROI missed four of the 73 stone cases, compared with one for the larger ROI.

| Saved model | ROI | Accuracy | Sensitivity | Specificity | False positives | False negatives |
|---|---|---:|---:|---:|---:|---:|
| [V12](models/kidney_cnn_v12.pth) | 128 × 128 | 99.25% | 98.63% | 99.38% | 2 | 1 |
| [V14](models/kidney_cnn_v14.pth) | 64 × 64 | 97.99% | 94.52% | 98.77% | 4 | 4 |

One result still bothers me. On 38 paired test scans, I covered a circular area with a radius of 64 pixels around the estimated stone center. V12's average score for `stone` fell from 96.19% to 95.33%. None of the correctly classified scans changed class. The model may be using other cues, and the high accuracy alone can't tell me which ones.

## 3. Stone localizer V5

I trained this network on 195 unmarked scans for which I could estimate the stone center from a paired image.

1. **Prepare the input.** I masked each grayscale scan, resized it to 512 × 512 and standardized its pixel values. Training included the original scans and randomly transformed copies. I moved the reference point with each horizontal flip, rotation, zoom or shift.
2. **Build the target.** I placed a Gaussian peak at the reference point on a 128 × 128 grid. Nearby cells receive some weight, so a prediction a few pixels away gets partial credit.
3. **Predict a heatmap.** The fully convolutional network uses batch normalization, ReLU and two max-pooling layers. Dilated convolutions with rates 2 and 4 let it use a wider area around each location while preserving the grid resolution.
4. **Train and evaluate.** I used Adam and spatial cross-entropy to compare the predicted distribution with the target. I mapped the highest-scoring cell back to the original scan and measured the Euclidean distance to the reference point. I saved the weights with the lowest mean validation error.

| V5 test metric | Result |
|---|---:|
| Scans with usable coordinates | 39 |
| Mean error | 12.57 px |
| Median error | 7.38 px |
| Within 20 px | 35 of 39 (89.74%) |
| Mean error when always predicting the image center | 97.60 px |

This model always returns a point, even on a normal scan. I evaluate it only on images labeled `stone`. The classifier runs independently.

## What I would check next

For the kidney classifier and localizer, I split the data by image with a fixed seed of 42. Scans from the same patient or study could appear in more than one split. I also compared several versions on the same test set. My next step would be to evaluate on scans from a different source, keeping each patient's images together.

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

I used these commands from the repository root on macOS or Linux.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

I used VS Code with the `.venv` kernel and `notebooks/` as the working directory. The models run on Apple MPS when available and fall back to CPU.

The repository includes the weights. You need to supply the images separately. Prepared data follows this naming convention, including the spelling of `annoted` in the filenames.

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

To evaluate saved weights, run Steps 0–2. In notebooks 04 and 05, run only the function definitions in Step 3. Then run the test cell in Step 4. In notebook 03, skip training and run the `test_model` cell. Before retraining, change `annotation_model_path` in 03 or `model_path` in 04 and 05 to avoid overwriting the saved weights.

The current notebook settings differ from two saved runs. Notebook 04 sets `roi_size = 128`, while the saved V14 used 64. Notebook 05 sets `epochs = 40`, while the saved V5 trained for 80 epochs and kept the weights from epoch 75.

## Author

[Ricardo Edgar Vásquez Pérez](https://ricardovasquezpe.github.io/) · Software Engineer and Technical Lead
