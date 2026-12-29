
# Kidney Stone Detection and Localization Using Deep Learning

## Overview

This research project explores the application of Deep Learning to the automatic detection and localization of kidney stones in ultrasound images.

The proposed approach combines medical image preprocessing, annotation analysis, convolutional neural networks (CNNs), multi-task learning, and model interpretability to investigate the potential of AI-assisted medical image analysis.

## Objectives

- Analyze and improve the quality of renal ultrasound images.
- Identify duplicate images and annotation-related biases.
- Develop a CNN for kidney stone classification and localization.
- Evaluate model performance using classification and localization metrics.
- Investigate model interpretability through Grad-CAM.

## Methodology

The research pipeline consists of four stages:

| Stage | Description |
|---|---|
| 1. Image Validation | Image integrity, duplicate detection, brightness, contrast, and sharpness analysis. |
| 2. Image Processing | Duplicate removal, annotation pairing, and image clustering. |
| 3. Annotation Classification | CNN-based identification of annotated and unannotated ultrasound images. |
| 4. Kidney Stone Classification and Localization | Multi-task CNN training, evaluation, and visual interpretation. |

## Model Architecture

A custom multi-task convolutional neural network was developed using PyTorch.

The architecture consists of a shared feature extraction backbone and two independent prediction heads:

- Classification head: predicts the presence or absence of kidney stones.
- Localization head: estimates the spatial coordinates of a kidney stone.

The training strategy combines weighted cross-entropy loss for classification and mean squared error loss for localization.

## Experimental Results

The kidney stone classifier achieved the following results on an internal test set of 398 ultrasound images:

| Metric | Result |
|---|---:|
| Accuracy | 98.74% |
| Sensitivity | 98.63% |
| Specificity | 98.77% |
| Balanced Accuracy | 98.70% |
| Mean Localization Error | 40.56 px |
| Median Localization Error | 33.90 px |

Localization performance was evaluated on 39 test images with available reference coordinates.

The auxiliary annotation classifier achieved an accuracy of 99.14% on 116 test images.

## Model Interpretability

Gradient-weighted Class Activation Mapping (Grad-CAM) was applied to visualize the image regions contributing to the model's classification decisions.

Predicted localization coordinates were also compared against reference annotations to investigate spatial prediction performance.

## Repository Structure

- `notebooks/01_validate_images.ipynb` — Exploratory data analysis and image validation.
- `notebooks/02_process_images.ipynb` — Image cleaning and preprocessing.
- `notebooks/03_annotation_classifier.ipynb` — Annotation classification model.
- `notebooks/04_kidney_classifier.ipynb` — Kidney stone classification, localization, and evaluation.
- `notebooks/utils.py` — Image processing utilities.
- `notebooks/annotation_cnn.pth` — Annotation classifier weights.
- `notebooks/kidney_cnn_v4.pth` — Evaluated kidney stone classifier weights.

## Technologies

- Python
- PyTorch
- Torchvision
- OpenCV
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Jupyter Notebook

## Limitations and Future Work

- Evaluation using independent external datasets.
- Patient-level validation and assessment of potential data leakage.
- Clinical review of localization predictions.
- Comparison with established CNN architectures.
- Further investigation of dataset bias and model generalization.

This project is intended for exploratory research purposes and is not a clinically validated diagnostic tool.

## Author

Ricardo Edgar Vásquez Pérez

Software Engineer | Technical Lead | Artificial Intelligence Research Interests

[Personal Website](https://ricardovasquezpe.github.io/)