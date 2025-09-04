# Background Removal in PyTorch

This repository contains a PyTorch implementation of a U-Net model for background removal from images. The project is designed to be a clear and practical resource for understanding and applying semantic segmentation for this common computer vision task.

---

## Dataset

This project uses the **DUTS (Dalian University of Technology Salient Object Detection) dataset**, a large-scale and challenging dataset for salient object detection, which serves as an excellent proxy for background removal. The project is configured to use the official training and testing splits.

* **Training Set:** DUTS-TR (10,553 images)
* **Testing/Validation Set:** DUTS-TE (5,019 images)

The training script automatically loads data from the specified directories, applies data augmentation, and prepares it for the model.

## Table of Contents

-   [Project Overview](#project-overview)
-   [Features](#features)
-   [Results](#results)
-   [File Structure](#file-structure)
-   [Getting Started](#getting-started)
-   [Usage](#usage)

---

## Project Overview

This project provides a complete pipeline for training and using a deep learning model for background removal. The code is structured to be modular and easy to follow, with separate components for the model configuration, data loading, training, evaluation, and inference. The core of the project is the U-Net architecture, a powerful convolutional network designed for image segmentation tasks.

---

## Features

-   **Deep Learning Model:** Utilizes the robust **U-Net** architecture from the `segmentation-models-pytorch` library with a **ResNet34** encoder trained from scratch.
-   **Data Augmentation:** Implements a strong data augmentation pipeline using `albumentations` to improve model generalization, including rotations, flips, and normalization.
-   **Complete Training Pipeline:** A full training script with features like checkpoint saving/loading, learning rate scheduling (`ReduceLROnPlateau`), and mixed-precision training for faster performance.
-   **Performance Monitoring:** Integrated with **TensorBoard** for real-time visualization of training and validation loss curves.
-   **Quantitative Evaluation:** A dedicated script to evaluate the trained model on the test set using standard segmentation metrics: **Dice Score (F1)** and **IoU (Jaccard)**.
-   **Inference Script:** An easy-to-use script to run the trained model on any single image to remove its background and save the result.

---

## Results

The model's performance is evaluated quantitatively, and the training progress is tracked visually using TensorBoard.

### Training Progress
The training and validation losses are monitored to ensure the model is learning effectively without overfitting.

**Training Loss:**
![Training Loss Curve](Screenshot%202025-09-04%20141925.png)
*The training loss steadily decreases over epochs, indicating that the model is learning from the training data.*

**Validation Loss:**
![Validation Loss Curve](Screenshot%202025-09-04%20143249.png)
*The validation loss also shows a clear downward trend, confirming that the model generalizes well to unseen data.*

### Key Achievements

-   **Model Implementation:** A U-Net model with a ResNet34 encoder was successfully implemented and configured for the background removal task.
-   **Training:** The model was trained on the large-scale DUTS dataset, which contains over 10,000 training images.
-   **End-to-End Pipeline:** The repository provides a full and reusable pipeline, from data preparation and training to quantitative evaluation and practical inference on new images.

### Evaluation Metrics

The model's segmentation quality is evaluated on the test set using the following metrics:
-   **Dice Score (F1-Score):** Measures the overlap between the predicted mask and the ground truth, sensitive to the correct prediction of foreground pixels.
-   **IoU (Intersection over Union / Jaccard Score):** A standard metric for segmentation tasks that measures the ratio of the intersection to the union of the predicted and ground truth masks.

---

## File Structure

The repository is organized as follows:

| File/Folder       | Description                                                                                             |
| :---------------- | :------------------------------------------------------------------------------------------------------ |
| `train.py`        | The main script for training the U-Net model from scratch.                                  |
| `evaluate.py`     | Script for evaluating the trained model's performance on the test set using Dice and IoU scores.         |
| `inference.py`    | Script to apply the trained model to a single image and save the output with a transparent background. |
| `dataset.py`      | Contains the `BackgroundRemovalDataset` class for loading and augmenting data.                    |
| `config.py`       | Centralized configuration file for setting hyperparameters, paths, and model details.            |
| `environment.yml` | File for creating a Conda environment with all the necessary dependencies to run the project.       |

---

## Getting Started

Follow these instructions to set up and run the project on your local machine.

### Prerequisites

-   Python 3.9+
-   PyTorch
-   A CUDA-enabled GPU is highly recommended for training.

### Installation

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/nimesh33390/background-removal-pytorch.git](https://github.com/nimesh33390/background-removal-pytorch.git)
    cd background-removal-pytorch
    ```

2.  **Download the Dataset:**
    -   Download the DUTS dataset (both `DUTS-TR` and `DUTS-TE`).
    -   Create a `data/DUTS/` directory in the project root.
    -   Extract the dataset so you have the following structure:
        ```
        data/
        └── DUTS/
            ├── DUTS-TR/
            │   ├── DUTS-TR-Image/
            │   └── DUTS-TR-Mask/
            └── DUTS-TE/
                ├── DUTS-TE-Image/
                └── DUTS-TE-Mask/
        ```

3.  **Create and activate the Conda environment:**
    The `environment.yml` file makes setup easy.
    ```bash
    conda env create -f environment.yml
    conda activate bg-remover
    ```

---

## Usage

This section provides instructions on how to use the different components of the project. Make sure you have activated the `bg-remover` conda environment.

### 1. Training the Model

To train the U-Net model, run the `train.py` script. You can customize the training process by modifying the hyperparameters in the `config.py` file.

```bash
python train.py# Bg_removal
