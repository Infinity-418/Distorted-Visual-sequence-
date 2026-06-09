# Distorted Visual Sequence Pattern Recognition using CRNN + CTC

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/pytorch-2.0+-red.svg)](https://pytorch.org/)
[![MIT License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

An end-to-end deep learning pipeline to recognize sequence text from noisy, distorted grayscale images (such as overlapping characters, background noise, shape deformations, and occlusion patches). 

This project implements a **Convolutional Recurrent Neural Network (CRNN)** trained with **Connectionist Temporal Classification (CTC) Loss** to achieve high accuracy without requiring character-level segmentations.

---

## 📊 Performance Summary
* **Mean Character Error Rate (CER):** `0.0016` (0.16% character error rate)
* **Median CER:** `0.0000`
* **Exact Match Accuracy:** `99.1%` (99.1% of test-like validation sequences predicted perfectly)

---

## 📁 Repository Structure

```
.
├── .gitignore               # Standard Git ignore rules (excludes cache, weights, & datasets)
├── requirements.txt         # Project dependencies for environment setup
├── README.md                # Project documentation and performance walkthrough
├── notebooks/
│   └── Distorted_Anubhav_24124005_1.ipynb # Original Colab Jupyter Notebook
├── assets/                  # Analysis plots & evaluation visualizations
│   ├── sample_images.png    # Training dataset sample visual checks
│   ├── eda_charts.png       # Label statistics and character frequencies
│   ├── training_curves.png  # Training loss and CER trends
│   ├── cer_distribution.png # Character Error Rate validation distribution
│   ├── confusion_matrix.png # Character-level prediction confusion matrix
│   └── validation_predictions.png # Grid check of validation set predictions
└── src/                     # Modular Python source code
    ├── __init__.py
    ├── utils.py             # Reproducibility seeds, CTC decode, & CER metrics
    ├── dataset.py           # PyTorch Dataset classes and data augmentations
    ├── model.py             # CRNN neural network architecture
    ├── train.py             # CLI training execution script
    └── predict.py           # CLI inference execution script
```

---

## 🛠️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone <your-repository-url>
   cd Distorted2
   ```

2. **Install dependencies:**
   It is recommended to use a virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

---

## 🚀 Running the Pipeline

The project codebase is modular and can be executed entirely via the command-line interface (CLI).

### 1. Training the Model
To download the dataset, perform Exploratory Data Analysis, and train the CRNN model from scratch:
```bash
python src/train.py --epochs 35 --batch_size 32 --lr 0.001
```
*Outputs:*
* Saves the best validation model weights to `./best_crnn.pth`.
* Saves training curves to `./assets/training_curves.png`.
* Saves EDA distribution charts to `./assets/eda_charts.png`.

### 2. Generating Predictions (Inference)
To run predictions on the test set using the best model weights:
```bash
python src/predict.py --test_dir ./dataset/cig_ps/test_images --model_path ./best_crnn.pth --output_csv ./submission_Anubhav_24124005.csv
```
*Outputs:*
* Generates `submission_Anubhav_24124005.csv` containing image predictions.
* Saves a validation predictions grid to `./assets/test_predictions_check.png`.

---

## 📈 Analysis & Visualizations

### 1. Training Dataset Check
Below are sample training captcha images showing background noise, character overlaps, and blur distortions:
![Sample Captcha Images](assets/sample_images.png)

### 2. Training Performance Curves
The model successfully converged with AdamW + Cosine Annealing, yielding a validation CER of **0.0016** within 35 epochs:
![Training Curves](assets/training_curves.png)

### 3. Error Analysis & Confusion Matrix
A breakdown of Character Error Rate (CER) shows that 99.1% of validation sequences match exactly. The confusion matrix helps diagnose common misclassifications:

| Histogram & Buckets | Character Confusion Matrix |
|:---:|:---:|
| ![CER Distribution](assets/cer_distribution.png) | ![Confusion Matrix](assets/confusion_matrix.png) |

---

## 🧠 Model Methodology

* **Data Augmentations:** Image resizing to `64 x 256` followed by Random Rotation, Color Jitter, Gaussian Blur, and Random Perspective Warp to ensure sequence generalization.
* **Feature Extraction (CNN):** 7 layers of convolutions with Batch Normalization and Max-Pooling to extract spatial feature maps.
* **Sequence Modeling (RNN):** A 2-layer Bidirectional LSTM processing frame features left-to-right and right-to-left.
* **Loss Function (CTC):** Connectionist Temporal Classification loss computes alignment-free sequences, handled via a final Log-Softmax projection layer.
