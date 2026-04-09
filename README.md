# 🎧 Speech Emotion Recognition (SER) using CNN

A deep learning-based Speech Emotion Recognition (SER) system that classifies human emotions from audio signals using Convolutional Neural Networks (CNNs) and acoustic features like Mel-Spectrograms and MFCCs.

---

## 📌 Overview

This project implements an end-to-end pipeline for recognizing emotions in speech. It leverages a custom CNN architecture (**EmotionCNN**) trained on a RAVDESS-style dataset to classify audio into four emotions:

- 😊 Happy  
- 😢 Sad  
- 😡 Angry  
- 😐 Neutral  

### 📊 Performance

- **Accuracy:** 83.33%  
- **Macro F1-score:** 0.83  

---

## 🧠 Key Features

- 🔊 Audio preprocessing (resampling, padding, normalization)
- 🎼 Feature extraction:
  - Mel-Spectrogram
  - MFCC (Mel-Frequency Cepstral Coefficients)
- 🧩 Two-channel input representation (Spectrogram + MFCC)
- 🧱 Custom CNN model (EmotionCNN)
- 📊 Evaluation with precision, recall, F1-score
- 📉 Confusion matrix and per-class analysis

---

## 🏗️ Model Architecture

The **EmotionCNN** consists of:

- 3 Convolutional Blocks:
  - Conv2D → BatchNorm → ReLU → MaxPooling
- Global Average Pooling
- Fully Connected Classifier with Dropout

**Total Parameters:** ~127K (lightweight & efficient)

---

## 📂 Dataset

- Based on **RAVDESS-style dataset**
- Total samples: **800**
- Balanced across 4 classes (200 each)

### Split:

| Set        | Samples | Percentage |
|------------|--------|------------|
| Train      | 559    | 69.9%      |
| Validation | 121    | 15.1%      |
| Test       | 120    | 15.0%      |

---

## ⚙️ Tech Stack

- Python  
- PyTorch  
- librosa  
- scikit-learn  
- NumPy / Matplotlib  

---

## 🔍 Feature Extraction

### 🎼 Mel-Spectrogram
- Captures frequency-energy distribution over time  
- 128 mel bands  

### 🎚️ MFCC
- Captures spectral envelope (voice characteristics)  
- 40 coefficients → resized to match spectrogram  

### 🧩 Combined Input
- Shape: (2, 128, T)
- 
- Channel 1: Mel-Spectrogram  
- Channel 2: MFCC  

---

## 🚀 Training Details

| Parameter        | Value        |
|----------------|-------------|
| Optimizer       | Adam        |
| Learning Rate   | 1e-3        |
| Batch Size      | 32          |
| Epochs          | 50          |
| Dropout         | 0.3         |
| Scheduler       | ReduceLROnPlateau |

---

## 📊 Results

| Emotion  | Precision | Recall | F1-score |
|----------|----------|--------|----------|
| Happy    | 0.77     | 0.90   | 0.83     |
| Sad      | 0.79     | 0.87   | 0.83     |
| Angry    | 1.00     | 0.90   | 0.95     |
| Neutral  | 0.80     | 0.67   | 0.73     |

---

## 📉 Observations

- Angry → Best performance (distinct acoustic features)  
- Neutral → Hardest to classify (high overlap with others)  
- Model shows mild overfitting due to small dataset  

---

## 🧪 How to Run

```bash
# Clone the repo
git clone https://github.com/xmfaizan/ser.git
cd ser

# Install dependencies
pip install -r requirements.txt

# Run training
python train.py

# Evaluate model
python test.py
