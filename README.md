# Sign Language to Text Converter

## Overview

This project converts **sign language gestures into text** using computer vision and machine learning.
It detects hand landmarks and predicts the corresponding alphabet/word in real-time.

---

## Features

- Real-time hand gesture detection
- Sign language → text conversion
- Uses trained machine learning model
- Displays predicted text output

---

## Tech Stack

- Python
- OpenCV
- MediaPipe
- TensorFlow / Keras
- NumPy

---

## Project Structure

```
sign-language-to-text-converter/
│
├── data/
│   ├── asl_alphabet_test/   # sample dataset
│
├── models/
│   ├── sign_language_ultimate.h5
│   ├── feature_scaler.pkl
│   ├── label_classes_ultimate.npy
│
├── src/
│   ├── extract_landmarks.py
│   ├── train_model.py
│   ├── realtime_detection.py
│
├── outputs/
│   ├── confusion_matrix.png
│   ├── training_history_ultimate.png
│
├── docs/
│   ├── miniproj_overview.pdf
│
├── README.md
├── requirements.txt
├── .gitignore
```

---

## How to Run

### 1. Clone the repository

```
git clone https://github.com/your-username/sign-language-to-text-converter.git
cd sign-language-to-text-converter
```

### 2. Create virtual environment

```
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies

```
pip install -r requirements.txt
```

### 4. Run the project

```
python src/realtime_detection.py
```

---

## Output

- Displays predicted text on screen
- Model performance shown using confusion matrix

---

## ⚠️ Note

- Full training dataset is not included due to size
- You can use your own dataset or download from external sources

---

## Author

Preethi

---
