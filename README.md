# Alzheimer's Disease Detection Using Deep Learning

A full-stack deep learning application for Alzheimer's disease detection from brain MRI scans. This project includes MRI preprocessing, model training, explainable AI (XAI), a REST API, and a modern web interface for image analysis.

---

## Overview

Alzheimer's disease is a progressive neurological disorder that affects memory and cognitive abilities. Early diagnosis can significantly improve treatment planning and patient care.

This project leverages deep learning to analyze MRI brain scans and predict Alzheimer's disease while providing explainability using Grad-CAM, SHAP, and LIME to improve model transparency.

---

## Features

* Brain MRI image classification
* MRI preprocessing pipeline (`.nii` to grayscale `.png`)
* Deep learning model training
* Explainable AI using:

  * Grad-CAM
  * SHAP
  * LIME
* REST API for predictions
* React-based web interface
* Automatic metadata generation
* Visualization of prediction results

---

## Project Structure

```text
ADNI_pre/
│
├── src/                    # Preprocessing utilities
├── scripts/                # Testing scripts
├── model/                  # Deep learning models
├── explainability/         # Grad-CAM, SHAP & LIME
├── polished-create-main/   # React frontend
├── api_server.py           # Prediction API
├── train.py                # Model training
├── run_pipeline.py         # MRI preprocessing
├── requirements.txt
└── README.md
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/AyushRaut-01/Alzheimer-Disease-Detection.git
cd Alzheimer-Disease-Detection
```

Install the required Python packages:

```bash
pip install -r requirements.txt
```

If you want to run the React frontend:

```bash
cd polished-create-main
npm install
npm run dev
```

---

## Usage

### 1. Preprocess MRI Images

```bash
python run_pipeline.py
```

### 2. Train the Model

```bash
python train.py
```

### 3. Start the Prediction API

```bash
python api_server.py
```

### 4. Launch the Web Application

```bash
cd polished-create-main
npm run dev
```

---

## Dataset

The MRI dataset is not included in this repository because of its large size.

Download the ADNI dataset from its official source and place it inside the `raw_data/` directory before running the preprocessing pipeline.

---

## Explainable AI

This project integrates multiple explainability techniques to help visualize model predictions:

* Grad-CAM
* SHAP
* LIME

These methods provide insight into which regions of the MRI influenced the model's prediction.

---

## Technologies Used

### Backend

* Python
* TensorFlow/Keras
* NumPy
* Pandas
* OpenCV
* Scikit-learn

### Frontend

* React
* TypeScript
* Vite

---

## Documentation

Additional documentation is available in the repository:

* PROJECT_ARCHITECTURE.md
* DATA_FLOW_DIAGRAMS.md
* FUNCTIONS_REFERENCE.md
* DEBUGGING_GUIDE.md
* INTEGRATION_GUIDE.md

---

## Future Improvements

* Improve model accuracy using advanced architectures
* Deploy the application to the cloud
* Add user authentication
* Support additional MRI datasets
* Implement a real-time prediction dashboard

---

