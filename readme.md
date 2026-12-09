import sklearn
import pandas
import numpy
import joblib

print("Scikit-learn:", sklearn.__version__)
print("Pandas:", pandas.__version__)
print("NumPy:", numpy.__version__)
print("Joblib:", joblib.__version__)





# Heart Disease Prediction System

A machine learning web application built using
Python, Scikit-learn and Streamlit.

## Overview

The application uses a trained K-Nearest Neighbors
(KNN) classifier to classify heart disease based
on patient health information.

## Features

- Interactive Streamlit user interface
- Patient information input form
- One-hot encoding of categorical features
- StandardScaler feature transformation
- KNN-based classification
- Class probability visualization
- Model artifact caching
- Input and model compatibility validation

## Technology Stack

- Python
- Streamlit
- Scikit-learn
- Pandas
- NumPy
- Joblib

## Installation

Create a virtual environment:

    python -m venv venv

Activate the environment on Windows:

    venv\Scripts\activate

Install dependencies:

    pip install -r requirements.txt

Run the application:

    streamlit run app.py

## Model Artifacts

- models/KNN_heart.pkl
- models/scaler.pkl
- models/columns.pkl

## Disclaimer

This project is intended for educational purposes.
It is not a clinically validated medical diagnostic
system and should not replace professional medical advice.

## Author

Akash Dwivedi
