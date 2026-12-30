# AI-Based Sign Language Recognition

An interactive, open-source machine learning application for recognizing hand signs from 21-landmark geometric representations, built with Python, `scikit-learn`, `matplotlib`, and `Streamlit`.

## Overview

This project models static and keyframe hand gestures across 10 sign classes (`A`, `B`, `C`, `D`, `E`, `F`, `HELLO`, `YES`, `NO`, `THANK_YOU`) using wrist-centered, scale-normalized 3D hand landmarks plus pairwise fingertip distances. It runs completely locally with zero paid API keys or external subscriptions.

## Features

- **Ready-to-Run Dataset & Generator**: Ships with `data/sign_landmarks_sample.csv` (1,200 labeled rows) and an in-app synthetic landmark generator.
- **Multi-Model Training & Evaluation**: Compare `Random Forest`, `Gradient Boosting`, and `KNN` classifiers with stratified train/test splits, confusion matrices, macro F1-scores, and feature importance charts.
- **Interactive Recognition & Sentence Builder**: Inspect 2D hand landmark skeletons, simulate landmark noise, view class probability distributions, and assemble sign sequences.
- **CSV Upload & Export**: Upload custom landmark CSVs matching the 63-coordinate schema or export the active dataset.

## Tech Stack

- **Python** (3.10+)
- **Streamlit** (interactive web UI)
- **scikit-learn** (preprocessing, pipelines, classifiers, evaluation metrics)
- **NumPy & Pandas** (landmark normalization and tabular data handling)
- **Matplotlib** (hand skeletons, confusion matrices, probability charts)

## Project Structure

```text
sign_language_recognition/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   ├── sign_landmarks_sample.csv
│   └── sign_metadata.json
└── src/
    ├── __init__.py
    ├── features.py
    ├── model.py
    └── visualization.py
```

## Setup & Run Commands

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
