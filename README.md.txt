# Titanic Survival Prediction

## Overview

This project predicts passenger survival on the Titanic using Machine Learning techniques.

The project includes:

- Data Cleaning
- Exploratory Data Analysis (EDA)
- Feature Engineering
- Logistic Regression
- Random Forest Classification
- Model Evaluation

---

## Dataset

Titanic Dataset from Kaggle:
https://www.kaggle.com/competitions/titanic

---

## Features Used

- Pclass
- Sex
- Age
- Fare
- FamilySize

---

## Data Preprocessing

### Missing Values

- Age values filled using median imputation

### Encoding

- Male → 0
- Female → 1

### Feature Engineering

Created:

FamilySize = SibSp + Parch + 1

---

## Models

### Logistic Regression

Accuracy: 80.4%

### Random Forest

Accuracy: 81.6%

---

## Key Insights

- Female passengers had significantly higher survival rates.
- First-class passengers had better survival outcomes.
- FamilySize improved Random Forest performance.
- Random Forest achieved the best test accuracy.

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-Learn