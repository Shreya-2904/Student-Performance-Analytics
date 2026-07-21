# 🎓 Student Performance Analytics & Score Prediction

An end-to-end Machine Learning project that predicts student exam scores based on academic and lifestyle factors.

---

## Project Overview

This project analyzes student performance data and builds a Machine Learning model capable of predicting exam scores.

The project follows a complete Data Science workflow:

- Data Collection
- Data Cleaning
- Exploratory Data Analysis (EDA)
- Data Preprocessing
- Feature Engineering
- Model Training
- Model Evaluation
- Deployment using Streamlit

---

## Dataset

Student Performance Factors Dataset

Number of Records: **6,607**

Features: **20**

Target Variable:

- Exam Score

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Streamlit
- Joblib

---

## Machine Learning Models

The following regression models were trained and compared:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

### Model Performance

| Model | MAE | RMSE | R² Score |
|--------|------|------|----------|
| Linear Regression | 1.02 | 2.10 | 0.689 |
| Decision Tree | 1.73 | 3.30 | 0.230 |
| Random Forest | 1.13 | 2.21 | 0.655 |

Linear Regression achieved the highest R² score and was selected for deployment.

---

## Exploratory Data Analysis

Performed:

- Distribution of Exam Scores
- Hours Studied vs Exam Score
- Attendance vs Exam Score
- Gender Distribution
- Correlation Analysis

---

## Streamlit Application

The project includes an interactive Streamlit web application where users can enter:

- Hours Studied
- Attendance
- Previous Scores
- Tutoring Sessions

The trained model predicts the expected exam score in real time.

---

## Project Structure

```
Student-Performance-Analytics
│
├── app
│   └── app.py
│
├── data
│
├── models
│
├── screenshots
│
├── analysis.py
├── preprocessing.py
├── eda.py
├── train_model.py
├── train_simple_model.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Future Improvements

- Hyperparameter tuning
- Feature importance visualization
- Cross-validation
- Model deployment on cloud
- Prediction history dashboard

---

## Author

Shreyas Shukla