# Explainable AI-Based Predictive Maintenance System for Industrial Equipment

## 1. Project Overview

In this project, I developed a machine learning system to identify potential machine failures based on different operating conditions.

The main idea behind this project is to not only predict machine failure but also understand the reasons behind the prediction.

I used SHAP to explain the model predictions and developed a Streamlit application where users can enter machine operating values and view the prediction results.

## 2. Project Objectives

The main objectives of this project are:

- Understand the factors associated with machine failure.
- Clean and analyse the dataset.
- Create additional features to support model learning.
- Train and compare different machine learning models.
- Explain model predictions using SHAP.
- Build a simple and interactive application.

## 3. Dataset

For this project, I used the AI4I 2020 Predictive Maintenance Dataset from the UCI Machine Learning Repository.

The dataset contains 10,000 synthetic records of industrial machine operating conditions.

Dataset source:
https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

### Original Input Features

- Machine Type
- Air Temperature (K)
- Process Temperature (K)
- Rotational Speed (rpm)
- Torque (Nm)
- Tool Wear (min)

### Engineered Features

During feature engineering, I created three additional features:

- Temperature Difference
- Mechanical Power
- Tool Wear Strain

The target variable is Machine Failure, where:

- 0 represents normal operation.
- 1 represents machine failure.

## 4. Project Methodology

I divided the project into different stages to make the development process easier to understand and manage.

1. Data Cleaning and Exploratory Data Analysis
2. Feature Engineering and Data Preprocessing
3. Model Training and Comparison
4. Hyperparameter Tuning and Model Evaluation
5. Explainable AI using SHAP
6. Streamlit Application Development
7. Application Testing and Input Validation

## 5. Machine Learning Models

I trained and compared four machine learning models:

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

After comparing the models and performing hyperparameter tuning, I selected Random Forest as the final model because it achieved
the best cross-validation F1-score among the evaluated models.

## 6. Model Results

The final Random Forest model achieved the following results on the test dataset:

| Metric | Result |
|--------|--------|
| Accuracy | 99.15% |
| Precision | 94.74% |
| Recall | 79.41% |
| F1-Score | 86.40% |

Since machine failures are less common in the dataset, I also considered precision, recall and F1-score instead of relying only on accuracy.

## 7. Explainable AI

One of the main parts of this project is Explainable AI.

I used SHAP to understand how different features influence the model predictions.

I created feature importance visualisations, SHAP summary plots and waterfall plots to understand both the overall model behaviour and individual predictions.

I also integrated SHAP into the Streamlit application so that users can understand why the model predicts normal operation or machine failure.

## 8. Streamlit Application

I developed a simple web application using Streamlit.

The application allows users to:

- Enter machine operating conditions.
- View automatically calculated engineered features.
- Predict machine failure.
- View the model failure probability.
- Understand predictions through SHAP waterfall plots.
- Receive error messages when invalid values are entered.

I tested the application using normal and failure scenarios and checked its response to invalid inputs.

## 9. Project Structure

AI4I/
- data/ - Original and processed datasets
- figures/ - Graphs, visualisations and screenshots
- notebooks/ - Jupyter notebooks and trained model
- report/ - Final project report
- src/ - Supporting source code, if required
- app.py - Streamlit application
- requirements.txt - Required Python libraries
- README.md - Project documentation

## 10. How to Run the Project

Python version used: 3.13.9

First, install the required libraries:

```bash
python -m pip install -r requirements.txt
```

Then, run the following command from the main project folder:

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal to use
the application.

## 11. Tools and Technologies

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- SHAP
- Streamlit
- Joblib

## 12. Limitations and Future Improvements

Although the model achieved good results on the test dataset, there are some limitations.

The dataset is synthetic, so the results may be different when using real industrial machine data.

The current model identifies potential failure based on the given operating conditions. It does not predict exactly when a future failure will occur.

The predicted probabilities have not been validated as real-world failure risks.

In the future, this project could be improved by:

- Using real industrial sensor data.
- Integrating real-time IoT monitoring.
- Improving model probability calibration.
- Monitoring and updating the model regularly.
- Predicting future failures using time-series data.

## 13. Project Demonstration

Video demonstration link: To be added.

## 14. Disclaimer

This project was developed for academic and learning purposes. The predictions should not be considered a guarantee of machine safety in real industrial environments.