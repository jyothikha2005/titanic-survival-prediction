# Titanic Survival Prediction

## Overview
A Machine Learning project that predicts whether a passenger survived the Titanic disaster using Logistic Regression. The model is trained on the Titanic dataset and deployed with Flask.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Flask
- Joblib

## Project Structure
```
Titanic survival/
├── Titanic.csv
├── titanic.py
├── app.py
├── titanic_model.pkl
├── requirements.txt
├── README.md
└── templates/
    └── index.html
```

## How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Train the model:
   ```bash
   python titanic.py
   ```
3. Run the application:
   ```bash
   python app.py
   ```

## Model
- Algorithm: Logistic Regression
- Accuracy: ~81%

## Author
**B. Jyothikha Bhavani**