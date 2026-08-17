# Term Deposit Subscription Predictor

A Streamlit web app that predicts whether a bank customer will subscribe to a term deposit, based on the [Bank Marketing dataset](https://www.kaggle.com/datasets/sushant097/bank-marketing-dataset-full). Enter a customer's details to get a subscription probability and a call-priority tier (High / Medium / Low) to help prioritize marketing outreach.

## What it does

- Takes in customer details (age, job, marital status, education, contact history, etc.)
- Runs them through a trained machine learning model
- Outputs:
  - **Subscription probability** — the model's estimated likelihood the customer will subscribe
  - **Call-priority tier** — High, Medium, or Low, to help decide who to call first

## How the model was built

The model was trained and evaluated in a Jupyter/Colab notebook covering:

- Exploratory data analysis (distributions, outliers, correlations, seasonality)
- Preprocessing (encoding categorical features, dropping leakage-prone columns like `duration`)
- Baseline model comparison with 5-fold cross-validation (Logistic Regression, KNN, Naive Bayes, SVM, Decision Tree, Random Forest, AdaBoost)
- Hyperparameter tuning (GridSearchCV / RandomizedSearchCV)
- Evaluation via ROC-AUC, precision/recall, confusion matrices, and a lift/gains chart
- ROI simulation to estimate cost-effectiveness of targeted calling
- The best-performing model, scaler, and feature columns were saved to `bank_marketing_model.joblib`

## Project structure

```
.
├── app.py                          # Streamlit app
├── bank_marketing_model.joblib     # Saved model, scaler, and feature columns
├── requirements.txt                # Python dependencies
└── README.md
```

## Running locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

## Deployment

This app is designed to be deployed on [Streamlit Community Cloud](https://share.streamlit.io):

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub
3. Click **New app**, select this repo and branch, and set the main file path to `app.py`
4. Click **Deploy**

## Notes

- The `duration` column (last call length) is intentionally excluded from training, since it's only known *after* a call happens and would leak future information into a "who to call next" prediction.
- Some macro/economic indicator columns from the original dataset (e.g. `emp_var_rate`, `euribor3m`) are not exposed as form fields in the app and default to 0 after encoding, since they reflect broader economic conditions rather than individual customer attributes.

## License

This project is for educational purposes, built on the publicly available Bank Marketing dataset.
