
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Term Deposit Subscription Predictor",
    layout="centered"
)

@st.cache_resource
def load_artifact():
    return joblib.load("bank_marketing_model.joblib")

artifact = load_artifact()

model = artifact["model"]
scaler = artifact["scaler"]
feature_columns = artifact["feature_columns"]

st.title("Term Deposit Subscription Predictor")

st.caption(f"Model: {artifact['model_name']}")

st.write(
    "Enter a customer's details to estimate their probability "
    "of subscribing to a term deposit, and see the call-priority "
    "tier this customer falls into."
)

with st.form("customer_form"):

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", 18, 100, 40)

        job = st.selectbox(
            "Job",
            [
                "admin.", "technician", "blue-collar", "management",
                "retired", "services", "self-employed",
                "entrepreneur", "student", "housemaid", "unemployed"
            ]
        )

        marital = st.selectbox(
            "Marital status",
            ["married", "single", "divorced"]
        )

        education = st.selectbox(
            "Education",
            ["primary", "secondary", "tertiary"]
        )

        default = st.selectbox(
            "Has credit in default?",
            ["no", "yes"]
        )

        housing = st.selectbox(
            "Has housing loan?",
            ["no", "yes"]
        )

    with col2:

        loan = st.selectbox(
            "Has personal loan?",
            ["no", "yes"]
        )

        contact = st.selectbox(
            "Contact type",
            ["cellular", "telephone"]
        )

        month = st.selectbox(
            "Last contact month",
            [
                "jan", "feb", "mar", "apr", "may", "jun",
                "jul", "aug", "sep", "oct", "nov", "dec"
            ]
        )

        campaign = st.number_input(
            "Contacts this campaign",
            1, 50, 1
        )

        pdays = st.number_input(
            "Days since last contact (-1 = never)",
            -1, 999, -1
        )

        previous = st.number_input(
            "Previous contacts",
            0, 50, 0
        )

        poutcome = st.selectbox(
            "Previous campaign outcome",
            ["nonexistent", "failure", "success"]
        )

    submitted = st.form_submit_button("Predict")

if submitted:

    raw = pd.DataFrame([{
        "age": age,
        "job": job,
        "marital": marital,
        "education": education,
        "default": default,
        "housing": housing,
        "loan": loan,
        "contact": contact,
        "month": month,
        "campaign": campaign,
        "pdays": pdays,
        "previous": previous,
        "poutcome": poutcome
    }])

    encoded = pd.get_dummies(raw)

    encoded = encoded.reindex(
        columns=feature_columns,
        fill_value=0
    )

    scaled = scaler.transform(encoded)

    prob = model.predict_proba(scaled)[0, 1]

    if prob >= 0.5:
        tier = "High priority"
        color = "green"

    elif prob >= 0.2:
        tier = "Medium priority"
        color = "orange"

    else:
        tier = "Low priority"
        color = "red"

    st.metric(
        "Subscription probability",
        f"{prob * 100:.1f}%"
    )

    st.markdown(
        f"**Call priority tier:** :{color}[{tier}]"
    )

    st.progress(min(float(prob), 1.0))
