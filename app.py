import streamlit as st
import joblib
import numpy as np
import pandas as pd

# Load trained model
model = joblib.load("model.pkl")

# Page settings
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered"
)

# Title
st.title("📊 Customer Churn Prediction App")

st.markdown(
    "Predict whether a telecom customer will churn or stay."
)

st.divider()

# Sidebar
st.sidebar.header("About")

st.sidebar.write(
    """
    This Machine Learning app predicts
    customer churn using Logistic Regression.
    """
)

# Layout columns
col1, col2 = st.columns(2)

with col1:

    tenure = st.number_input(
        "Tenure (Months)",
        min_value=0.0
    )

with col2:

    monthly_charges = st.number_input(
        "Monthly Charges",
        min_value=0.0
    )

# Auto calculate total charges
total_charges = tenure * monthly_charges

# Show calculated total charges
st.write(
    f"Estimated Total Charges: ₹{total_charges:.2f}"
)

# Customer summary
st.subheader("Customer Information")

st.write(f"Tenure: {tenure} months")

st.write(f"Monthly Charges: ₹{monthly_charges}")

st.write(f"Estimated Total Charges: ₹{total_charges:.2f}")

# Predict button
if st.button("Predict Churn"):

    input_data = np.array([
        [tenure, monthly_charges, total_charges]
    ])

    prediction = model.predict(input_data)

    probability = model.predict_proba(
        input_data
    )[0][1]

    st.divider()

    # Progress bar
    st.progress(float(probability))

    # Prediction output
    if prediction[0] == 1:

        st.error(
            f"⚠️ Customer Will Churn\n\nRisk Score: {probability:.2%}"
        )

    else:

        st.success(
            f"✅ Customer Will Stay\n\nConfidence: {(1-probability):.2%}"
        )

    # Chart
    chart_data = pd.DataFrame({
        "Feature": [
            "Tenure",
            "Monthly Charges",
            "Total Charges"
        ],
        "Value": [
            tenure,
            monthly_charges,
            total_charges
        ]
    })

    st.bar_chart(
        chart_data.set_index("Feature")
    )

# Footer
st.divider()

st.caption(
    "Built by Neel Parmar using Streamlit & Machine Learning 🚀"
)