
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# Load trained model
@st.cache_resource
def load_model():
    path = Path(__file__).parent / "customer_churn_model.pkl"
    return joblib.load(path)

model = load_model()

# Application heading
st.title("📊 Customer Churn Prediction")

st.markdown(
    "Predict whether a telecom customer is likely "
    "to discontinue their services using Machine Learning."
)

st.divider()

# Sidebar
with st.sidebar:
    st.header("About Project")

    st.write("Data Science Internship Project")
    st.write("Codec Technologies")

    st.markdown("""
    **Technologies Used**
    - Python
    - Pandas
    - Scikit-learn
    - Machine Learning
    - Streamlit

    **Models Evaluated**
    - Support Vector Machine
    - Random Forest
    """)

    st.divider()
    st.write("Developed by Payal Babar")

# Input form
with st.form("churn_form"):

    st.subheader("👤 Customer Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox(
            "Gender", ["Male", "Female"]
        )

        senior_citizen = st.selectbox(
            "Senior Citizen", ["No", "Yes"]
        )

    with col2:
        partner = st.selectbox(
            "Partner", ["No", "Yes"]
        )

        dependents = st.selectbox(
            "Dependents", ["No", "Yes"]
        )

    with col3:
        tenure = st.number_input(
            "Tenure (Months)",
            min_value=0,
            max_value=100,
            value=12
        )

    st.divider()

    st.subheader("🌐 Service Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        phone_service = st.selectbox(
            "Phone Service", ["Yes", "No"]
        )

        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["No", "Yes", "No phone service"]
        )

        internet_service = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

    service_options = [
        "No", "Yes", "No internet service"
    ]

    with col2:
        online_security = st.selectbox(
            "Online Security", service_options
        )

        online_backup = st.selectbox(
            "Online Backup", service_options
        )

        device_protection = st.selectbox(
            "Device Protection", service_options
        )

    with col3:
        tech_support = st.selectbox(
            "Technical Support", service_options
        )

        streaming_tv = st.selectbox(
            "Streaming TV", service_options
        )

        streaming_movies = st.selectbox(
            "Streaming Movies", service_options
        )

    st.divider()

    st.subheader("💳 Billing Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        contract = st.selectbox(
            "Contract Type",
            ["Month-to-month", "One year", "Two year"]
        )

        paperless_billing = st.selectbox(
            "Paperless Billing", ["Yes", "No"]
        )

    with col2:
        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

        monthly_charges = st.number_input(
            "Monthly Charges ($)",
            min_value=0.0,
            value=70.0
        )

    with col3:
        total_charges = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            value=840.0
        )

    submitted = st.form_submit_button(
        "Predict Customer Churn",
        type="primary",
        use_container_width=True
    )

# Prediction
if submitted:

    # Maintain consistent service combinations
    if phone_service == "No":
        multiple_lines = "No phone service"
    elif multiple_lines == "No phone service":
        multiple_lines = "No"

    if internet_service == "No":
        online_security = "No internet service"
        online_backup = "No internet service"
        device_protection = "No internet service"
        tech_support = "No internet service"
        streaming_tv = "No internet service"
        streaming_movies = "No internet service"
    else:
        online_security = "No" if online_security == "No internet service" else online_security
        online_backup = "No" if online_backup == "No internet service" else online_backup
        device_protection = "No" if device_protection == "No internet service" else device_protection
        tech_support = "No" if tech_support == "No internet service" else tech_support
        streaming_tv = "No" if streaming_tv == "No internet service" else streaming_tv
        streaming_movies = "No" if streaming_movies == "No internet service" else streaming_movies

    # Create input DataFrame
    input_data = pd.DataFrame({

        "gender": [gender],
        "SeniorCitizen": [1 if senior_citizen == "Yes" else 0],
        "Partner": [partner],
        "Dependents": [dependents],
        "tenure": [tenure],
        "PhoneService": [phone_service],
        "MultipleLines": [multiple_lines],
        "InternetService": [internet_service],
        "OnlineSecurity": [online_security],
        "OnlineBackup": [online_backup],
        "DeviceProtection": [device_protection],
        "TechSupport": [tech_support],
        "StreamingTV": [streaming_tv],
        "StreamingMovies": [streaming_movies],
        "Contract": [contract],
        "PaperlessBilling": [paperless_billing],
        "PaymentMethod": [payment_method],
        "MonthlyCharges": [monthly_charges],
        "TotalCharges": [total_charges]

    })

    # Match training feature order
    if hasattr(model, "feature_names_in_"):
        input_data = input_data[list(model.feature_names_in_)]

    # Predict customer churn
    prediction = model.predict(input_data)[0]

    # Get churn probability
    positive_index = list(model.classes_).index(1)
    probability = model.predict_proba(input_data)[0][positive_index]

    st.divider()
    st.header("📈 Prediction Results")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Churn Probability",
            f"{probability * 100:.2f}%"
        )

    with col2:
        st.metric(
            "Retention Probability",
            f"{(1 - probability) * 100:.2f}%"
        )

    st.progress(float(probability))

    if prediction == 1:
        st.error("⚠️ Customer is likely to churn.")

        st.subheader("Recommended Retention Strategies")

        st.markdown("""
        - Offer personalized discounts.
        - Improve customer support.
        - Recommend suitable service plans.
        - Collect customer feedback.
        """)

    else:
        st.success("✅ Customer is likely to stay.")

        st.info(
            "Continue providing quality services "
            "and maintaining customer satisfaction."
        )

    with st.expander("View Customer Input Data"):
        st.dataframe(input_data)

st.divider()
st.caption(
    "Customer Churn Prediction | "
    "Data Science Internship | Payal Babar"
)
