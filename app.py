
import streamlit as st
import pandas as pd
import joblib

# Load model and data
model = joblib.load("loan_model.pkl")
df = pd.read_csv("loan_data.csv")

# Page setup
st.set_page_config(
    page_title="Loan Approval Dashboard",
    page_icon="💳",
    layout="wide"
)

# Custom CSS - only styling
st.markdown("""
<style>
.stApp {
    background-color: #f5f7fb;
}

[data-testid="stSidebar"] {
    background-color: #172554;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.dashboard-header {
    background: linear-gradient(135deg, #2563eb, #7c3aed);
    padding: 28px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}

.card {
    background: white;
    padding: 20px;
    border-radius: 15px;
    text-align: center;
    border: 1px solid #e5e7eb;
}

.card-value {
    font-size: 28px;
    font-weight: bold;
}

.result-approved {
    background-color: #dcfce7;
    padding: 20px;
    border-radius: 15px;
    text-align: center;
}

.result-rejected {
    background-color: #fee2e2;
    padding: 20px;
    border-radius: 15px;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

# SIDEBAR

with st.sidebar:

    st.title("💳 Loan AI")

    st.write(
        "Machine Learning based loan approval prediction dashboard."
    )

    st.divider()

    st.subheader("📌 Dashboard")
    st.write("🔹 Applicant Prediction")
    st.write("🔹 Model Performance")
    st.write("🔹 Prediction Probability")

    st.divider()

    st.subheader("🤖 Model")
    st.write("Random Forest")
    st.write("Accuracy: 92.97%")
    st.write("ROC-AUC: 0.9757")

# HEADER

st.markdown(
    """
    <div class="dashboard-header">
        <h1>💳 Loan Approval Dashboard</h1>
        <p>Machine Learning based loan approval prediction system</p>
    </div>
    """,
    unsafe_allow_html=True
)

# PERFORMANCE

st.subheader("📊 Model Performance")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("🎯 Model Accuracy", "92.97%")

with col2:
    st.metric("📈 ROC-AUC Score", "0.9757")

with col3:
    st.metric("📊 Training Samples", "36,000")


st.divider()

# APPLICANT INFORMATION


st.subheader("👤 Applicant Information")

st.caption(
    "Enter applicant financial and demographic information below."
)

col1, col2 = st.columns(2)


# LEFT
with col1:

    person_age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=25
    )

    person_gender = st.selectbox(
        "Gender",
        sorted(df["person_gender"].dropna().unique())
    )

    person_education = st.selectbox(
        "Education",
        sorted(df["person_education"].dropna().unique())
    )

    person_income = st.number_input(
        "Annual Income",
        min_value=0.0,
        value=50000.0,
        step=1000.0
    )

    person_emp_exp = st.number_input(
        "Employment Experience (Years)",
        min_value=0,
        value=2
    )

    person_home_ownership = st.selectbox(
        "Home Ownership",
        sorted(df["person_home_ownership"].dropna().unique())
    )


# RIGHT
with col2:

    loan_amnt = st.number_input(
        "Loan Amount",
        min_value=0.0,
        value=10000.0,
        step=1000.0
    )

    loan_intent = st.selectbox(
        "Loan Intent",
        sorted(df["loan_intent"].dropna().unique())
    )

    loan_int_rate = st.number_input(
        "Loan Interest Rate (%)",
        min_value=0.0,
        value=10.0,
        step=0.1
    )

    loan_percent_income = st.number_input(
        "Loan Percent Income",
        min_value=0.0,
        value=0.20,
        step=0.01
    )

    cb_person_cred_hist_length = st.number_input(
        "Credit History Length",
        min_value=0.0,
        value=5.0,
        step=0.5
    )

    credit_score = st.number_input(
        "Credit Score",
        min_value=0,
        max_value=900,
        value=700
    )

    previous_loan_defaults_on_file = st.selectbox(
        "Previous Loan Defaults",
        sorted(df["previous_loan_defaults_on_file"].dropna().unique())
    )

# PREDICT

st.write("")

predict_button = st.button(
    "🔮 Predict Loan Approval",
    use_container_width=True
)


if predict_button:

    input_data = pd.DataFrame([{

        "person_age": person_age,
        "person_gender": person_gender,
        "person_education": person_education,
        "person_income": person_income,
        "person_emp_exp": person_emp_exp,
        "person_home_ownership": person_home_ownership,
        "loan_amnt": loan_amnt,
        "loan_intent": loan_intent,
        "loan_int_rate": loan_int_rate,
        "loan_percent_income": loan_percent_income,
        "cb_person_cred_hist_length":
            cb_person_cred_hist_length,
        "credit_score": credit_score,
        "previous_loan_defaults_on_file":
            previous_loan_defaults_on_file
    }])

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(
        input_data
    )[0][1]

    st.divider()

    st.subheader("📊 Prediction Result")

    if prediction == 1:

        st.success("✅ LOAN APPROVED")

    else:

        st.error("❌ LOAN NOT APPROVED")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Approval Probability",
            f"{probability * 100:.2f}%"
        )

    with col2:

        st.metric(
            "Prediction",
            "Approved"
            if prediction == 1
            else "Not Approved"
        )

    st.progress(float(probability))

    with st.expander("🔎 View Applicant Information"):

        st.dataframe(
            input_data,
            use_container_width=True
        )

# MODEL INFORMATION
st.divider()

st.subheader("🤖 Model Information")

col1, col2, col3 = st.columns(3)

with col1:
    st.info("**Algorithm**\n\nTuned Random Forest")

with col2:
    st.info("**Accuracy**\n\n92.97%")

with col3:
    st.info("**ROC-AUC**\n\n0.9757")


st.caption(
    "Loan Approval Prediction Dashboard | "
    "Machine Learning Project | Built with Python & Streamlit"
)
