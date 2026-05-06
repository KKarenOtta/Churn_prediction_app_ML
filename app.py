from pathlib import Path
import joblib
import pandas as pd
import streamlit as st


MODEL_PATH = Path("churn_pipeline_v1.pkl")


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Modelo não encontrado. Execute primeiro: python train_model.py"
        )

    return joblib.load(MODEL_PATH)


st.set_page_config(
    page_title="Previsão de Churn",
    page_icon="📊",
    layout="centered",
)

st.title("Previsão de Churn Bancário")
st.write("Informe os dados do cliente para estimar o risco de churn.")

try:
    model = load_model()
except Exception as exc:
    st.error(str(exc))
    st.stop()


with st.form("churn_form"):
    credit_score = st.number_input("Credit Score", min_value=0, max_value=1000, value=650)
    geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
    gender = st.selectbox("Gender", ["Female", "Male"])
    age = st.number_input("Age", min_value=18, max_value=100, value=40)
    tenure = st.number_input("Tenure", min_value=0, max_value=10, value=3)
    balance = st.number_input("Balance", min_value=0.0, value=60000.0, step=1000.0)
    num_of_products = st.number_input("Number of Products", min_value=1, max_value=4, value=1)
    has_cr_card = st.selectbox("Has Credit Card", [1, 0], format_func=lambda value: "Sim" if value == 1 else "Não")
    is_active_member = st.selectbox("Is Active Member", [1, 0], format_func=lambda value: "Sim" if value == 1 else "Não")
    estimated_salary = st.number_input("Estimated Salary", min_value=0.0, value=100000.0, step=1000.0)

    submitted = st.form_submit_button("Prever Churn")


if submitted:
    input_data = pd.DataFrame(
        [
            {
                "CreditScore": credit_score,
                "Geography": geography,
                "Gender": gender,
                "Age": age,
                "Tenure": tenure,
                "Balance": balance,
                "NumOfProducts": num_of_products,
                "HasCrCard": has_cr_card,
                "IsActiveMember": is_active_member,
                "EstimatedSalary": estimated_salary,
            }
        ]
    )

    prediction = model.predict(input_data)[0]

    probability = None
    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(input_data)[0][1]

    if prediction == 1:
        st.error("Previsão de Churn: Sim")
    else:
        st.success("Previsão de Churn: Não")

    if probability is not None:
        st.metric("Probabilidade estimada de churn", f"{probability:.2%}")

    with st.expander("Dados enviados ao modelo"):
        st.dataframe(input_data)
