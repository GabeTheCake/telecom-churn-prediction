import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Churn Prediction | Telecom",
    page_icon="🧠",
    layout="wide"
)

@st.cache_resource
def load_model():
    return joblib.load("notebook/model.pkl")

model = load_model()

THRESHOLD = 0.42


st.sidebar.title("Customer Churn Prediction")
page = st.sidebar.radio(
    "Navegação",
    ["Simulação Individual", "Visão Estratégica"]
)

if page == "Simulação Individual":

    st.title("🔎 Simulação Individual de Churn")

    st.markdown(
        "Insira as características do cliente para estimar a probabilidade de cancelamento."
    )

    col1, col2 = st.columns(2)

    with col1:
        tenure = st.slider("Tempo de permanência (meses)", 0, 72, 12)
        monthly_charges = st.number_input("Valor mensal (Monthly Charges)", 0.0, 200.0, 70.0)
        contract = st.selectbox(
            "Tipo de contrato",
            ["Month-to-month", "One year", "Two year"]
        )

    with col2:
        internet_service = st.selectbox(
            "Serviço de Internet",
            ["DSL", "Fiber optic", "No"]
        )

        tech_support = st.selectbox(
            "Suporte técnico",
            ["Yes", "No"]
        )

        online_security = st.selectbox(
            "Segurança Online",
            ["Yes", "No"]
        )

    if st.button("Calcular Risco de Churn"):

        input_dict = {
            "customerID": "0000-STREAMLIT",
            "gender": "Male",
            "SeniorCitizen": 0,
            "Partner": "No",
            "Dependents": "No",
            "tenure": tenure,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": "No",
            "DeviceProtection": "No",
            "TechSupport": tech_support,
            "StreamingTV": "No",
            "StreamingMovies": "No",
            "Contract": contract,
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": monthly_charges,
            "TotalCharges": str(monthly_charges * tenure)
        }

        input_data = pd.DataFrame([input_dict])

        prob = model.predict_proba(input_data)[0][1]
        prediction = 1 if prob >= THRESHOLD else 0

        st.markdown("---")
        st.subheader("Resultado")

        st.metric("Probabilidade de Churn", f"{prob:.2%}")

        if prediction == 1:
            st.error("⚠️ Cliente com ALTO risco de cancelamento")
        else:
            st.success("✅ Cliente com BAIXO risco de cancelamento")

        annual_revenue = monthly_charges * 12
        revenue_at_risk = prob * annual_revenue

        st.markdown("---")
        st.subheader("Impacto Financeiro Estimado")

        st.write(f"Receita anual estimada: R$ {annual_revenue:,.2f}")
        st.write(f"Receita potencialmente em risco: R$ {revenue_at_risk:,.2f}")

if page == "Visão Estratégica":

    st.title("📊 Visão Estratégica do Modelo")

    st.markdown("""
    Este modelo foi desenvolvido para prever churn de clientes de telecomunicações,
    permitindo ações proativas de retenção.

    ### Características Técnicas:
    - Modelo: Regressão Logística
    - ROC-AUC: > 0.84
    - Threshold otimizado: 0.42
    - Interpretabilidade: SHAP
    - Foco estratégico: maximização de recall para churn
    """)

    st.markdown("""
    ### Objetivo de Negócio

    Antecipar cancelamentos para reduzir perda de receita anual
    e permitir priorização inteligente de campanhas de retenção.
    """)

    st.markdown("""
    ### Estratégia de Decisão

    O threshold foi ajustado para priorizar a identificação de clientes em risco,
    mesmo ao custo de aumento controlado de falsos positivos.
    """)
