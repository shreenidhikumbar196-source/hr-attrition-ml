import streamlit as st
import pandas as pd
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

st.set_page_config(page_title="HR Attrition Predictor", page_icon="👔", layout="wide")
st.title("👔 HR Employee Attrition Predictor")
st.markdown("Predict whether an employee will leave the company")
st.markdown("---")

# Load and train model
df = pd.read_csv('WA_Fn-UseC_-HR-Employee-Attrition.csv')
le = LabelEncoder()
df_encoded = df.copy()
for col in df_encoded.select_dtypes(include='object').columns:
    df_encoded[col] = le.fit_transform(df_encoded[col])

X = df_encoded.drop('Attrition', axis=1)
y = df_encoded['Attrition']

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

st.sidebar.header("Employee Details")

age = st.sidebar.slider("Age", 18, 60, 30)
monthly_income = st.sidebar.slider("Monthly Income", 1000, 20000, 5000)
years_at_company = st.sidebar.slider("Years at Company", 0, 40, 5)
overtime = st.sidebar.selectbox("OverTime", ["Yes", "No"])
job_satisfaction = st.sidebar.slider("Job Satisfaction (1-4)", 1, 4, 3)
work_life_balance = st.sidebar.slider("Work Life Balance (1-4)", 1, 4, 3)

# Predict button
if st.sidebar.button("🔮 Predict Attrition"):
    sample = X.iloc[0].copy()
    sample['Age'] = age
    sample['MonthlyIncome'] = monthly_income
    sample['YearsAtCompany'] = years_at_company
    sample['OverTime'] = 1 if overtime == "Yes" else 0
    sample['JobSatisfaction'] = job_satisfaction
    sample['WorkLifeBalance'] = work_life_balance

    prediction = model.predict([sample])[0]
    probability = model.predict_proba([sample])[0]

    st.markdown("## 🔮 Prediction Result")
    if prediction == 1:
        st.error(f"⚠️ Employee is LIKELY to leave! ({probability[1]*100:.1f}% probability)")
    else:
        st.success(f"✅ Employee is LIKELY to stay! ({probability[0]*100:.1f}% probability)")

    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    col1.metric("Age", age)
    col2.metric("Monthly Income", f"₹{monthly_income:,}")
    col3.metric("Years at Company", years_at_company)

st.markdown("---")
st.markdown("Built by **Shreenidhi** | IBM HR Analytics Dataset")