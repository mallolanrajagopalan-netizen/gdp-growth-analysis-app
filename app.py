import streamlit as st
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt

# ------------------ LOAD MODEL ------------------
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# ------------------ PAGE CONFIG ------------------
st.set_page_config(page_title="GDP Dashboard", layout="wide")

# ------------------ TITLE ------------------
st.title("🌍 Economic Growth Dashboard")
st.markdown("Analyze and predict GDP per capita using key development indicators")

st.markdown("---")

# ------------------ INPUT SECTION ------------------
st.subheader("📥 Input Indicators (%)")

col1, col2, col3 = st.columns(3)

with col1:
    edu = st.slider("Education (%)", 0.0, 100.0, 60.0)

with col2:
    health = st.slider("Health (%)", 0.0, 100.0, 45.0)

with col3:
    infra = st.slider("Infrastructure (%)", 0.0, 100.0, 23.0)

st.markdown("---")

# ------------------ PREDICTION ------------------
data = np.array([[edu, health, infra]])
data_scaled = scaler.transform(data)
prediction = model.predict(data_scaled)

# ------------------ KPI DISPLAY ------------------
st.subheader("📊 Key Output")

kpi1, kpi2, kpi3 = st.columns(3)

with kpi1:
    st.metric("Education (%)", f"{edu}%")

with kpi2:
    st.metric("Health (%)", f"{health}%")

with kpi3:
    st.metric("Infrastructure (%)", f"{infra}%")

st.markdown("### 💰 Predicted GDP per Capita")
st.success(f"{prediction[0]:.2f}")

st.markdown("---")

# ------------------ VISUALIZATION ------------------
st.subheader("📈 Indicator Comparison")

chart_data = pd.DataFrame({
    "Indicator": ["Education", "Health", "Infrastructure"],
    "Value (%)": [edu, health, infra]
})

fig, ax = plt.subplots()
ax.bar(chart_data["Indicator"], chart_data["Value (%)"])
ax.set_ylabel("Percentage")
ax.set_title("Input Indicators")

st.pyplot(fig)

st.markdown("---")

# ------------------ FOOTER ------------------
st.caption("Dashboard for GDP prediction using development indicators (Education, Health, Infrastructure).")