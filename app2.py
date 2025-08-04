import streamlit as st
import pandas as pd
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import shap

st.set_page_config(layout="wide")
st.title("Teen Phone Addiction Dashboard")
st.markdown("Visualizing behavioral and predictive patterns using machine learning.")

# Load dataset
df = pd.read_csv("data/archive/teen_phone_addiction_dataset.csv")
df.drop(columns=["ID", "Name", "Location"], inplace=True)
df['School_Grade'] = df['School_Grade'].str.replace('th', '').astype(int)
df2 = pd.get_dummies(df, columns=["Gender", "Phone_Usage_Purpose"], drop_first=True)

# Sidebar Filters
st.sidebar.header("Global Filters")
gender_filter = st.sidebar.selectbox("Select Gender", options=["All"] + list(df["Gender"].unique()))
grade_filter = st.sidebar.selectbox("Select School Grade", options=["All"] + sorted(df["School_Grade"].unique()))

df_filtered = df.copy()
if gender_filter != "All":
    df_filtered = df_filtered[df_filtered["Gender"] == gender_filter]
if grade_filter != "All":
    df_filtered = df_filtered[df_filtered["School_Grade"] == int(grade_filter)]

# KPIs
col1, col2, col3 = st.columns(3)
col1.metric("Avg. Addiction Level", f"{df_filtered['Addiction_Level'].mean():.2f}")
col2.metric("Avg. Daily Usage (hrs)", f"{df_filtered['Daily_Usage_Hours'].mean():.2f}")
col3.metric("Avg. Phone Checks/Day", f"{df_filtered['Phone_Checks_Per_Day'].mean():.0f}")

# ---------------- Interactive Plot ----------------
st.subheader("📊 Interactive: Daily Usage vs Addiction Level")
fig = px.scatter(
    df_filtered,
    x="Daily_Usage_Hours",
    y="Addiction_Level",
    color="Gender",
    hover_data=["Phone_Checks_Per_Day", "Apps_Used_Daily", "Sleep_Hours"]
)
st.plotly_chart(fig, use_container_width=True)

# ---------------- Histogram ----------------
st.subheader("Distribution of Daily Phone Usage Hours")
fig1, ax1 = plt.subplots()
sns.histplot(df_filtered["Daily_Usage_Hours"], bins=20, kde=True, ax=ax1)
ax1.set_xlabel("Hours")
ax1.set_ylabel("Count")
st.pyplot(fig1)

# ---------------- Scaling Comparison ----------------
scaler = StandardScaler()
scaled_feature = scaler.fit_transform(df_filtered[["Daily_Usage_Hours"]])
fig2, axes2 = plt.subplots(1, 2, figsize=(12, 5))
sns.histplot(df_filtered["Daily_Usage_Hours"], kde=True, ax=axes2[0])
axes2[0].set_title("Before Scaling")
sns.histplot(scaled_feature.flatten(), kde=True, ax=axes2[1], color="green")
axes2[1].set_title("After Scaling")
st.subheader("Feature Scaling: Daily Usage Hours")
st.pyplot(fig2)

# ---------------- Boxplot ----------------
st.subheader("Addiction Level by Gender")
fig3, ax3 = plt.subplots()
sns.boxplot(data=df_filtered, x="Gender", y="Addiction_Level", ax=ax3)
st.pyplot(fig3)

# ---------------- Correlation Heatmap ----------------
st.subheader("Correlation Matrix")
df2_filtered = pd.get_dummies(df_filtered, columns=["Gender", "Phone_Usage_Purpose"], drop_first=True)
fig4, ax4 = plt.subplots(figsize=(14, 10))
sns.heatmap(df2_filtered.corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax4)
st.pyplot(fig4)

# ---------------- Pairplot ----------------
st.subheader("Pairplot: SHAP-Ranked Features")
selected_cols = [
    "Daily_Usage_Hours", "Sleep_Hours",
    "Phone_Checks_Per_Day", "Time_on_Social_Media",
    "Apps_Used_Daily", "Addiction_Level"
]
pairplot_fig = sns.pairplot(df_filtered[selected_cols], diag_kind="kde", corner=True)
st.pyplot(pairplot_fig)

# ---------------- SHAP Summary ----------------
st.subheader("Model Interpretability (SHAP Summary)")
st.image("shap_summary.png", use_container_width=True)

# ---------------- Actual vs Predicted ----------------
st.subheader("Actual vs Predicted (All Models)")
st.image("act_vs_pred.png", use_container_width=True)

# Footer
st.markdown("---")
st.caption("INFO-6151 Final Project • Fanshawe College")
st.caption("Created by Uzair Aftab, Tatyana Amugo, Miracle Chris-Mba, Jacob Kishoyian Mwanthie")
