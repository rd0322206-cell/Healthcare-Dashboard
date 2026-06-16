import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

# ======================
# PAGE CONFIG
# ======================
st.set_page_config(
    page_title="Healthcare Analytics Dashboard",
    page_icon="🏥",
    layout="wide"
)

# ======================
# COLOR PALETTE
# ======================
palette = [
    "#009392",
    "#72aaa1",
    "#b1c7b3",
    "#f1eac8",
    "#e5b9ad",
    "#d98994",
    "#d0587e"
]

# ======================
# CSS (LIGHT THEME)
# ======================
st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #f7faf9, #eef6f5, #fdfbf7);
    color: #1f2937;
}

section[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 1px solid #e5e7eb;
}

h1 {
    color: #009392;
    text-align: center;
    font-weight: 700;
}

.metric-card {
    background: #ffffff;
    padding: 20px;
    border-radius: 18px;
    text-align: center;
    box-shadow: 0px 6px 20px rgba(0,0,0,0.08);
    border-left: 6px solid #009392;
}

</style>
""", unsafe_allow_html=True)

# ======================
# LOAD DATA
# ======================
df = pd.read_csv("healthcare-dataset-stroke-data.csv")

df["bmi"] = df["bmi"].fillna(df["bmi"].mean())

# ======================
# SAFE RENAME (IMPORTANT)
# ======================
df = df.rename(columns={
    "gender": "Gender",
    "age": "Age",
    "hypertension": "Hypertension",
    "heart_disease": "Heart Disease",
    "ever_married": "Married",
    "work_type": "Work Type",
    "Residence_type": "Residence",
    "avg_glucose_level": "Glucose",
    "bmi": "BMI",
    "smoking_status": "Smoking Status",
    "stroke": "Stroke"
})

# ======================
# SIDEBAR FILTERS
# ======================
st.sidebar.title("⚙️ Filters")

gender = st.sidebar.multiselect(
    "Gender",
    df["Gender"].unique(),
    default=df["Gender"].unique()
)

smoking = st.sidebar.multiselect(
    "Smoking Status",
    df["Smoking Status"].unique(),
    default=df["Smoking Status"].unique()
)

df = df[
    (df["Gender"].isin(gender)) &
    (df["Smoking Status"].isin(smoking))
]

# ======================
# TITLE
# ======================
st.markdown("""
<h1>🏥 Healthcare Analytics Dashboard</h1>
<p style='text-align:center;color:#6b7280;font-size:16px'>
Discover insights. Improve outcomes. Save lives.
</p>
""", unsafe_allow_html=True)

# ======================
# KPI METRICS
# ======================
total_patients = len(df)
stroke_cases = int(df["Stroke"].sum())
avg_age = round(df["Age"].mean(), 1)
avg_bmi = round(df["BMI"].mean(), 1)

c1, c2, c3, c4 = st.columns(4)

kpis = [
    ("👥 Total Patients", total_patients, palette[0]),
    ("🧠 Stroke Cases", stroke_cases, palette[6]),
    ("🎂 Average Age", avg_age, palette[1]),
    ("⚖️ Average BMI", avg_bmi, palette[4])
]

for col, (title, value, color) in zip([c1, c2, c3, c4], kpis):
    with col:
        st.markdown(f"""
        <div class="metric-card">
            <h3 style="color:{color}">{title}</h3>
            <h1>{value}</h1>
        </div>
        """, unsafe_allow_html=True)

st.markdown("---")

# ======================
# DATASET PREVIEW (FIXED)
# ======================
st.subheader("📋 Dataset Preview")

st.write(f"Rows: {df.shape[0]} | Columns: {df.shape[1]}")

st.dataframe(
    df.head(10),
    use_container_width=True,
    hide_index=True
)

st.markdown("---")

# ======================
# PIE + BAR SIDE BY SIDE
# ======================
col1, col2 = st.columns(2)

# PIE CHART
with col1:
    st.subheader("👥 Gender Distribution")

    gender_count = df["Gender"].value_counts().reset_index()
    gender_count.columns = ["Gender", "Count"]

    fig = px.pie(
        gender_count,
        names="Gender",
        values="Count",
        hole=0.55,
        color_discrete_sequence=palette
    )

    fig.update_layout(
        paper_bgcolor="white",
        font=dict(color="#1f2937"),
        title=dict(text="Gender Distribution", x=0.5, xanchor="center")
    )

    st.plotly_chart(fig, use_container_width=True)

# BAR CHART
with col2:
    st.subheader("🧠 Stroke Cases by Age Group")

    bins = [0, 20, 40, 60, 80, 100]
    labels = ["0-20", "21-40", "41-60", "61-80", "80+"]

    df["Age Group"] = pd.cut(df["Age"], bins=bins, labels=labels)

    age_stroke = df.groupby("Age Group")["Stroke"].sum().reset_index()

    fig2 = px.bar(
        age_stroke,
        x="Age Group",
        y="Stroke",
        color="Stroke",
        color_continuous_scale=[palette[0], palette[3], palette[6]]
    )

    fig2.update_layout(
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color="#1f2937"),
        title=dict(text="Stroke Cases by Age Group", x=0.5, xanchor="center"),
        xaxis_title="Age Group",
        yaxis_title="Stroke Cases"
    )

    st.plotly_chart(fig2, use_container_width=True)

# ======================
# SMOKING ANALYSIS
# ======================
st.subheader("🚬 Smoking Status Analysis")

smoking_count = df["Smoking Status"].value_counts().reset_index()
smoking_count.columns = ["Smoking Status", "Count"]

fig3 = px.bar(
    smoking_count,
    x="Count",
    y="Smoking Status",
    orientation="h",
    color="Count",
    color_continuous_scale=[palette[2], palette[4], palette[6]]
)

fig3.update_layout(
    paper_bgcolor="white",
    plot_bgcolor="white",
    font_color="#1f2937"
)

st.plotly_chart(fig3, use_container_width=True)

# ======================
# HEATMAP
# ======================
st.subheader("🔥 Feature Correlation Heatmap")

numeric_df = df.select_dtypes(include=np.number)
corr = numeric_df.corr()

fig4 = px.imshow(
    corr,
    text_auto=True,
    color_continuous_scale=palette
)

fig4.update_layout(
    paper_bgcolor="white",
    plot_bgcolor="white",
    font=dict(size=12, color="#1f2937"),
    width=1000,
    height=800,
    title=dict(text="Feature Correlation Heatmap", x=0.5, xanchor="center")
)

fig4.update_xaxes(tickangle=45, title="Features")
fig4.update_yaxes(title="Features")

st.plotly_chart(fig4, use_container_width=True)

# ======================
# INSIGHTS
# ======================
st.subheader("💡 Key Insights")

col1, col2 = st.columns(2)

with col1:
    st.success("Stroke risk increases significantly with age, especially after 60.")
    st.info("Higher glucose levels are associated with increased stroke risk.")

with col2:
    st.warning("Smoking is a major risk factor for stroke.")
    st.error("Most patients belong to urban residential areas.")

# ======================
# DOWNLOAD
# ======================
st.subheader("📥 Download Dataset")

csv = df.to_csv(index=False)

st.download_button(
    "⬇ Download Filtered Data",
    csv,
    file_name="Healthcare_Data.csv",
    mime="text/csv"
)