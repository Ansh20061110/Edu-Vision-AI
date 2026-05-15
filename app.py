# =========================================================
# 🧠 EDUVISION AI — STUDENT PERFORMANCE PREDICTOR
# =========================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="EduVision AI | Student Predictor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# CUSTOM CSS (PREMIUM ENHANCEMENTS)
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');

:root {
    --primary: #00ffd5;
    --secondary: #ff00cc;
    --bg-dark: #0f1117;
    --accent: #3333ff;
    --glass: rgba(255, 255, 255, 0.05);
    --glass-border: rgba(255, 255, 255, 0.1);
}

* {
    font-family: 'Outfit', sans-serif !important;
}

.main {
    background: radial-gradient(circle at top right, #1a1c2c, #0f1117);
    color: white;
}

h1, h2, h3 {
    background: linear-gradient(90deg, var(--primary), #ffffff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 800 !important;
}

.stButton>button {
    background: linear-gradient(90deg, var(--secondary), var(--accent));
    color: white;
    border-radius: 12px;
    border: none;
    font-size: 16px;
    font-weight: 600;
    padding: 12px 24px;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    box-shadow: 0 4px 15px rgba(255, 0, 204, 0.3);
    text-transform: uppercase;
    letter-spacing: 1px;
    width: 100%;
}

.stButton>button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 25px rgba(255, 0, 204, 0.5);
    border: none;
    color: white;
}

.metric-card {
    background: var(--glass);
    backdrop-filter: blur(10px);
    border: 1px solid var(--glass-border);
    padding: 25px;
    border-radius: 24px;
    text-align: center;
    transition: transform 0.3s ease;
}

.metric-card:hover {
    transform: scale(1.02);
    border-color: var(--primary);
}

.explain-box {
    background: var(--glass);
    backdrop-filter: blur(12px);
    padding: 24px;
    border-radius: 24px;
    margin: 15px 0;
    border-left: 4px solid var(--primary);
}

/* Sidebar Styling */
[data-testid="stSidebar"] {
    background-color: #141622;
    border-right: 1px solid var(--glass-border);
}

/* Custom Metric Styling */
[data-testid="stMetricValue"] {
    color: var(--primary) !important;
    font-size: 2.5rem !important;
    font-weight: 700 !important;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# HEADER SECTION
# =========================================================

st.title("🧠 EduVision AI")
st.markdown("#### Predicting Student Success with High-Fidelity Machine Learning 🚀")

# =========================================================
# HINGLISH EXPLANATION
# =========================================================

with st.expander("🤖 What is Classification? (Samjho AI Kaise Sochta Hai)", expanded=True):
    st.markdown("""
    <div class='explain-box'>

    Classification ek Machine Learning technique hai jisme AI decide karta hai:
    **👉 Ye cheez kis category mein aati hai?**

    **Examples:**
    - **Email** → Spam ya Not Spam 📩
    - **Student** → Topper ya Average 📚
    - **Netflix Movie** → Action ya Romance 🎬

    Yahaan hum AI ko student lifestyle data denge aur AI predict karega performance category 😎
    </div>
    """, unsafe_allow_html=True)

# =========================================================
# DATASET GENERATION
# =========================================================

@st.cache_data
def generate_data(size=500):
    np.random.seed(42)
    study_hours = np.random.randint(1, 10, size)
    sleep_hours = np.random.randint(4, 10, size)
    screen_time = np.random.randint(1, 12, size)
    attendance = np.random.randint(40, 100, size)
    coffee = np.random.randint(0, 6, size)
    exercise = np.random.randint(0, 7, size)

    # Synthetic score logic
    score = (
        study_hours * 12
        + sleep_hours * 6
        + attendance * 0.6
        + exercise * 4
        - screen_time * 5
    )

    performance = []
    for s in score:
        if s > 110: performance.append("Topper 🟢")
        elif s > 80: performance.append("Average 🟡")
        else: performance.append("Needs Help 🔴")

    return pd.DataFrame({
        "Study Hours": study_hours,
        "Sleep Hours": sleep_hours,
        "Screen Time": screen_time,
        "Attendance": attendance,
        "Coffee Intake": coffee,
        "Exercise Days": exercise,
        "Performance": performance
    })

df = generate_data(500)

# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2103/2103633.png", width=80)
    st.title("Control Panel")
    st.markdown("---")
    
    model_name = st.selectbox(
        "Select AI Engine",
        ["Random Forest", "Logistic Regression", "KNN", "SVM"]
    )
    
    test_size = st.slider("Validation Split (%)", 10, 40, 20) / 100
    
    st.markdown("---")
    st.info("Adjust the split to see how training size affects accuracy.")

# =========================================================
# DATA PREVIEW & VISUALIZATION
# =========================================================

tabs = st.tabs(["📊 Dataset Insights", "📈 Visual Analytics", "🧪 Model Performance"])

with tabs[0]:
    st.header("Dataset Overview")
    st.dataframe(df.head(15), use_container_width=True)
    
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("""
        <div class='explain-box'>
        <h3>🎯 Real-Life Use Case</h3>
        Ye dataset ek student ki daily lifestyle habits ko represent karta hai.
        AI in sab habits ko analyze karke pattern pehchanta hai.
        </div>
        """, unsafe_allow_html=True)
    with col_b:
        st.markdown("""
        <div class='explain-box'>
        <h3>🏢 Industry Applications</h3>
        Exactly isi tarah real-world companies AI use karti hain for Spam detection, Medical diagnosis, and Credit scoring.
        </div>
        """, unsafe_allow_html=True)

with tabs[1]:
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.histogram(
            df, x="Study Hours", color="Performance",
            title="📚 Study Hours Distribution",
            color_discrete_map={"Topper 🟢": "#00ffd5", "Average 🟡": "#ffcc00", "Needs Help 🔴": "#ff4b4b"},
            template="plotly_dark", barmode="overlay"
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig2 = px.scatter(
            df, x="Attendance", y="Study Hours", color="Performance",
            size="Sleep Hours", title="🎯 Student Clusters & Trends",
            color_discrete_map={"Topper 🟢": "#00ffd5", "Average 🟡": "#ffcc00", "Needs Help 🔴": "#ff4b4b"},
            template="plotly_dark"
        )
        st.plotly_chart(fig2, use_container_width=True)

    fig3 = px.pie(
        df, names="Performance", hole=0.5,
        title="Student Performance Distribution",
        color_discrete_map={"Topper 🟢": "#00ffd5", "Average 🟡": "#ffcc00", "Needs Help 🔴": "#ff4b4b"},
        template="plotly_dark"
    )
    st.plotly_chart(fig3, use_container_width=True)

# =========================================================
# ML PIPELINE
# =========================================================

X = df.drop("Performance", axis=1)
y = df["Performance"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Model initialization
models = {
    "Logistic Regression": LogisticRegression(),
    "Random Forest": RandomForestClassifier(n_estimators=100),
    "KNN": KNeighborsClassifier(),
    "SVM": SVC(probability=True)
}

model = models[model_name]
model.fit(X_train_scaled, y_train)
predictions = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, predictions)

with tabs[2]:
    st.header(f"🚀 {model_name} Results")
    
    m1, m2, m3 = st.columns(3)
    m1.metric("🎯 Accuracy Score", f"{accuracy:.1%}")
    m2.metric("📦 Training Samples", len(X_train))
    m3.metric("🧪 Test Samples", len(X_test))
    
    st.markdown("---")
    
    st.subheader("🧩 Confusion Matrix (Mistakes Check)")
    cm = confusion_matrix(y_test, predictions)
    fig_cm = px.imshow(
        cm, text_auto=True, 
        labels=dict(x="Predicted", y="Actual"),
        x=sorted(y.unique()), y=sorted(y.unique()),
        color_continuous_scale="Viridis",
        template="plotly_dark"
    )
    st.plotly_chart(fig_cm, use_container_width=True)

# =========================================================
# REAL-TIME PREDICTOR
# =========================================================

st.divider()
st.header("🔮 Test Your Vibe (Real-Time Prediction)")

with st.container():
    c1, c2, c3 = st.columns(3)
    with c1: u_study = st.slider("📚 Study Hours", 1, 12, 6)
    with c2: u_sleep = st.slider("😴 Sleep Hours", 4, 10, 7)
    with c3: u_screen = st.slider("📱 Screen Time", 1, 12, 4)
    
    c4, c5, c6 = st.columns(3)
    with c4: u_attend = st.slider("🏫 Attendance (%)", 40, 100, 85)
    with c5: u_coffee = st.slider("☕ Coffee Intake", 0, 8, 2)
    with c6: u_exercise = st.slider("🏃 Exercise Days", 0, 7, 3)

    if st.button("Calculate Prediction"):
        input_data = scaler.transform([[u_study, u_sleep, u_screen, u_attend, u_coffee, u_exercise]])
        res = model.predict(input_data)[0]
        
        st.markdown(f"### Result: {res}")
        
        if "Topper" in res:
            st.balloons()
            st.success("🔥 Bro is academically locked in. Topper vibes only!")
        elif "Average" in res:
            st.warning("😎 Chill vibes. You're doing okay, but there's room for a level up.")
        else:
            st.error("📉 Netflix thoda kam bro! Time to hit the books. 😭")

# =========================================================
# FEATURE IMPORTANCE (RANDOM FOREST)
# =========================================================

if model_name == "Random Forest":
    st.divider()
    st.subheader("🌟 Feature Importance")
    importance = pd.DataFrame({"Feature": X.columns, "Importance": model.feature_importances_}).sort_values("Importance", ascending=True)
    fig_imp = px.bar(importance, x="Importance", y="Feature", orientation="h", template="plotly_dark", color="Importance", color_continuous_scale="Magenta")
    st.plotly_chart(fig_imp, use_container_width=True)

# =========================================================
# FOOTER
# =========================================================

st.markdown("---")
st.markdown("""
<div style='text-align: center; padding: 20px;'>
    <h3 style='margin-bottom: 0;'>🚀 EduVision AI</h3>
    <p>Empowering Students through Data & Intelligence</p>
    <p style='font-size: 0.8rem; opacity: 0.6;'>Built with Streamlit • Scikit-Learn • Plotly</p>
</div>
""", unsafe_allow_html=True)
