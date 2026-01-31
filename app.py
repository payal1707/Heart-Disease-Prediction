import streamlit as st
import pickle
import numpy as np
import matplotlib.pyplot as plt
import time

st.set_page_config(page_title="Interactive Heart Analyzer", page_icon="❤️", layout="wide")

model = pickle.load(open("model.pkl", "rb"))

st.sidebar.title("❤️ Heart App")
menu = st.sidebar.radio("Navigation", ["Home", "Prediction", "About"])
dark_mode = st.sidebar.toggle("Dark Mode")

if dark_mode:
    bg = "#0E1117"
    text = "white"
else:
    bg = "white"
    text = "black"

st.markdown(f"""
<style>
.stApp {{
    background-color: {bg};
    color: {text};
}}
.footer {{
    text-align:center;
    opacity:0.7;
}}
</style>
""", unsafe_allow_html=True)

# ---------------- HOME ----------------
# ---------------- HOME ----------------
if menu == "Home":

    st.markdown("""
    <style>
    .hero {
        text-align:center;
        padding:30px 10px;
        border-radius:20px;
        background: linear-gradient(135deg, #ff4b2b, #ff416c);
        color:white;
        margin-bottom:20px;
    }
    .feature-card {
        padding:15px;
        border-radius:15px;
        background:#f5f5f5;
        text-align:center;
        box-shadow:0px 4px 12px rgba(0,0,0,0.1);
        margin-bottom:15px;
    }
    .dark .feature-card {
        background:#1e1e1e;
        color:white;
    }
    </style>
    """, unsafe_allow_html=True)

    # HERO SECTION
    st.markdown("""
    <div class="hero">
        <h1>❤️ Heart Health Analyzer</h1>
        <p>AI Powered Realtime Heart Risk Prediction</p>
    </div>
    """, unsafe_allow_html=True)

    st.write("### Why Use This App?")

    # FEATURE CARDS (STACKED FOR MOBILE)
    st.markdown("""
    <div class="feature-card">
        <h4>⚡ Instant Results</h4>
        <p>Realtime prediction as you change inputs.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="feature-card">
        <h4>📊 Smart Visuals</h4>
        <p>Interactive charts and probability scores.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="feature-card">
        <h4>📱 Mobile Friendly</h4>
        <p>Works smoothly on phones & tablets.</p>
    </div>
    """, unsafe_allow_html=True)

    st.write("---")

    st.info("💡 Tip: Go to **Prediction** from the sidebar to start analysis.")

    # CALL TO ACTION
    st.button("Start Heart Check 🔍", use_container_width=True)


# ---------------- PREDICTION ----------------
elif menu == "Prediction":

    name = st.text_input("Enter Your Name 👤")
    if name:
        st.write(f"Hello {name}! 👋 Let's check your heart health.")

    col1, col2 = st.columns(2)

    with col1:
        age = st.slider("Age 🎂", 1, 100, 25)
        sex = st.selectbox("Sex 👤", ["Female", "Male"])
        cp = st.selectbox("Chest Pain 💢", [0,1,2,3])
        trestbps = st.slider("Resting BP 🩸", 80, 200, 120)
        chol = st.slider("Cholesterol 🍔", 100, 400, 200)
        fbs = st.selectbox("Fasting Sugar >120 🍬", ["No","Yes"])

    with col2:
        restecg = st.selectbox("Rest ECG 📈", [0,1,2])
        thalach = st.slider("Max Heart Rate ❤️", 60, 220, 150)
        exang = st.selectbox("Exercise Angina 🏃", ["No","Yes"])
        oldpeak = st.slider("Oldpeak 📉", 0.0, 6.0, 1.0)
        slope = st.selectbox("Slope 📊", [0,1,2])

    sex = 1 if sex == "Male" else 0
    fbs = 1 if fbs == "Yes" else 0
    exang = 1 if exang == "Yes" else 0

    input_data = np.array([[age, sex, cp, trestbps, chol,
                            fbs, restecg, thalach,
                            exang, oldpeak, slope]])

    prediction = model.predict(input_data)
    prob = model.predict_proba(input_data)[0][1]

    st.subheader("Live Result")

    if prob < 0.3:
        st.success("🟢 Low Risk")
    elif prob < 0.7:
        st.warning("🟡 Medium Risk")
    else:
        st.error("🔴 High Risk")

    st.metric("Risk Probability", f"{prob*100:.2f}%")

    progress_bar = st.progress(0)
    for i in range(int(prob*100)):
        time.sleep(0.01)
        progress_bar.progress(i+1)

    show_chart = st.toggle("Show Risk Chart")
    if show_chart:
        fig, ax = plt.subplots()
        ax.pie([prob, 1-prob], labels=["Risk","Safe"], autopct='%1.1f%%')
        st.pyplot(fig)

    report = f"Risk Probability: {prob*100:.2f}%"
    st.download_button("Download Report", report, "heart_report.txt")

# ---------------- ABOUT ----------------
elif menu == "About":
    st.title("About")
    st.write("Interactive AI based Heart Disease Prediction App.")

# ---------------- FOOTER ----------------
st.markdown("<div class='footer'>Made with ❤️ by Payal</div>", unsafe_allow_html=True)
