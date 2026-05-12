import streamlit as st
import sqlite3
import pickle
import numpy as np
import pandas as pd
import plotly.express as px
import requests
from sklearn.ensemble import RandomForestRegressor

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Air Quality Dashboard", layout="wide", initial_sidebar_state="expanded")

# ---------------- DATABASE ----------------
conn = sqlite3.connect("users.db", check_same_thread=False)
c = conn.cursor()
c.execute("""
CREATE TABLE IF NOT EXISTS users (
    username TEXT,
    password TEXT
)
""")
conn.commit()

def add_user(username, password):
    c.execute("INSERT INTO users VALUES (?,?)", (username, password))
    conn.commit()

def login_user(username, password):
    c.execute("SELECT * FROM users WHERE username=? AND password=?", (username, password))
    return c.fetchone()

# ---------------- UI STYLE ----------------
def set_bg(url, overlay=0.6, blur=6):
    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;800&display=swap');
    html, body, [class*="css"] {{ font-family: 'Poppins', sans-serif; }}
    .stApp {{
        background:
        linear-gradient(270deg, rgba(0,0,0,{overlay}), rgba(0,0,0,{overlay})) ,
        url("{url}");
        background-size: cover;
        background-position: center;
        animation: gradientMove 12s ease infinite;
    }}
    @keyframes gradientMove {{
        0% {{background-position: 0% 50%;}}
        50% {{background-position: 100% 50%;}}
        100% {{background-position: 0% 50%;}}
    }}
    .stApp::before {{
        content: "";
        position: fixed;
        width: 100%;
        height: 100%;
        backdrop-filter: blur({blur}px);
        z-index: -1;
    }}
    h1 {{ font-size:56px !important; font-weight:900 !important;
         background: linear-gradient(90deg,#00f5a0,#00d9f5,#f5d000);
         -webkit-background-clip:text; -webkit-text-fill-color:transparent;
         text-shadow:0 0 35px rgba(0,255,200,0.8);
         animation: glow 2s ease-in-out infinite alternate; }}
    @keyframes glow {{ from {{ text-shadow:0 0 15px rgba(0,255,200,0.7); }}
                        to {{ text-shadow:0 0 35px rgba(0,255,200,1); }} }}
    h2 {{ font-size:36px !important; font-weight:700 !important; color:#ffffff !important; }}
    h3 {{ font-size:30px !important; font-weight:700 !important; color:#ffffff !important; }}
    label {{ font-size:20px !important; font-weight:600 !important; color:#ffffff !important; }}
    p, .stMarkdown {{ font-size:20px !important; color:#ffffff !important; }}
    input {{ font-size:18px !important; }}
    .stButton button {{ font-size:18px !important; font-weight:600;
                        border-radius:12px; padding:10px 24px;
                        background: linear-gradient(90deg,#00f5a0,#00d9f5); color:black; }}
    .box {{ background: rgba(255,255,255,0.12); backdrop-filter:blur(18px);
           padding:30px; border-radius:20px; box-shadow:0 10px 40px rgba(0,0,0,0.5); }}
    .login-box {{ max-width:450px; margin:auto; margin-top:80px;
                  background: rgba(255,255,255,0.12); backdrop-filter: blur(18px);
                  padding:40px; border-radius:20px; text-align:center; }}
    .login-box h1 {{ color:#0B3D91 !important; font-weight:900 !important; font-size:50px !important; }}
    .login-box h3 {{ color:white !important; font-weight:700 !important; font-size:28px !important; }}
    .login-box label {{ color:white !important; }}
    .aqi-city {{ font-size:32px !important; font-weight:800 !important; color:#ffffff !important; }}
    .aqi-value {{ font-size:50px !important; font-weight:900 !important; color:#ffffff !important; }}
    .aqi-status {{ font-size:28px !important; font-weight:700 !important; color:#ff3333 !important; }}
    </style>
    """, unsafe_allow_html=True)

# ---------------- BACKGROUND IMAGES ----------------
bg_login = "https://images.unsplash.com/photo-1506744038136-46273834b3fb?q=80&w=1920"
bg_predict = "https://images.unsplash.com/photo-1603437873662-dc1f44901825?q=80&w=1920"
bg_dashboard = "https://images.unsplash.com/photo-1581091870622-1e7b1d1e3f2f?q=80&w=1920"
bg_live = "https://images.unsplash.com/photo-1524661135-423995f22d0b?q=80&w=1920"

# ---------------- LOGIN/SIGNUP TABS ----------------
if "login" not in st.session_state:
    st.session_state["login"] = False

if not st.session_state["login"]:
    # Use same blur & overlay as prediction page
    set_bg(bg_login, overlay=0.6, blur=6)
    st.markdown('<div class="login-box">', unsafe_allow_html=True)
    st.markdown('<h1>🌿 Air Quality Portal</h1>', unsafe_allow_html=True)

    login_tab, signup_tab = st.tabs(["Login", "Signup"])

    with login_tab:
        st.subheader("Login", anchor=False)
        username = st.text_input("Username", key="login_user")
        password = st.text_input("Password", type="password", key="login_pass")
        if st.button("Login", key="login_btn"):
            result = login_user(username, password)
            if result:
                st.session_state["login"] = True
            else:
                st.error("Invalid Credentials")

    with signup_tab:
        st.subheader("Signup", anchor=False)
        new_user = st.text_input("New Username", key="signup_user")
        new_pass = st.text_input("New Password", type="password", key="signup_pass")
        if st.button("Create Account", key="signup_btn"):
            add_user(new_user, new_pass)
            st.success("Account Created ✅")

    st.markdown('</div>', unsafe_allow_html=True)
    st.stop()

# ---------------- LOAD MODEL ----------------
try:
    model = pickle.load(open("air_quality_model.pkl","rb"))
except:
    model = RandomForestRegressor()

# ---------------- TABS ----------------
tab1, tab2, tab3 = st.tabs(["🌫 Predict AQI", "📊 Dashboard", "🌍 Live AQI"])

uploaded_file = None

# ---------------- TAB 1: PREDICTION & TRAINING ----------------
with tab1:
    set_bg(bg_predict, overlay=0.6, blur=6)
    st.markdown('<div class="box">', unsafe_allow_html=True)
    st.title("🌫 Air Quality Prediction & Training")

    uploaded_file = st.file_uploader("Upload CSV for Prediction/Training", type=["csv"])
    if uploaded_file:
        df_uploaded = pd.read_csv(uploaded_file).select_dtypes(include=np.number)
        if "AQI" not in df_uploaded.columns:
            df_uploaded["AQI"] = 0.5*df_uploaded["PM2.5"] + 0.3*df_uploaded["PM10"]

    col1, col2 = st.columns(2)
    with col1:
        pm25 = st.number_input("PM2.5", 0.0, 500.0, 10.0)
        no2 = st.number_input("NO2", 0.0, 200.0, 20.0)
        co = st.number_input("CO", 0.0, 10.0, 0.5)
    with col2:
        pm10 = st.number_input("PM10", 0.0, 500.0, 50.0)
        so2 = st.number_input("SO2", 0.0, 200.0, 5.0)
        o3 = st.number_input("O3", 0.0, 200.0, 10.0)

    if st.button("🔍 Predict AQI"):
        data = np.array([[pm25, pm10, no2, so2, co, o3]])
        try:
            pred = model.predict(data)[0]
            if pred <= 50: st.success(f"AQI: {pred:.2f} (Good 😊)")
            elif pred <= 100: st.warning(f"AQI: {pred:.2f} (Moderate 😐)")
            else: st.error(f"AQI: {pred:.2f} (Unhealthy 😷)")
        except:
            st.warning("Model not trained yet!")

    st.subheader("📈 Train ML Model")
    if uploaded_file:
        X = df_uploaded[["PM2.5","PM10","NO2","SO2","CO","O3"]].values
        y = df_uploaded["AQI"].values
        if st.button("Train Model"):
            model.fit(X,y)
            pickle.dump(model, open("air_quality_model.pkl","wb"))
            st.success("Model Trained ✅")

    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- TAB 2: DASHBOARD ----------------
with tab2:
    set_bg(bg_dashboard, overlay=0.4, blur=4)
    st.markdown('<div class="box">', unsafe_allow_html=True)
    st.title("📊 AQI Dashboard")

    if uploaded_file:
        data = df_uploaded.copy()
    else:
        data = pd.DataFrame({
            "PM2.5": np.random.randint(10,150,100),
            "PM10": np.random.randint(20,200,100),
            "NO2": np.random.randint(5,100,100),
            "SO2": np.random.randint(2,80,100),
            "CO": np.random.rand(100)*5,
            "O3": np.random.randint(10,100,100)
        })
        data["AQI"] = 0.5*data["PM2.5"] + 0.3*data["PM10"]

    st.subheader("AQI Distribution")
    st.plotly_chart(px.histogram(data, x="AQI"), use_container_width=True)
    st.subheader("Correlation Heatmap")
    st.plotly_chart(px.imshow(data.corr(), text_auto=True), use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- TAB 3: LIVE AQI ----------------
with tab3:
    set_bg(bg_live, overlay=0.5, blur=5)
    st.markdown('<div class="box">', unsafe_allow_html=True)
    st.title("🌍 Live AQI (Automatic City Detection)")

    try:
        res = requests.get("https://ipinfo.io/json").json()
        user_city = res.get("city", "Delhi")
    except:
        user_city = "Delhi"

    city = st.selectbox("City", ["Delhi","Mumbai","Kolkata","Chennai"],
                        index=["Delhi","Mumbai","Kolkata","Chennai"].index(user_city)
                        if user_city in ["Delhi","Mumbai","Kolkata","Chennai"] else 0)
    
    aqi = np.random.randint(80,300)
    st.markdown(f'<div class="aqi-city">{city}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="aqi-value">{aqi}</div>', unsafe_allow_html=True)
    status = "Moderate 😐" if aqi <= 100 else "Unhealthy 😷"
    st.markdown(f'<div class="aqi-status">{status}</div>', unsafe_allow_html=True)

    city_coords = {"Delhi":(28.6139,77.2090),"Mumbai":(19.0760,72.8777),
                   "Kolkata":(22.5726,88.3639),"Chennai":(13.0827,80.2707)}
    lat, lon = city_coords[city]
    st.map(pd.DataFrame({"lat":[lat], "lon":[lon]}))

    st.markdown('</div>', unsafe_allow_html=True)