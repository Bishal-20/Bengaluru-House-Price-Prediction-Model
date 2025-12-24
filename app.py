import pandas as pd
import pickle as pk
import streamlit as st

# ---------------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------------
st.set_page_config(
    page_title="Bengaluru House Price Predictor",
    layout="wide",
    page_icon="🏡",
)

# ---------------------------------------------------------------
# CUSTOM BACKGROUND + GLOBAL CSS STYLING
# ---------------------------------------------------------------
page_bg = """
<style>
[data-testid="stAppViewContainer"] {
    background-image: url("https://images.unsplash.com/photo-1568605114967-8130f3a36994?q=80&w=2070&auto=format&fit=crop&ixlib=rb-4.1.0&ixid=M3wxMjA3fDB8MHxwaG90by1wYWdlfHx8fGVufDB8fHx8fA%3D%3D");
    background-size: cover;
    background-position: center;
    background-repeat: no-repeat;
}

[data-testid="stHeader"] {
    background: rgba(0,0,0,0);
}

.main-block {
    background: rgba(255,255,255,0.82);
    padding: 30px;
    border-radius: 18px;
    box-shadow: 0px 4px 25px rgba(0,0,0,0.18);
}

.stButton > button {
    background-color: #2E86C1;
    color: white;
    border-radius: 12px;
    font-size: 18px;
    padding: 12px 20px;
}

.stButton > button:hover {
    background-color: #1B4F72;
}
.st-emotion-cache-ujm5ma {
    background-color: rgba(255, 255, 255, 0.4);
}

</style>
"""
st.markdown(page_bg, unsafe_allow_html=True)

# ---------------------------------------------------------------
# SIDEBAR MENU
# ---------------------------------------------------------------
st.sidebar.title("🏠 Navigation")
menu = st.sidebar.radio(
    "Go to", 
    ["Home", "Predict Price", "About"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📌 Project Info")
st.sidebar.info(
    "This tool predicts house prices in Bengaluru using a trained ML model based on location, sqft, bathrooms, balconies, and bedrooms."
)

# ---------------------------------------------------------------
# LOAD MODEL & DATA
# ---------------------------------------------------------------
model = pk.load(open("House_prediction_model.pkl", "rb"))
data = pd.read_csv("Cleaned_data.csv")

# ---------------------------------------------------------------
# HOME PAGE (Landing Page Style)
# ---------------------------------------------------------------
if menu == "Home":

    st.markdown(
        """
        <div style="text-align:center; padding:40px;" class="main-block">
            <h1 style="color:#2C3E50; font-size:50px;">🏡 Bengaluru House Price Predictor</h1>
            <p style="font-size:22px; color:#34495E;">
                A sleek, modern interface to estimate Bengaluru real-estate prices instantly.
            </p>
            <h3 style="color:#1F618D; margin-top:40px;">⚡ Powered by Machine Learning</h3>
        </div>
        <br><br>
        """,
        unsafe_allow_html=True
    )
    st.markdown("""
    <style>
    .metric-block {
    padding-top: 100px;
    }
    div[data-testid="stMetricValue"], 
    div[data-testid="stMetricLabel"] {
     font-weight: 800 !important;
    }
    </style>
    """, unsafe_allow_html=True)


    # Animated Metrics
    st.markdown('<div class="metric-block">', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Locations Covered", len(data['location'].unique()))
    c2.metric("Dataset Size", len(data))
    c3.metric("Model", "XGBoost / RandomForest")
    st.markdown('</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------
# PREDICTION PAGE
# ---------------------------------------------------------------
elif menu == "Predict Price":

    st.markdown(
        """<h1 style="text-align:center; color:white;">🔮 Predict House Price</h1><br>""",
        unsafe_allow_html=True
    )

    with st.container():
        st.markdown('<div class="main-block">', unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        with col1:
            loc = st.selectbox("📍 Select Location", sorted(data['location'].unique()))
            sqft = st.number_input("📐 Total Square Feet Area", min_value=200.0, step=50.0)

        with col2:
            bath = st.number_input("🚿 Number of Bathrooms", min_value=1, step=1)
            balc = st.number_input("🌅 Number of Balconies", min_value=0, step=1)
            beds = st.number_input("🛏️ Number of Bedrooms", min_value=1, step=1)

        input_df = pd.DataFrame(
            [[loc, sqft, bath, balc, beds]],
            columns=["location", "total_sqft", "bath", "balcony", "bedrooms"]
        )

        st.markdown('</div>', unsafe_allow_html=True)

        st.write("")
        st.write("")

        if st.button("Predict Price 💰"):
            output = model.predict(input_df)
            price = output[0] * 100000
            formatted_price = f"₹{price:,.2f}"

            st.markdown(
                f"""
                <div style="
                    margin-top:20px;
                    padding:25px;
                    background: rgba(255,255,255);
                    border-left: 8px solid #2E86C1;
                    border-radius: 15px;
                    box-shadow: 0px 4px 15px rgba(0,0,0,0.15);
                ">
                    <h2 style="color:#2C3E50;">🏠 Estimated Price</h2>
                    <h1 style="color:#28B463; font-size:45px; margin-top:-10px;">
                        {formatted_price}
                    </h1>
                </div>
                """,
                unsafe_allow_html=True
            )

# ---------------------------------------------------------------
# ABOUT PAGE
# ---------------------------------------------------------------
elif menu == "About":
    st.markdown(
        """
        <div class="main-block">
        <h1 style="color:#2C3E50;">ℹ️ About This Project</h1>
        <p style="font-size:18px; color:#2C3E50;">
        This machine learning system predicts house prices in Bengaluru based on:
        <ul>
            <li style= "color:#2C3E50">📍 Location</li>
            <li style= "color:#2C3E50">📐 Square Feet Area</li>
            <li style= "color:#2C3E50">🚿 Bathrooms</li>
            <li style= "color:#2C3E50">🌅 Balconies</li>
            <li style= "color:#2C3E50">🛏️ Bedrooms</li>
        </ul>
        </p>

        <p style="color:#2C3E50; font-size:17px;">
        Built using Streamlit + Python + Scikit-Learn.  
        Designed for clean UI, smooth experience, and accurate predictions.
        </p>
        </div>
        """,
        unsafe_allow_html=True
    )
