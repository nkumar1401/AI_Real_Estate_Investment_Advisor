# app.py
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import os

# 1. Setup & Title
st.set_page_config(page_title="AI Prop-Advisor", layout="wide")

# The Trillionaire Branding
st.title("🏙️ AI Real Estate Investment Advisor")
st.caption("Developed by Nirmal Kumar Bhagatkar — The Future of Global Real Estate Intelligence")
st.markdown("### Quantifying Property Alpha via Machine Learning")

# 2. Load the "Champion" Model from your modular folder
@st.cache_resource # Keeps the app fast by loading the model once
def load_assets():
    model_path = os.path.join('models', 'advisor_assets.pkl')
    with open(model_path, 'rb') as f:
        return pickle.load(f)

try:
    assets = load_assets()
except FileNotFoundError:
    st.error("🚀 Model artifact not found! Please run 'python main.py' first to train the engine.")
    st.stop()

# 3. Sidebar Inputs (Dynamic based on Training Encoders)
with st.sidebar:
    st.header("📍 Property Inputs")
    city = st.selectbox("City", assets['encoders']['City'].classes_)
    state = st.selectbox("State", assets['encoders']['State'].classes_)
    prop_type = st.selectbox("Property Type", assets['encoders']['Property_Type'].classes_)
    
    col1, col2 = st.columns(2)
    with col1:
        bhk = st.slider("BHK", 1, 5, 2)
        size = st.number_input("Size (SqFt)", value=1200)
    with col2:
        price = st.number_input("Price (Lakhs)", value=65.0)
        status = st.selectbox("Status", assets['encoders']['Availability_Status'].classes_)

    st.divider()
    st.header("💎 Premium Features")
    security = st.radio("Security Available?", ["Yes", "No"], horizontal=True)
    parking = st.radio("Parking Space?", ["Yes", "No"], horizontal=True)
    facing = st.selectbox("Facing", assets['encoders']['Facing'].classes_)
    owner = st.selectbox("Owner Type", assets['encoders']['Owner_Type'].classes_)
    
    amenities = st.slider("Amenity Count", 0, 15, 5)

# 4. Prediction Logic
if st.button("Generate Investment Report", type="primary"):
    # Preprocess inputs into the exact format the model expects
    input_data = pd.DataFrame([[
        assets['encoders']['State'].transform([state])[0],
        assets['encoders']['City'].transform([city])[0],
        assets['encoders']['Property_Type'].transform([prop_type])[0],
        bhk, size, price, 
        5, 5, 5, amenities, # Placeholders for Age, Schools, Hospitals
        1 if security == "Yes" else 0,
        1 if parking == "Yes" else 0,
        assets['encoders']['Facing'].transform([facing])[0],
        assets['encoders']['Owner_Type'].transform([owner])[0],
        assets['encoders']['Availability_Status'].transform([status])[0]
    ]], columns=assets['features'])

    # Apply Scaling (The same rules learned in trainer.py)
    input_scaled = assets['scaler'].transform(input_data)

    # Execute Intelligence
    future_price = assets['reg'].predict(input_scaled)[0]
    is_good = assets['clf'].predict(input_scaled)[0]
    invest_prob = assets['clf'].predict_proba(input_scaled)[0][1]

    st.divider()

    # 5. Visual Results
    c1, c2, c3 = st.columns(3)
    
    with c1:
        st.metric("Estimated Price (2030)", f"₹ {future_price:.2f} Lakhs", f"{((future_price/price)-1)*100:.1f}% ROI")
    
    with c2:
        st.write("**Investment Confidence**")
        st.progress(float(invest_prob))
        st.write(f"{invest_prob*100:.1f}% Confidence Score")

    with c3:
        if is_good == 1:
            st.success("💎 TARGET ACQUIRED: GOOD INVESTMENT")
        else:
            st.error("🛑 TARGET BYPASSED: HIGH RISK")

    # 6. Feature Importance Chart (Explainability)
    st.subheader("💡 Decision Intelligence: Why this prediction?")
    # Extract feature importance from the champion model
    if hasattr(assets['reg'], 'feature_importances_'):
        importance = pd.DataFrame({
            'Feature': assets['features'],
            'Impact': assets['reg'].feature_importances_
        }).sort_values(by='Impact', ascending=False).head(5)
        
        fig = px.bar(importance, x='Impact', y='Feature', orientation='h', 
                     color='Impact', color_continuous_scale='Viridis')
        st.plotly_chart(fig, use_container_width=True)

    # Display Metadata from Pickle
    if 'metadata' in assets:
        st.caption(f"Intelligence Engine: {assets['metadata']['reg_name']} (R2: {assets['metadata']['reg_score']:.4f})")