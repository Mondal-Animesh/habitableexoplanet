import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ---------------------------------------------------------
# 1. SETUP & LOADING
# ---------------------------------------------------------
st.set_page_config(page_title="Exoplanet Hunter", page_icon="🪐", layout="wide")

@st.cache_resource
def load_assets():
    try:
        model = joblib.load('kepler_model.pkl')
        scaler = joblib.load('kepler_scaler.pkl')
        return model, scaler
    except Exception as e:
        return None, None

model, scaler = load_assets()

# ---------------------------------------------------------
# 2. SIDEBAR - USER INPUTS
# ---------------------------------------------------------
st.sidebar.header("📡 Signal Parameters")
st.sidebar.markdown("Enter the planet's data below:")

def user_input_features():
    # --- A. FLAGS (Crucial for False Positives) ---
    st.sidebar.subheader("1. Validity Flags (0 = Good)")
    co = st.sidebar.checkbox("Centroid Offset (co)", value=False)
    nt = st.sidebar.checkbox("Not Transit-Like (nt)", value=False)
    ss = st.sidebar.checkbox("Stellar Eclipse (ss)", value=False)
    
    # --- B. PHYSICAL DATA (Used by Model) ---
    st.sidebar.subheader("2. Physical & Signal Data")
    
    # Radius (Matches Alien Hunter 'koi_prad')
    radius = st.sidebar.number_input("Planet Radius (Earth = 1.0)", 
                                     min_value=0.1, max_value=100.0, value=1.1, step=0.1)
    
    # SNR (Matches Alien Hunter 'koi_model_snr')
    snr = st.sidebar.number_input("Signal to Noise Ratio (SNR)", 
                                  min_value=0.0, max_value=9999.0, value=35.0, step=1.0)
    
    # Period (Matches Alien Hunter 'koi_period')
    period = st.sidebar.number_input("Orbital Period (Days)", 
                                     min_value=0.1, max_value=1000.0, value=365.0, step=1.0)
    
    # Depth (Matches Alien Hunter 'koi_depth')
    depth = st.sidebar.number_input("Transit Depth (PPM)", 
                                    min_value=0.0, max_value=99999.0, value=1000.0, step=10.0)

    # --- C. ENVIRONMENTAL DATA (Used for Habitability Scan) ---
    st.sidebar.subheader("3. Environmental Data")
    teq = st.sidebar.slider("Equilibrium Temp (Kelvin)", 
                            min_value=50, max_value=3000, value=255)
    
    insol = st.sidebar.number_input("Insolation Flux (Sunlight)", 
                                    min_value=0.0, value=1.05)

    # CREATE DICTIONARY (Raw Values)
    # These names MUST match the training columns exactly!
    data = {
        'koi_fpflag_co': 1 if co else 0,
        'koi_fpflag_nt': 1 if nt else 0,
        'koi_fpflag_ss': 1 if ss else 0,
        'koi_prad': radius,
        'koi_model_snr': snr,
        'koi_depth': depth,
        'koi_period': period,
        'koi_insol': insol, # Helper for calc
        'koi_teq': teq      # Helper for calc
    }
    return pd.DataFrame(data, index=[0])

input_df = user_input_features()

# ---------------------------------------------------------
# 3. MAIN PAGE UI
# ---------------------------------------------------------
st.title("🪐 NASA Exoplanet Hunter")
st.markdown("""
This app uses **Machine Learning** to classify Kepler Telescope signals.
**The AI** checks if the object is a **Candidate**, **Confirmed Planet**, or **False Positive**.
If it's a planet, **The App** checks if it is Habitable.
""")

st.divider()

# ---------------------------------------------------------
# 4. PREDICTION ENGINE
# ---------------------------------------------------------
if model is not None:
    # A. PREPARE DATA FOR MODEL (STRICTLY 7 FEATURES)
    # These match the columns your Alien Hunter uses
    model_cols = [
        'koi_fpflag_co', 'koi_fpflag_nt', 'koi_fpflag_ss', 
        'koi_prad', 'koi_model_snr', 'koi_depth', 'koi_period'
    ]
    
    # 1. Select only the columns the model knows
    model_input = input_df[model_cols].copy()
    
    # 2. SCALING (No Log Transform anymore - matching Alien Hunter)
    # The new training code used StandardScaler on raw numbers.
    try:
        scaled_input = scaler.transform(model_input)
        
        # Predict
        prediction = model.predict(scaled_input)[0]
        confidence = model.predict_proba(scaled_input).max()

        # ---------------------------------------------------------
        # C. 3-CATEGORY LOGIC
        # ---------------------------------------------------------
        # MAPPING: 0=CANDIDATE, 1=CONFIRMED, 2=FALSE POSITIVE
        
        if prediction == 1:      # CONFIRMED
            result_text = "CONFIRMED PLANET"
            color = "green"
            icon = "🚀"
            run_scan = True
            
        elif prediction == 0:    # CANDIDATE
            result_text = "CANDIDATE (Unsure)"
            color = "blue"
            icon = "🤔"
            run_scan = True      # We check candidates too!
            
        else:                    # FALSE POSITIVE (2)
            result_text = "FALSE POSITIVE"
            color = "red"
            icon = "❌"
            run_scan = False

        # DISPLAY VERDICT
        col1, col2 = st.columns([1, 2])
        with col1:
            st.header("AI Verdict")
            st.markdown(f"## :{color}[{icon} {result_text}]")
            st.metric("Confidence Score", f"{confidence:.1%}")
            
            if prediction == 0:
                st.info("The AI thinks this is likely a planet, but needs more verification.")
            elif prediction == 2:
                st.caption("The model detected flags or unnatural patterns.")
        
        # ---------------------------------------------------------
        # 5. HABITABILITY CHECKER (Runs for Confirmed & Candidates)
        # ---------------------------------------------------------
        with col2:
            st.header("Habitability Scan")
            
            if not run_scan:
                st.error("Analysis Aborted: Object is a False Positive.")
            else:
                # RUN LOGIC (Use RAW Inputs from input_df)
                rad = input_df['koi_prad'][0]
                temp_k = input_df['koi_teq'][0]
                insol = input_df['koi_insol'][0]
                
                # Greenhouse Correction (+33C)
                temp_c = temp_k - 273.15 + 33.0
                
                score = 0
                
                # 1. Radius Check
                if 0.8 <= rad <= 1.6:
                    st.success(f"✅ SIZE: {rad}x Earth (Rocky)")
                    score += 1
                elif rad < 0.8:
                    st.info(f"🔹 SIZE: {rad}x Earth (Small/Mars-like)")
                else:
                    st.warning(f"🔸 SIZE: {rad}x Earth (Gas Giant/Super-Earth)")

                # 2. Temp Check
                if 0 <= temp_c <= 100:
                    st.success(f"✅ TEMP: {temp_c:.1f}°C (Liquid Water!)")
                    score += 1
                elif temp_c < 0:
                    st.info(f"❄️ TEMP: {temp_c:.1f}°C (Frozen)")
                else:
                    st.error(f"🔥 TEMP: {temp_c:.1f}°C (Boiling)")

                # 3. Sunlight Check
                if 0.35 <= insol <= 1.5:
                    st.success(f"✅ SUN: {insol}x Earth Insolation")
                    score += 1
                else:
                    st.warning(f"⚠️ SUN: {insol}x Earth (Too dim or too bright)")

                # FINAL SCORE
                st.divider()
                if score == 3:
                    st.balloons()
                    st.markdown("### 🌟 RESULT: EARTH TWIN CONFIRMED!")
                elif score == 2:
                    st.markdown("### 🤔 RESULT: POTENTIALLY HABITABLE")
                else:
                    st.markdown("### 💀 RESULT: HOSTILE ENVIRONMENT")

    except Exception as e:
        st.error(f"Prediction Error: {e}")
        st.info("Tip: Ensure 'kepler_model.pkl' is in the same folder.")

else:
    st.error("⚠️ Model files not found! Please run the training script first.")

# ---------------------------------------------------------
# 6. RAW DATA VISUAL
# ---------------------------------------------------------
with st.expander("See Raw Input Data"):
    st.write(input_df)