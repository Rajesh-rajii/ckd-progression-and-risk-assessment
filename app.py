import streamlit as st
import pandas as pd
import numpy as np
import joblib
import time

# Page config
st.set_page_config(
    page_title="CKD Risk Assessment",
    page_icon="🩸",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for Full App Glassmorphism, Neon Glow, and Advanced Styling
st.markdown("""
<style>
    header {visibility: hidden;}
    .stApp { animation: fadeIn 0.6s ease-out; }
    @keyframes fadeIn {
        0% { opacity: 0; transform: translateY(10px); }
        100% { opacity: 1; transform: translateY(0); }
    }
    
    div[data-baseweb="input"] > div, div[data-baseweb="select"] > div {
        background-color: #0B1120 !important;
        border: 1px solid #1E293B !important;
        border-radius: 8px !important;
        transition: all 0.3s ease-in-out !important;
        color: #F8FAFC !important;
    }
    
    div[data-baseweb="input"] > div:focus-within, div[data-baseweb="select"] > div:focus-within {
        border-color: #00E5FF !important;
        box-shadow: 0 0 10px rgba(0, 229, 255, 0.3) !important;
    }

    button[kind="primary"] {
        background: linear-gradient(90deg, #00B4D8 0%, #00E5FF 100%) !important;
        color: #0F172A !important;
        font-weight: 800 !important;
        border: none !important;
        border-radius: 8px !important;
        letter-spacing: 0.5px !important;
        transition: transform 0.2s ease, box-shadow 0.2s ease !important;
    }
    
    button[kind="primary"]:hover {
        transform: scale(1.02) !important;
        box-shadow: 0 0 20px rgba(0, 229, 255, 0.6) !important;
    }

    [data-testid="stProgressBar"] > div > div {
        background-color: #00E5FF !important;
        box-shadow: 0 0 10px #00E5FF !important;
    }

    div[data-testid="metric-container"] {
        background-color: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(0, 229, 255, 0.3);
        padding: 5% 5% 5% 10%;
        border-radius: 10px;
        box-shadow: 0 0 15px rgba(0, 229, 255, 0.1);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    div[data-testid="metric-container"]:hover {
        transform: translateY(-4px);
        box-shadow: 0 0 25px rgba(0, 229, 255, 0.4);
    }
</style>
""", unsafe_allow_html=True)

# Load models
gfr_model = joblib.load("gfr_model_pipeline.pkl")
early_model = joblib.load("early_model_pipeline.pkl")
late_model = joblib.load("late_model_pipeline.pkl")

def assign_stage(gfr):
    if gfr >= 90: return "Stage 1 (Normal)"
    elif gfr >= 60: return "Stage 2 (Mild)"
    elif gfr >= 30: return "Stage 3 (Moderate)"
    elif gfr >= 15: return "Stage 4 (Severe)"
    else: return "Stage 5 (Failure)"

def get_stage_guidance(stage_str):
    if "Stage 1" in stage_str:
        return "📌 **Clinical Focus:** Monitor blood pressure, manage underlying conditions (e.g., diabetes), and maintain a kidney-healthy diet. Regular screening is recommended."
    elif "Stage 2" in stage_str:
        return "📌 **Clinical Focus:** Estimate progression rate and actively control blood pressure. Monitor closely for early signs of proteinuria or microalbuminuria."
    elif "Stage 3" in stage_str:
        return "📌 **Clinical Focus:** Evaluate and treat complications such as anemia and bone mineral disorders. Consider nephrology referral if eGFR is declining rapidly."
    elif "Stage 4" in stage_str:
        return "🚨 **Clinical Focus:** Severe functional loss. Strict dietary management (potassium, phosphorus, protein) is required. Initiate discussions for renal replacement therapy (RRT) / dialysis preparation."
    else:
        return "🚨 **Clinical Focus:** End-Stage Renal Disease (ESRD). Immediate nephrology intervention required. Evaluate for dialysis initiation or transplant protocols; manage uremic symptoms."

def risk_stratification_late(df_row, gfr):
    warnings = []
    # Force a critical flag if GFR is in Stage 5, regardless of other labs
    if gfr < 15: warnings.append("🚨 Critical eGFR - End Stage Renal Disease criteria met")
    
    if df_row["pot"] > 5.5: warnings.append("⚠️ High potassium - risk of hyperkalemia")
    if df_row["hemo"] < 10: warnings.append("⚠️ Low hemoglobin - risk of anemia")
    if df_row["bu"] > 40 or df_row["bgr"] > 180: warnings.append("⚠️ Elevated blood urea/glucose - metabolic risk")
    return warnings if warnings else ["✅ No critical late-stage metabolic risks detected"]

def render_stat_card(label, value, color="#00E5FF", is_pct=False):
    display_val = f"{int(value * 100)}%" if is_pct else f"{value}"
    return f"""
    <div style="background-color: #0F172A; border: 1px solid #1E293B; border-left: 4px solid {color}; padding: 10px 16px; border-radius: 6px; margin-bottom: 12px; display: flex; justify-content: space-between; align-items: center; box-shadow: 0 2px 4px rgba(0,0,0,0.2);">
        <span style="font-size: 0.85rem; color: #94A3B8; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px;">{label}</span>
        <span style="font-size: 1.25rem; color: #F8FAFC; font-weight: 700; text-shadow: 0 0 8px {color}50;">{display_val}</span>
    </div>
    """

def render_animated_risk_bar(risk_proba):
    risk_percent = int(risk_proba * 100)
    if risk_percent < 30: glow_color = "#00E676"
    elif risk_percent < 70: glow_color = "#FFEA00"
    else: glow_color = "#FF1744"
        
    st.markdown(f"""
    <style>
        @keyframes fillBar {{ from {{ width: 0%; }} to {{ width: {risk_percent}%; }} }}
        .custom-risk-card {{ background-color: rgba(30, 41, 59, 0.7); border: 1px solid rgba(0, 229, 255, 0.3); padding: 5% 5% 5% 10%; border-radius: 10px; box-shadow: 0 0 15px rgba(0, 229, 255, 0.1); transition: transform 0.3s ease, box-shadow 0.3s ease; margin-bottom: 20px; }}
        .custom-risk-card:hover {{ transform: translateY(-4px); box-shadow: 0 0 25px rgba(0, 229, 255, 0.4); }}
        .risk-track {{ width: 100%; background-color: #0F172A; border-radius: 5px; overflow: hidden; height: 12px; margin-top: 8px; border: 1px solid #1E293B; }}
        .risk-fill {{ height: 100%; background-color: {glow_color}; animation: fillBar 1.2s cubic-bezier(0.175, 0.885, 0.32, 1.275) forwards; box-shadow: 0 0 10px {glow_color}; }}
    </style>
    <div class="custom-risk-card">
        <div style="font-size: 0.9rem; color: #94A3B8; margin-bottom: -5px;">Progression Risk</div>
        <div style="font-size: 2.2rem; font-weight: 700; color: {glow_color}; text-shadow: 0 0 10px {glow_color}40;">{risk_percent}%</div>
        <div class="risk-track"><div class="risk-fill"></div></div>
    </div>
    """, unsafe_allow_html=True)

# ---------------------------
# SESSION STATE INITIALIZATION
# ---------------------------
if 'step' not in st.session_state:
    st.session_state.step = 1

defaults = {
    "age": 50, "bp": 80, "sg": 1.010, "al": 0, "su": 0, "appet": "good", "pe": "no",
    "bgr": 120.0, "bu": 36.0, "sc": 1.2, "sod": 140.0, "pot": 4.5, "hemo": 15.0, "pcv": 44.0,
    "wbcc": 8000.0, "rbcc": 5.0, "rbc": "normal", "pc": "normal", "pcc": "notpresent",
    "ba": "notpresent", "htn": "no", "dm": "no", "cad": "no", "ane": "no"
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

def next_step(): st.session_state.step += 1
def prev_step(): st.session_state.step -= 1
def reset_app(): st.session_state.step = 1

# ---------------------------
# APP LAYOUT
# ---------------------------
st.title("🩸 Chronic Kidney Disease Risk Assessment")
st.divider()

st.progress(st.session_state.step / 4, text=f"Step {st.session_state.step} of 4")
st.markdown("<br>", unsafe_allow_html=True)

# ==========================================
# STEP 1: VITALS
# ==========================================
if st.session_state.step == 1:
    st.subheader("Step 1: Vitals & Basic Labs")
    col1, col2 = st.columns(2)
    with col1:
        st.session_state.age = st.number_input("Age", min_value=0, max_value=120, value=int(st.session_state.age))
        st.session_state.bp = st.number_input("Blood Pressure (mmHg)", min_value=0, max_value=300, value=int(st.session_state.bp))
        st.session_state.sg = st.number_input("Specific Gravity", min_value=1.0, max_value=1.050, step=0.001, format="%.3f", value=float(st.session_state.sg))
        st.session_state.al = st.number_input("Albumin", min_value=0, max_value=5, value=int(st.session_state.al))
    with col2:
        st.session_state.su = st.number_input("Sugar", min_value=0, max_value=5, value=int(st.session_state.su))
        st.session_state.appet = st.selectbox("Appetite", ["good", "poor"], index=["good", "poor"].index(st.session_state.appet))
        st.session_state.pe = st.selectbox("Pedal Edema", ["no", "yes"], index=["no", "yes"].index(st.session_state.pe))
        
    st.markdown("<br>", unsafe_allow_html=True)
    st.button("Next: Blood Chemistry ➡️", on_click=next_step, type="primary")

# ==========================================
# STEP 2: BLOOD CHEMISTRY
# ==========================================
elif st.session_state.step == 2:
    st.subheader("Step 2: Blood Chemistry")
    col1, col2 = st.columns(2)
    with col1:
        st.session_state.bgr = st.number_input("Blood Glucose Random", min_value=0.0, max_value=500.0, value=float(st.session_state.bgr))
        st.session_state.bu = st.number_input("Blood Urea", min_value=0.0, max_value=200.0, value=float(st.session_state.bu))
        st.session_state.sc = st.number_input("Serum Creatinine", min_value=0.0, max_value=20.0, value=float(st.session_state.sc))
        st.session_state.sod = st.number_input("Sodium", min_value=100.0, max_value=200.0, value=float(st.session_state.sod))
    with col2:
        st.session_state.pot = st.number_input("Potassium", min_value=2.0, max_value=10.0, value=float(st.session_state.pot))
        st.session_state.hemo = st.number_input("Hemoglobin", min_value=0.0, max_value=20.0, value=float(st.session_state.hemo))
        st.session_state.pcv = st.number_input("Packed Cell Volume", min_value=0.0, max_value=60.0, value=float(st.session_state.pcv))

    st.markdown("<br>", unsafe_allow_html=True)
    nav_col1, nav_col2 = st.columns([1, 8])
    with nav_col1: st.button("⬅️ Back", on_click=prev_step)
    with nav_col2: st.button("Next: Cell Counts & History ➡️", on_click=next_step, type="primary")

# ==========================================
# STEP 3: CELL COUNTS & HISTORY
# ==========================================
elif st.session_state.step == 3:
    st.subheader("Step 3: Cell Counts & Clinical History")
    col1, col2 = st.columns(2)
    with col1:
        st.session_state.wbcc = st.number_input("White Blood Cell Count", min_value=0.0, max_value=20000.0, value=float(st.session_state.wbcc))
        st.session_state.rbcc = st.number_input("Red Blood Cell Count", min_value=0.0, max_value=10.0, value=float(st.session_state.rbcc))
        st.session_state.rbc = st.selectbox("Red Blood Cells", ["normal", "abnormal"], index=["normal", "abnormal"].index(st.session_state.rbc))
        st.session_state.pc = st.selectbox("Pus Cell", ["normal", "abnormal"], index=["normal", "abnormal"].index(st.session_state.pc))
        st.session_state.pcc = st.selectbox("Pus Cell Clumps", ["notpresent", "present"], index=["notpresent", "present"].index(st.session_state.pcc))
    with col2:
        st.session_state.ba = st.selectbox("Bacteria", ["notpresent", "present"], index=["notpresent", "present"].index(st.session_state.ba))
        st.session_state.htn = st.selectbox("Hypertension", ["no", "yes"], index=["no", "yes"].index(st.session_state.htn))
        st.session_state.dm = st.selectbox("Diabetes Mellitus", ["no", "yes"], index=["no", "yes"].index(st.session_state.dm))
        st.session_state.cad = st.selectbox("Coronary Artery Disease", ["no", "yes"], index=["no", "yes"].index(st.session_state.cad))
        st.session_state.ane = st.selectbox("Anemia", ["no", "yes"], index=["no", "yes"].index(st.session_state.ane))

    st.markdown("<br>", unsafe_allow_html=True)
    nav_col1, nav_col2 = st.columns([1, 8])
    with nav_col1: st.button("⬅️ Back", on_click=prev_step)
    with nav_col2: st.button("Run Assessment Pipeline 🩸", on_click=next_step, type="primary")

# ==========================================
# STEP 4: PREDICTIONS & INTERPRETATION
# ==========================================
elif st.session_state.step == 4:
    st.subheader("Assessment Results")
    
    with st.spinner('Analyzing patient vectors...'):
        time.sleep(0.8) 
        
        FEATURE_ORDER = [
            "age", "bp", "sg", "al", "su",
            "rbc", "pc", "pcc", "ba",
            "bgr", "bu", "sc", "sod", "pot",
            "hemo", "pcv", "wbcc", "rbcc",
            "htn", "dm", "cad", "appet",
            "pe", "ane"
        ]
        
        input_df = pd.DataFrame([{col: st.session_state[col] for col in FEATURE_ORDER}])
        
        gfr_pred = gfr_model.predict(input_df)[0]
        stage = assign_stage(gfr_pred)
        
        if gfr_pred > 30:
            risk_proba = early_model.predict_proba(input_df)[:, 1][0]
        else:
            risk_proba = late_model.predict_proba(input_df)[:, 1][0]

    res_col1, res_col2, res_col3 = st.columns(3)
    res_col1.metric("Estimated GFR (eGFR)", f"{gfr_pred:.2f} mL/min")
    res_col2.metric("Predicted CKD Stage", stage)
    
    with res_col3:
        render_animated_risk_bar(risk_proba)

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    if gfr_pred > 30:
        if risk_proba < 0.2 and gfr_pred > 60:
            st.success("🎉 Low risk of CKD progression.")
        else:
            st.info("ℹ️ Pipeline routed to **Early Detection Model** (eGFR > 30).")
    else:
        st.warning("⚠️ Pipeline routed to **Late-Stage Risk Model** (eGFR ≤ 30). High attention required.")
        st.markdown("#### Clinical Flags")
        # Passing GFR to trigger critical ESRD warning if applicable
        risks = risk_stratification_late(input_df.iloc[0], gfr_pred)
        for r in risks:
            if "No critical" in r: st.success(r)
            else: st.error(r)

    st.markdown("<br>", unsafe_allow_html=True)
    
    with st.container(border=True):
        st.warning("⚠️ **Clinical Decision Support Notice:** This system is an assistive tool to guide medical professionals in their diagnostic workflow. It does not replace clinical judgment.")
        
        st.markdown("#### What these numbers mean")
        st.write(f"The patient's estimated Glomerular Filtration Rate (eGFR) is **{gfr_pred:.2f}**, which places them in **{stage}**. eGFR is a key indicator of how well the kidneys are filtering waste from the blood.")
        
        # Inject the dynamically generated stage guidance here
        st.markdown(get_stage_guidance(stage))
        
        st.markdown("---")
        st.markdown("#### System Performance Metrics")
        
        m_col1, m_col2, m_col3 = st.columns(3)
        
        with m_col1:
            st.markdown("<div style='color: #F8FAFC; margin-bottom: 12px; font-weight: bold; border-bottom: 1px solid #1E293B; padding-bottom: 5px;'>eGFR Regression</div>", unsafe_allow_html=True)
            st.markdown(render_stat_card("R² Score", 0.996, color="#00E676"), unsafe_allow_html=True)
            st.markdown(render_stat_card("Mean Abs Error", 1.82, color="#FFEA00"), unsafe_allow_html=True)
            
        with m_col2:
            st.markdown("<div style='color: #F8FAFC; margin-bottom: 12px; font-weight: bold; border-bottom: 1px solid #1E293B; padding-bottom: 5px;'>Early-Stage Model</div>", unsafe_allow_html=True)
            st.markdown(render_stat_card("Accuracy", 0.92, color="#00E5FF", is_pct=True), unsafe_allow_html=True)
            st.markdown(render_stat_card("ROC-AUC", 0.985, color="#00E5FF"), unsafe_allow_html=True)
            st.markdown(render_stat_card("F1-Score (Class 1)", 0.87, color="#00E5FF"), unsafe_allow_html=True)
            
        with m_col3:
            st.markdown("<div style='color: #F8FAFC; margin-bottom: 12px; font-weight: bold; border-bottom: 1px solid #1E293B; padding-bottom: 5px;'>Late-Stage Model</div>", unsafe_allow_html=True)
            st.markdown(render_stat_card("Accuracy", 0.78, color="#FFEA00", is_pct=True), unsafe_allow_html=True)
            st.markdown(render_stat_card("ROC-AUC", 0.818, color="#FFEA00"), unsafe_allow_html=True)
            st.markdown(render_stat_card("F1-Score (Class 1)", 0.76, color="#FFEA00"), unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("[Dataset Reference: UCI ML Repository (Chronic Kidney Disease)](https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease)")

    st.markdown("<br>", unsafe_allow_html=True)
    st.button("🔄 Start New Assessment", on_click=reset_app)