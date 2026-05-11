"""
🎓 OULAD Student Performance Predictor
A modern dark-themed Streamlit web app for predicting student academic success
using the OULAD (Open University Learning Analytics Dataset) ML pipeline.
"""

# pyrefly: ignore [missing-import]
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import io

# ──────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG & CUSTOM CSS
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🎓 Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom modern CSS with Keyframe Animations
st.markdown("""
<style>
    /* ── Import Google Font ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

    /* ── Global ── */
    .stApp {
        font-family: 'Inter', sans-serif;
        background-color: #0f111a;
    }

    /* ── Animations ── */
    @keyframes fadeUp {
        from { opacity: 0; transform: translateY(30px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    @keyframes gradientShift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }

    @keyframes pulseGlow {
        0% { box-shadow: 0 0 0 0 rgba(102, 126, 234, 0.4); }
        70% { box-shadow: 0 0 15px 10px rgba(102, 126, 234, 0); }
        100% { box-shadow: 0 0 0 0 rgba(102, 126, 234, 0); }
    }

    /* ── Hero header ── */
    .hero-title {
        font-size: 3.2rem;
        font-weight: 900;
        background: linear-gradient(270deg, #667eea, #764ba2, #00c9ff, #92fe9d);
        background-size: 300% 300%;
        animation: gradientShift 8s ease infinite;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.2rem;
        line-height: 1.2;
        letter-spacing: -1px;
    }
    .hero-subtitle {
        font-size: 1.15rem;
        color: #a0aec0;
        text-align: center;
        margin-bottom: 2.5rem;
        font-weight: 400;
        animation: fadeUp 0.8s ease-out forwards;
    }

    /* ── Cards (Animated & Glassmorphic) ── */
    .glass-card {
        background: rgba(25, 26, 45, 0.6);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 20px;
        padding: 1.8rem 2rem;
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
        margin-bottom: 1.2rem;
        /* Animation setup */
        opacity: 0;
        animation: fadeUp 0.6s cubic-bezier(0.16, 1, 0.3, 1) forwards;
        transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1);
    }
    
    /* Staggered load effect for columns */
    div[data-testid="column"]:nth-child(1) .glass-card { animation-delay: 0.1s; }
    div[data-testid="column"]:nth-child(2) .glass-card { animation-delay: 0.2s; }
    div[data-testid="column"]:nth-child(3) .glass-card { animation-delay: 0.3s; }
    div[data-testid="column"]:nth-child(4) .glass-card { animation-delay: 0.4s; }

    /* Cool Hover Effect */
    .glass-card:hover {
        transform: translateY(-6px) scale(1.02);
        box-shadow: 0 15px 40px rgba(102, 126, 234, 0.25);
        border: 1px solid rgba(102, 126, 234, 0.4);
        background: rgba(30, 31, 55, 0.8);
    }

    /* ── Prediction badges ── */
    .pred-badge {
        display: inline-block;
        padding: 8px 24px;
        border-radius: 50px;
        font-weight: 800;
        font-size: 1.1rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        animation: pulseGlow 2.5s infinite;
    }
    .badge-excellent {
        background: linear-gradient(135deg, #00c9ff, #92fe9d);
        color: #0a0a0a;
        box-shadow: 0 4px 15px rgba(0, 201, 255, 0.4);
    }
    .badge-verygood {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: #fff;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
    }
    .badge-good {
        background: linear-gradient(135deg, #f7971e, #ffd200);
        color: #0a0a0a;
        box-shadow: 0 4px 15px rgba(247, 151, 30, 0.4);
    }
    .badge-fail {
        background: linear-gradient(135deg, #ff416c, #ff4b2b);
        color: #fff;
        box-shadow: 0 4px 15px rgba(255, 65, 108, 0.4);
    }

    /* ── Stats grid ── */
    .stat-number {
        font-size: 2.8rem;
        font-weight: 900;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .stat-label {
        font-size: 0.85rem;
        color: #a0aec0;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        font-weight: 600;
    }

    /* ── Mode selector tabs styling ── */
    div[data-testid="stTabs"] button {
        font-weight: 600 !important;
        font-size: 1rem !important;
        transition: all 0.2s ease;
    }
    div[data-testid="stTabs"] button:hover {
        color: #667eea !important;
    }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] {
        background-color: rgba(15, 17, 26, 0.95);
        border-right: 1px solid rgba(255,255,255,0.05);
    }

    /* ── Divider ── */
    .gradient-divider {
        height: 2px;
        background: linear-gradient(90deg, transparent, rgba(102,126,234,0.8), rgba(118,75,162,0.8), transparent);
        border: none;
        margin: 2.5rem 0;
        border-radius: 2px;
        opacity: 0.5;
    }

    /* ── Input elements styling (Streamlit native overrides) ── */
    .stTextInput>div>div>input, .stSelectbox>div>div>select, .stNumberInput>div>div>input {
        border-radius: 8px;
    }

    /* ── Footer ── */
    .footer-text {
        text-align: center;
        color: #4a5568;
        font-size: 0.85rem;
        margin-top: 3rem;
        padding: 1rem;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# LOAD MODEL & PREPROCESSING ARTIFACTS
# ──────────────────────────────────────────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(__file__), "saved_models")
DATASET_DIR = os.path.join(os.path.dirname(__file__), "Dataset")


@st.cache_resource
def load_model():
    """Load the single-stage champion model."""
    model_path = os.path.join(MODEL_DIR, "single_stage_champion.pkl")
    if not os.path.exists(model_path):
        return None
    return joblib.load(model_path)


@st.cache_data
def load_reference_datasets():
    """Load the raw CSV datasets for the auto-predict feature."""
    datasets = {}
    files = {
        "assessments": "assessments.csv",
        "courses": "courses.csv",
        "results": "StudentAssesments.csv",
        "info": "studentInfo.csv",
        "reg": "studentRegistration.csv",
        "vle": "studentVle.csv",
    }
    for key, fname in files.items():
        path = os.path.join(DATASET_DIR, fname)
        if os.path.exists(path):
            datasets[key] = pd.read_csv(path)
    return datasets


def get_prediction_badge(pred: str) -> str:
    """Return a styled HTML badge for a prediction label."""
    pred_lower = pred.strip().lower().replace(" ", "")
    if pred_lower == "excellent":
        return f'<span class="pred-badge badge-excellent">{pred}</span>'
    elif pred_lower == "verygood":
        return f'<span class="pred-badge badge-verygood">{pred}</span>'
    elif pred_lower == "good":
        return f'<span class="pred-badge badge-good">{pred}</span>'
    else:
        return f'<span class="pred-badge badge-fail">{pred}</span>'


# ──────────────────────────────────────────────────────────────────────────────
# PREDICTION FUNCTION  (mirrors the notebook's predict_from_raw_csvs)
# ──────────────────────────────────────────────────────────────────────────────
def predict_from_raw_csvs(results_df, ass_df, info_df, reg_df, vle_df, courses_df, model):
    """Assemble features from raw CSVs and predict using the single-stage model."""

    # --- Demographics & Registration ---
    merged = info_df.copy()
    merged = merged.merge(
        reg_df[["id_student", "code_module", "code_presentation", "date_registration"]],
        on=["id_student", "code_module", "code_presentation"],
        how="left",
    )

    merged["date_registration"] = pd.to_numeric(
        merged["date_registration"].astype(str).str.strip(), errors="coerce"
    )
    merged["date_registration"] = merged["date_registration"].fillna(
        merged["date_registration"].median()
    )

    merged = merged.merge(
        courses_df[["code_module", "code_presentation", "module_presentation_length"]],
        on=["code_module", "code_presentation"],
        how="left",
    )
    merged["module_presentation_length"] = merged["module_presentation_length"].fillna(
        merged["module_presentation_length"].median()
    )

    if "imd_band" in merged.columns:
        merged["imd_band"] = merged["imd_band"].fillna("20-30%")

    # --- Homework Features ---
    if "id_assessment" in ass_df.columns and "id_assessment" in results_df.columns:
        grades = pd.merge(results_df, ass_df, on="id_assessment", how="inner")
        homework = grades[grades["assessment_type"] != "Exam"].copy()

        grade_mapping = {
            "Fail": 0, "Pass": 1, "Good": 1,
            "Very Good": 2, "Excellent": 3, "No Submission": 0,
        }
        if "assessmentClass" in homework.columns:
            homework["numeric_score"] = homework["assessmentClass"].map(grade_mapping).fillna(0)
        else:
            homework["numeric_score"] = 0

        avg_scores = (
            homework.groupby(["id_student", "code_module", "code_presentation"])["numeric_score"]
            .mean()
            .reset_index()
        )
        avg_scores.rename(columns={"numeric_score": "avg_hw_score"}, inplace=True)

        if "date_submitted" in homework.columns and "date" in homework.columns:
            homework["date"] = pd.to_numeric(homework["date"], errors="coerce")
            homework["days_late"] = homework["date_submitted"] - homework["date"]
            homework["days_late"] = homework["days_late"].apply(lambda x: x if x > 0 else 0)
            late_by_type = (
                homework.groupby(
                    ["id_student", "code_module", "code_presentation", "assessment_type"]
                )["days_late"]
                .mean()
                .unstack(fill_value=0)
            )
            late_by_type.columns = [f"avg_days_late_{col}" for col in late_by_type.columns]
            late_by_type = late_by_type.reset_index()
            assessment_features = pd.merge(
                avg_scores, late_by_type,
                on=["id_student", "code_module", "code_presentation"], how="outer",
            )
        else:
            assessment_features = avg_scores
    else:
        assessment_features = pd.DataFrame(
            columns=["id_student", "code_module", "code_presentation", "avg_hw_score"]
        )

    # --- Click Features ---
    vle_time = vle_df.copy()
    total_clicks = (
        vle_time.groupby(["id_student", "code_module", "code_presentation"])["sum_click"]
        .sum()
        .reset_index(name="total_click")
    )
    merged = merged.merge(
        total_clicks, on=["id_student", "code_module", "code_presentation"], how="left"
    )
    merged["total_click"] = merged["total_click"].fillna(0)

    if "date" in vle_time.columns:
        clicks_early = (
            vle_time[vle_time["date"] < 50]
            .groupby(["id_student", "code_module", "code_presentation"])["sum_click"]
            .sum()
            .reset_index(name="clicks_early")
        )
        clicks_late = (
            vle_time[vle_time["date"] >= 50]
            .groupby(["id_student", "code_module", "code_presentation"])["sum_click"]
            .sum()
            .reset_index(name="clicks_late")
        )
        click_features = pd.merge(
            clicks_early, clicks_late,
            on=["id_student", "code_module", "code_presentation"], how="outer",
        )
    else:
        click_features = (
            vle_time.groupby(["id_student", "code_module", "code_presentation"])["sum_click"]
            .sum()
            .reset_index(name="clicks_early")
        )
        click_features["clicks_late"] = 0

    # --- Combine Everything ---
    scaffold = merged[["id_student", "code_module", "code_presentation"]].copy()
    scaffold = scaffold.merge(
        assessment_features, on=["id_student", "code_module", "code_presentation"], how="left"
    )
    scaffold = scaffold.merge(
        click_features, on=["id_student", "code_module", "code_presentation"], how="left"
    )

    new_cols = [
        c for c in scaffold.columns
        if c not in ["id_student", "code_module", "code_presentation"]
    ]
    scaffold[new_cols] = scaffold[new_cols].fillna(0)

    for col in new_cols:
        merged[col] = scaffold[col].values

    # Remove targets and noisy features
    noisy_features = [
        "studied_credits", "module_presentation_length", "num_of_prev_attempts",
        "disability", "age_band", "gender", "total_click", "final_result", "final_target",
    ]
    inference_data = merged.drop(
        columns=[c for c in noisy_features if c in merged.columns], errors="ignore"
    )

    preds = model.predict(inference_data)

    results_out = merged[["id_student", "code_module", "code_presentation"]].copy()
    results_out["prediction"] = preds
    return results_out


# ──────────────────────────────────────────────────────────────────────────────
# UI
# ──────────────────────────────────────────────────────────────────────────────
def main():
    # ── Hero ──
    st.markdown('<h1 class="hero-title">Student Performance Predictor</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-subtitle">'
        'Predict whether a student will <strong>Fail</strong>, achieve <strong>Good</strong>, '
        '<strong>Very Good</strong>, or <strong>Excellent</strong> performance — '
        'powered by the OULAD Machine Learning Pipeline.'
        '</p>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

    # ── Load model ──
    model = load_model()
    if model is None:
        st.error(
            "⚠️ Model not found! Make sure `saved_models/single_stage_champion.pkl` exists. "
            "Run the notebook first to train and save models."
        )
        return

    ref_data = load_reference_datasets()
    if not ref_data:
        st.warning("⚠️ Reference datasets not found in `Dataset/` folder.")

    # ── Sidebar ──
    with st.sidebar:
        st.markdown("## 🛠️ How It Works")
        st.markdown(
            """
            This app uses a **HistGradientBoosting** classifier
            trained on the **OULAD** dataset to predict student
            academic outcomes into **4 tiers**:

            - 🟢 **Excellent**
            - 🔵 **Very Good**
            - 🟡 **Good**
            - 🔴 **Fail**
            """
        )
        st.markdown("---")
        st.markdown("### 📊 Model Details")
        st.markdown(
            """
            | Property | Value |
            |---|---|
            | Algorithm | HistGBM |
            | Classes | 4 |
            | Training Data | OULAD |
            | Features | 11 |
            """
        )
        st.markdown("---")
        st.markdown(
            '<p class="footer-text">Built with ❤️ using Streamlit<br>OULAD ML Project © 2026</p>',
            unsafe_allow_html=True,
        )

    # ── Mode Tabs ──
    tab_manual, tab_auto = st.tabs(["✏️  Manual Entry", "📂  CSV / Bulk Upload"])

    # ────────────────────────────────────────────────────────────
    # TAB 1: Manual Entry
    # ────────────────────────────────────────────────────────────
    with tab_manual:
        st.markdown("### Enter Student Data Manually")
        st.markdown(
            "Fill in the fields below with a student's information to get a real-time prediction."
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            code_module = st.selectbox("📚 Module Code", ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG"])
            code_presentation = st.selectbox("📅 Presentation", ["2013B", "2013J", "2014B", "2014J"])
            id_student = st.number_input("🆔 Student ID", min_value=1, value=11391, step=1)
            region = st.selectbox(
                "🌍 Region",
                [
                    "East Anglian Region", "Scotland", "North Western Region",
                    "South East Region", "West Midlands Region", "Wales",
                    "North Region", "Yorkshire Region", "London Region",
                    "South West Region", "East Midlands Region", "Ireland",
                    "South Region",
                ],
            )
            st.markdown('</div>', unsafe_allow_html=True)

        with col2:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            highest_education = st.selectbox(
                "🎓 Highest Education",
                [
                    "HE Qualification", "A Level or Equivalent",
                    "Lower Than A Level", "Post Graduate Qualification",
                    "No Formal quals",
                ],
            )
            imd_band = st.selectbox(
                "📈 IMD Band",
                [
                    "0-10%", "10-20%", "20-30%", "30-40%", "40-50%",
                    "50-60%", "60-70%", "70-80%", "80-90%", "90-100%",
                ],
                index=4,
            )
            date_registration = st.number_input(
                "📅 Registration Date (days before start)", min_value=-500, max_value=300, value=-10
            )
            st.markdown('</div>', unsafe_allow_html=True)

        with col3:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            gender = st.selectbox("⚧ Gender", ["M", "F"])
            age_band = st.selectbox("🎂 Age Band", ["0-35", "35-55", "55<="])
            num_prev = st.number_input("🔁 Previous Attempts", min_value=0, max_value=10, value=0)
            studied_credits = st.number_input("📝 Studied Credits", min_value=30, max_value=600, value=120, step=30)
            disability = st.selectbox("♿ Disability", ["N", "Y"])
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("---")

        if st.button("🚀  Predict Performance", use_container_width=True, type="primary"):
            if "info" not in ref_data:
                st.error("Cannot predict: reference datasets not found.")
                return

            # Build a single-row info dataframe mimicking studentInfo.csv
            student_row = pd.DataFrame([{
                "code_module": code_module,
                "code_presentation": code_presentation,
                "id_student": int(id_student),
                "gender": gender,
                "region": region,
                "highest_education": highest_education,
                "imd_band": imd_band,
                "age_band": age_band,
                "num_of_prev_attempts": int(num_prev),
                "studied_credits": int(studied_credits),
                "disability": disability,
            }])

            with st.spinner("🔮 Analyzing student profile..."):
                try:
                    result = predict_from_raw_csvs(
                        results_df=ref_data["results"],
                        ass_df=ref_data["assessments"],
                        info_df=student_row,
                        reg_df=ref_data["reg"],
                        vle_df=ref_data["vle"],
                        courses_df=ref_data["courses"],
                        model=model,
                    )

                    pred = result["prediction"].iloc[0]

                    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

                    # Result card
                    r1, r2, r3 = st.columns([1, 2, 1])
                    with r2:
                        st.markdown(
                            f"""
                            <div class="glass-card" style="text-align:center; padding: 2.5rem; animation-delay: 0s;">
                                <p style="font-size:1rem; color:#a0aec0; margin-bottom:0.5rem; text-transform: uppercase; letter-spacing: 1px;">
                                    Predicted Performance Tier
                                </p>
                                <div style="font-size: 1.8rem; margin: 1.5rem 0;">
                                    {get_prediction_badge(pred)}
                                </div>
                                <p style="font-size:0.9rem; color:#718096; margin-top:1rem;">
                                    Student <strong>{id_student}</strong> · Module <strong>{code_module}</strong>
                                    · Presentation <strong>{code_presentation}</strong>
                                </p>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                except Exception as e:
                    st.error(f"Prediction failed: {e}")

    # ────────────────────────────────────────────────────────────
    # TAB 2: CSV / Bulk Upload
    # ────────────────────────────────────────────────────────────
    with tab_auto:
        st.markdown("### Bulk Prediction — Upload or Paste CSV Data")
        st.markdown(
            "Upload a CSV file with student data **or** paste raw CSV rows below. "
            "The data should match the `studentInfo.csv` format."
        )

        upload_method = st.radio(
            "Choose input method:",
            ["📁 Upload CSV File", "📋 Paste CSV Rows", "🧪 Load Sample Data"],
            horizontal=True,
        )

        uploaded_df = None

        if upload_method == "📁 Upload CSV File":
            uploaded_file = st.file_uploader(
                "Drop your CSV here",
                type=["csv"],
                help="Upload a CSV matching studentInfo.csv format",
            )
            if uploaded_file is not None:
                uploaded_df = pd.read_csv(uploaded_file)

        elif upload_method == "📋 Paste CSV Rows":
            st.markdown(
                "Paste CSV content below (first row should be column headers):"
            )
            csv_text = st.text_area(
                "CSV Data",
                height=200,
                placeholder=(
                    "code_module,code_presentation,id_student,gender,region,"
                    "highest_education,imd_band,age_band,num_of_prev_attempts,"
                    "studied_credits,disability\n"
                    "AAA,2013J,11391,M,East Anglian Region,HE Qualification,"
                    "90-100%,55<=,0,240,N"
                ),
            )
            if csv_text.strip():
                try:
                    uploaded_df = pd.read_csv(io.StringIO(csv_text))
                except Exception as e:
                    st.error(f"Could not parse CSV: {e}")
                    
        elif upload_method == "🧪 Load Sample Data":
            sample_path = os.path.join(os.path.dirname(__file__), "sample_students.csv")
            if os.path.exists(sample_path):
                st.info("💡 Loaded a sample of 20 random students from the dataset.")
                uploaded_df = pd.read_csv(sample_path)
            else:
                st.error(f"Sample file not found at {sample_path}")

        if uploaded_df is not None:
            st.markdown("#### 👀 Preview")
            st.dataframe(uploaded_df.head(10), use_container_width=True)

            # Stats
            s1, s2, s3 = st.columns(3)
            with s1:
                st.markdown(
                    f'<div class="glass-card" style="text-align:center;">'
                    f'<p class="stat-number">{len(uploaded_df)}</p>'
                    f'<p class="stat-label">Total Rows</p></div>',
                    unsafe_allow_html=True,
                )
            with s2:
                n_cols = len(uploaded_df.columns)
                st.markdown(
                    f'<div class="glass-card" style="text-align:center;">'
                    f'<p class="stat-number">{n_cols}</p>'
                    f'<p class="stat-label">Columns</p></div>',
                    unsafe_allow_html=True,
                )
            with s3:
                n_students = uploaded_df["id_student"].nunique() if "id_student" in uploaded_df.columns else "?"
                st.markdown(
                    f'<div class="glass-card" style="text-align:center;">'
                    f'<p class="stat-number">{n_students}</p>'
                    f'<p class="stat-label">Unique Students</p></div>',
                    unsafe_allow_html=True,
                )

            if st.button("🚀  Run Bulk Prediction", use_container_width=True, type="primary"):
                if "results" not in ref_data:
                    st.error("Reference datasets not loaded.")
                    return

                with st.spinner("🔮 Processing all rows..."):
                    try:
                        results = predict_from_raw_csvs(
                            results_df=ref_data["results"],
                            ass_df=ref_data["assessments"],
                            info_df=uploaded_df,
                            reg_df=ref_data["reg"],
                            vle_df=ref_data["vle"],
                            courses_df=ref_data["courses"],
                            model=model,
                        )

                        st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)
                        st.markdown("### 🎯 Prediction Results")

                        # Summary stats
                        counts = results["prediction"].value_counts()
                        sc1, sc2, sc3, sc4 = st.columns(4)
                        for col_ui, label in zip(
                            [sc1, sc2, sc3, sc4],
                            ["Excellent", "Very Good", "Good", "Fail"],
                        ):
                            with col_ui:
                                ct = counts.get(label, 0)
                                st.markdown(
                                    f'<div class="glass-card" style="text-align:center;">'
                                    f'<p class="stat-number">{ct}</p>'
                                    f'<p style="margin-top: 1rem;">{get_prediction_badge(label)}</p></div>',
                                    unsafe_allow_html=True,
                                )

                        st.markdown("#### 📋 Full Results")
                        st.dataframe(
                            results.style.applymap(
                                lambda v: (
                                    "background-color: rgba(0,201,255,0.15)"
                                    if v == "Excellent"
                                    else "background-color: rgba(102,126,234,0.15)"
                                    if v == "Very Good"
                                    else "background-color: rgba(247,151,30,0.15)"
                                    if v == "Good"
                                    else "background-color: rgba(255,65,108,0.15)"
                                    if v == "Fail"
                                    else ""
                                ),
                                subset=["prediction"],
                            ),
                            use_container_width=True,
                            height=500,
                        )

                        # Download button
                        csv_out = results.to_csv(index=False)
                        st.download_button(
                            "⬇️  Download Results CSV",
                            csv_out,
                            file_name="predictions.csv",
                            mime="text/csv",
                            use_container_width=True,
                        )

                    except Exception as e:
                        st.error(f"Prediction failed: {e}")

    # ── Footer ──
    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="footer-text">🎓 OULAD Student Performance Predictor · '
        'Powered by Scikit-Learn & Streamlit · Built 2026</p>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()