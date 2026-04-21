"""
Rain Prediction in Australia — Interactive Dashboard
=====================================================
Launch:  streamlit run app.py
"""

import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import joblib
import base64
import io
from sklearn.metrics import (
    confusion_matrix, roc_curve, precision_recall_curve,
    f1_score, precision_score, recall_score, accuracy_score
)

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Rain Prediction Australia",
    page_icon=":material/cloud:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Material Symbols + CSS ───────────────────────────────────────────────────
st.markdown("""
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@24,400,1,0" />
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" />
<style>
    /* ── base ─────────────────────────────────────────────────── */
    /* Do not use [class*="st-"] for font-family: it overrides Streamlit's
       Material Symbols font on the sidebar collapse button (ligatures break
       and show raw text like "keyboard_double"). Set the UI font on the app
       root only so icon spans keep Streamlit's Material Symbols rules. */
    html, body, .stApp { font-family: 'Plus Jakarta Sans', sans-serif; }
    .main .block-container { padding-top: 1rem; max-width: 1200px; }

    /* ── icon helper ─────────────────────────────────────────── */
    .mi {
        font-family: 'Material Symbols Rounded';
        font-weight: normal; font-style: normal;
        font-size: 22px; line-height: 1;
        letter-spacing: normal; text-transform: none;
        display: inline-block; white-space: nowrap;
        word-wrap: normal; direction: ltr;
        -webkit-font-smoothing: antialiased;
        vertical-align: middle;
    }

    /* ── page entrance animations ────────────────────────────── */
    @keyframes fadeSlideUp {
        from { opacity: 0; transform: translateY(24px); }
        to   { opacity: 1; transform: translateY(0); }
    }
    @keyframes fadeIn {
        from { opacity: 0; }
        to   { opacity: 1; }
    }
    .anim-enter {
        animation: fadeSlideUp .55s cubic-bezier(.25,.46,.45,.94) both;
    }
    .anim-enter-delay-1 { animation-delay: .08s; }
    .anim-enter-delay-2 { animation-delay: .16s; }
    .anim-enter-delay-3 { animation-delay: .24s; }
    .anim-enter-delay-4 { animation-delay: .32s; }
    .anim-fade { animation: fadeIn .5s ease both; }

    /* ── metric cards ────────────────────────────────────────── */
    .metric-card {
        border-radius: 16px;
        padding: 1.3rem 1.4rem;
        color: white;
        text-align: center;
        box-shadow: 0 8px 32px rgba(0,0,0,.18);
        transition: transform .25s cubic-bezier(.25,.46,.45,.94), box-shadow .25s ease;
    }
    .metric-card:hover {
        transform: translateY(-6px) scale(1.02);
        box-shadow: 0 16px 48px rgba(0,0,0,.28);
    }
    .metric-card .mc-icon { font-size: 28px; opacity: .8; margin-bottom: .25rem; }
    .metric-card .mc-label { font-size: .78rem; opacity: .8; margin-bottom: .15rem; font-weight: 500; text-transform: uppercase; letter-spacing: .5px; }
    .metric-card .mc-value { font-size: 2rem; font-weight: 800; line-height: 1.15; }

    .mc-purple  { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); }
    .mc-green   { background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%); }
    .mc-orange  { background: linear-gradient(135deg, #f2994a 0%, #f2c94c 100%); }
    .mc-red     { background: linear-gradient(135deg, #eb3349 0%, #f45c43 100%); }
    .mc-blue    { background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%); }

    /* ── section headers ─────────────────────────────────────── */
    .sh {
        display: flex; align-items: center; gap: .6rem;
        font-size: 1.35rem; font-weight: 700;
        margin: 1.6rem 0 .7rem 0;
        padding-left: .7rem;
        border-left: 4px solid #667eea;
    }
    .sh .mi { font-size: 24px; color: #667eea; }

    /* ── page title ──────────────────────────────────────────── */
    .page-title {
        display: flex; align-items: center; gap: .7rem;
        font-size: 2rem; font-weight: 800;
        margin-bottom: .3rem;
    }
    .page-title .mi { font-size: 32px; }

    /* ── sidebar ─────────────────────────────────────────────── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    }
    section[data-testid="stSidebar"] * { color: #e0e0e0 !important; }

    .nav-brand {
        display: flex; align-items: center; gap: .55rem;
        font-size: 1.25rem; font-weight: 700;
        padding: .4rem 0 .1rem 0;
    }
    .nav-brand .mi { font-size: 28px; color: #4facfe; }
    .nav-sub { font-size: .78rem; opacity: .55; margin-bottom: .8rem; }

    /* ── export button ───────────────────────────────────────── */
    .export-btn {
        display: inline-flex; align-items: center; gap: .4rem;
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: #fff !important; border: none; border-radius: 8px;
        padding: .45rem 1rem; font-size: .82rem; font-weight: 600;
        cursor: pointer; text-decoration: none;
        transition: transform .2s ease, box-shadow .2s ease;
    }
    .export-btn:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102,126,234,.4);
    }
    .export-btn .mi { font-size: 18px; }

    /* ── probability bar ─────────────────────────────────────── */
    .prob-track { background: #1e1e2f; border-radius: 12px; overflow: hidden; height: 28px; }
    .prob-fill {
        height: 100%; border-radius: 12px;
        transition: width .6s cubic-bezier(.25,.8,.25,1);
    }
</style>
""", unsafe_allow_html=True)


# ── Load artifacts ───────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    return joblib.load("model_artifacts.joblib")

@st.cache_data
def load_raw_data():
    df = pd.read_csv("Dataset.csv", na_values="NA")
    df["Date"] = pd.to_datetime(df["Date"])
    df["Month"] = df["Date"].dt.month
    df["Year"] = df["Date"].dt.year
    return df

try:
    artifacts = load_artifacts()
    df_raw = load_raw_data()
except FileNotFoundError:
    st.error("**model_artifacts.joblib** not found. Run `python train_model.py` first.")
    st.stop()

models        = artifacts["models"]
cv_results    = artifacts["cv_results"]
test_results  = artifacts["test_results"]
X_test        = artifacts["X_test"]
y_test        = artifacts["y_test"]
feature_columns      = artifacts["feature_columns"]
scaler               = artifacts["scaler"]
num_features_to_scale = artifacts["num_features_to_scale"]
medians              = artifacts["medians"]
modes                = artifacts["modes"]
location_means       = artifacts["location_means"]

PLOTLY_TEMPLATE = "plotly_dark"
COLOR_SEQ = ["#667eea", "#38ef7d", "#f2994a", "#eb3349", "#764ba2"]


# ── Helpers ──────────────────────────────────────────────────────────────────
def icon(name):
    return f'<span class="mi">{name}</span>'

def metric_card(label, value, icon_name, css="mc-purple", delay=0):
    d = f"anim-enter anim-enter-delay-{delay}" if delay else "anim-enter"
    st.markdown(
        f'<div class="metric-card {css} {d}">'
        f'<div class="mc-icon">{icon(icon_name)}</div>'
        f'<div class="mc-label">{label}</div>'
        f'<div class="mc-value">{value}</div></div>',
        unsafe_allow_html=True,
    )

def section_header(text, icon_name):
    st.markdown(f'<div class="sh">{icon(icon_name)} {text}</div>', unsafe_allow_html=True)

def page_title(text, icon_name):
    st.markdown(f'<div class="page-title anim-enter">{icon(icon_name)} {text}</div>', unsafe_allow_html=True)

def export_button(fig, filename="chart.png"):
    """Render a download link that exports a Plotly figure as PNG."""
    try:
        img_bytes = fig.to_image(format="png", width=1400, height=700, scale=2)
        b64 = base64.b64encode(img_bytes).decode()
        st.markdown(
            f'<a class="export-btn" href="data:image/png;base64,{b64}" download="{filename}">'
            f'{icon("download")} Export as PNG</a>',
            unsafe_allow_html=True,
        )
    except Exception:
        pass

def transparent_layout(fig, h=400, **kw):
    fig.update_layout(
        height=h, template=PLOTLY_TEMPLATE,
        margin=dict(t=30, b=30, l=20, r=20),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        **kw,
    )
    return fig


# ── Sidebar navigation ──────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f'<div class="nav-brand">{icon("thunderstorm")} Rain Prediction</div>', unsafe_allow_html=True)
    st.markdown('<div class="nav-sub">Australia ML Dashboard</div>', unsafe_allow_html=True)
    st.markdown("---")

    NAV = {
        "Overview":        "dashboard",
        "Explore":         "search",
        "Models":          "trophy",
        "Predict":         "query_stats",
        "Threshold Tuner": "tune",
    }

    page = st.radio(
        "Navigate",
        list(NAV.keys()),
        format_func=lambda x: x,
        index=0,
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown(
        f'<div style="display:flex;align-items:center;gap:.4rem;font-size:.75rem;opacity:.5;">'
        f'{icon("person")} Sahar Sabbagh &mdash; 20220364</div>',
        unsafe_allow_html=True,
    )


# ═════════════════════════════════════════════════════════════════════════════
#  PAGE: OVERVIEW
# ═════════════════════════════════════════════════════════════════════════════
if page == "Overview":
    page_title("Rain Prediction in Australia", "cloud")
    st.markdown(
        '<p class="anim-enter anim-enter-delay-1" style="opacity:.7;margin-bottom:1.2rem;">'
        'An interactive dashboard for exploring weather data and predicting '
        'next-day rainfall using machine learning.</p>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Observations", f"{len(df_raw):,}", "database", "mc-purple", 1)
    with c2:
        metric_card("Features", "23", "category", "mc-green", 2)
    with c3:
        rain_pct = (df_raw["RainTomorrow"] == "Yes").mean() * 100
        metric_card("Rain Days", f"{rain_pct:.1f}%", "water_drop", "mc-orange", 3)
    with c4:
        best_auc = test_results["Gradient Boosting (Tuned)"]["roc_auc"]
        metric_card("Best AUC-ROC", f"{best_auc:.4f}", "speed", "mc-red", 4)

    st.markdown('<div style="height:.8rem"></div>', unsafe_allow_html=True)

    col_left, col_right = st.columns(2)

    with col_left:
        section_header("Target Distribution", "pie_chart")
        target_counts = df_raw["RainTomorrow"].value_counts().reset_index()
        target_counts.columns = ["RainTomorrow", "Count"]
        fig = px.pie(
            target_counts, values="Count", names="RainTomorrow",
            color_discrete_sequence=["#38ef7d", "#eb3349"],
            hole=0.45,
        )
        fig.update_traces(textinfo="percent+label", pull=[0.02, 0.06])
        fig = transparent_layout(fig, h=350)
        st.plotly_chart(fig, use_container_width=True)
        export_button(fig, "target_distribution.png")

    with col_right:
        section_header("Monthly Rain Probability", "calendar_month")
        monthly = df_raw.groupby("Month")["RainTomorrow"].apply(
            lambda x: (x == "Yes").mean() * 100
        ).reset_index()
        monthly.columns = ["Month", "Rain %"]
        fig = px.bar(monthly, x="Month", y="Rain %", color="Rain %", color_continuous_scale="YlOrRd")
        fig = transparent_layout(fig, h=350, xaxis=dict(dtick=1))
        st.plotly_chart(fig, use_container_width=True)
        export_button(fig, "monthly_rain.png")

    section_header("Missing Data Overview", "report_problem")
    missing = df_raw.isnull().sum()
    missing_pct = (missing / len(df_raw) * 100).round(2)
    missing_df = pd.DataFrame({"Column": missing.index, "Missing %": missing_pct.values})
    missing_df = missing_df[missing_df["Missing %"] > 0].sort_values("Missing %", ascending=True)
    fig = px.bar(missing_df, y="Column", x="Missing %", orientation="h",
                 color="Missing %", color_continuous_scale="Reds")
    fig = transparent_layout(fig, h=max(350, len(missing_df) * 25))
    st.plotly_chart(fig, use_container_width=True)
    export_button(fig, "missing_data.png")


# ═════════════════════════════════════════════════════════════════════════════
#  PAGE: EXPLORE
# ═════════════════════════════════════════════════════════════════════════════
elif page == "Explore":
    page_title("Explore the Data", "search")

    locations = sorted(df_raw["Location"].dropna().unique())
    sel_locations = st.multiselect("Filter by Location", locations, default=[])
    df_filt = df_raw if not sel_locations else df_raw[df_raw["Location"].isin(sel_locations)]

    section_header("Feature Distributions by Rain Tomorrow", "bar_chart")
    num_cols = df_filt.select_dtypes(include=np.number).columns.tolist()
    safe_cols = [c for c in num_cols if c not in ("Month", "Year")]
    default_idx = safe_cols.index("Humidity3pm") if "Humidity3pm" in safe_cols else 0
    sel_feat = st.selectbox("Select a numerical feature", safe_cols, index=default_idx)

    fig = px.histogram(
        df_filt.dropna(subset=[sel_feat, "RainTomorrow"]),
        x=sel_feat, color="RainTomorrow", barmode="overlay",
        color_discrete_map={"No": "#38ef7d", "Yes": "#eb3349"},
        opacity=0.7, nbins=60,
    )
    fig = transparent_layout(fig, h=400)
    st.plotly_chart(fig, use_container_width=True)
    export_button(fig, f"distribution_{sel_feat}.png")

    section_header("Correlation Heatmap", "grid_on")
    corr_cols = ["MinTemp", "MaxTemp", "Rainfall", "Evaporation", "Sunshine",
                 "WindGustSpeed", "Humidity9am", "Humidity3pm",
                 "Pressure9am", "Pressure3pm", "Cloud9am", "Cloud3pm",
                 "Temp9am", "Temp3pm"]
    corr_cols = [c for c in corr_cols if c in df_filt.columns]
    corr = df_filt[corr_cols].corr()
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
    fig = transparent_layout(fig, h=600)
    st.plotly_chart(fig, use_container_width=True)
    export_button(fig, "correlation_heatmap.png")

    section_header("Rain Rate by Wind Gust Direction", "air")
    wind_rain = df_filt.dropna(subset=["WindGustDir", "RainTomorrow"]).groupby("WindGustDir")["RainTomorrow"].apply(
        lambda x: (x == "Yes").mean() * 100
    ).reset_index()
    wind_rain.columns = ["Direction", "Rain %"]
    fig = px.bar_polar(wind_rain, r="Rain %", theta="Direction",
                       color="Rain %", color_continuous_scale="YlOrRd")
    fig = transparent_layout(fig, h=500)
    st.plotly_chart(fig, use_container_width=True)
    export_button(fig, "wind_rain_polar.png")


# ═════════════════════════════════════════════════════════════════════════════
#  PAGE: MODELS
# ═════════════════════════════════════════════════════════════════════════════
elif page == "Models":
    page_title("Model Comparison", "trophy")

    section_header("Test Set Metrics", "table_chart")
    rows = []
    for name, res in test_results.items():
        rows.append({
            "Model": name, "Accuracy": res["accuracy"],
            "Precision": res["precision"], "Recall": res["recall"],
            "F1": res["f1"], "AUC-ROC": res["roc_auc"],
        })
    df_metrics = pd.DataFrame(rows).set_index("Model")
    st.dataframe(
        df_metrics.style.highlight_max(axis=0, color="#38ef7d30").format("{:.4f}"),
        use_container_width=True,
    )

    section_header("Metric Comparison", "leaderboard")
    metric_choice = st.selectbox("Select metric", ["Accuracy", "F1", "AUC-ROC", "Precision", "Recall"])
    fig = px.bar(
        df_metrics.reset_index(), x="Model", y=metric_choice,
        color="Model", color_discrete_sequence=COLOR_SEQ, text=metric_choice,
    )
    fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
    fig = transparent_layout(fig, h=450, showlegend=False, yaxis_range=[0, 1.05])
    st.plotly_chart(fig, use_container_width=True)
    export_button(fig, f"model_comparison_{metric_choice}.png")

    col_cm, col_roc = st.columns(2)

    with col_cm:
        section_header("Confusion Matrix", "grid_view")
        cm_model = st.selectbox("Model", list(test_results.keys()),
                                index=len(test_results) - 1, key="cm_sel")
        cm = confusion_matrix(y_test, test_results[cm_model]["y_pred"])
        fig_cm = px.imshow(
            cm, text_auto=True, x=["No Rain", "Rain"], y=["No Rain", "Rain"],
            color_continuous_scale="Blues",
            labels=dict(x="Predicted", y="Actual", color="Count"),
        )
        fig_cm = transparent_layout(fig_cm, h=400)
        st.plotly_chart(fig_cm, use_container_width=True)
        export_button(fig_cm, "confusion_matrix.png")

    with col_roc:
        section_header("ROC Curves", "show_chart")
        fig_roc = go.Figure()
        for i, (name, res) in enumerate(test_results.items()):
            if name == "Baseline (Majority)":
                continue
            fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
            fig_roc.add_trace(go.Scatter(
                x=fpr, y=tpr, mode="lines",
                name=f'{name} (AUC={res["roc_auc"]:.3f})',
                line=dict(color=COLOR_SEQ[i % len(COLOR_SEQ)], width=2.5),
            ))
        fig_roc.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines",
            name="Random", line=dict(dash="dash", color="gray"),
        ))
        fig_roc = transparent_layout(
            fig_roc, h=400,
            xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
            legend=dict(x=0.35, y=0.05, font=dict(size=10)),
        )
        st.plotly_chart(fig_roc, use_container_width=True)
        export_button(fig_roc, "roc_curves.png")

    section_header("Feature Importance (Tuned GB)", "insights")
    gb_tuned = models["Gradient Boosting (Tuned)"]
    importances = gb_tuned.feature_importances_
    feat_imp = pd.DataFrame({
        "Feature": feature_columns, "Importance": importances,
    }).sort_values("Importance", ascending=True).tail(15)
    fig_fi = px.bar(feat_imp, y="Feature", x="Importance", orientation="h",
                    color="Importance", color_continuous_scale="Viridis")
    fig_fi = transparent_layout(fig_fi, h=500)
    st.plotly_chart(fig_fi, use_container_width=True)
    export_button(fig_fi, "feature_importance.png")


# ═════════════════════════════════════════════════════════════════════════════
#  PAGE: PREDICT
# ═════════════════════════════════════════════════════════════════════════════
elif page == "Predict":
    page_title("Live Rain Prediction", "query_stats")
    st.markdown(
        '<p class="anim-enter anim-enter-delay-1" style="opacity:.7;">'
        'Adjust the weather parameters below and watch the predicted probability update in real time.</p>',
        unsafe_allow_html=True,
    )

    gb_tuned = models["Gradient Boosting (Tuned)"]

    col1, col2, col3 = st.columns(3)
    with col1:
        humidity3pm = st.slider("Humidity 3pm (%)", 0.0, 100.0, 50.0, 1.0)
        pressure3pm = st.slider("Pressure 3pm (hPa)", 980.0, 1040.0, 1015.0, 0.5)
        sunshine = st.slider("Sunshine (hours)", 0.0, 14.0, 8.0, 0.5)
        rainfall = st.slider("Rainfall (mm)", 0.0, 50.0, 0.0, 0.5)
    with col2:
        humidity9am = st.slider("Humidity 9am (%)", 0.0, 100.0, 70.0, 1.0)
        pressure9am = st.slider("Pressure 9am (hPa)", 980.0, 1040.0, 1017.0, 0.5)
        cloud3pm = st.slider("Cloud 3pm (oktas)", 0.0, 9.0, 4.0, 1.0)
        wind_gust = st.slider("Wind Gust Speed (km/h)", 0.0, 130.0, 40.0, 1.0)
    with col3:
        temp_max = st.slider("Max Temp (C)", -5.0, 50.0, 25.0, 0.5)
        temp_min = st.slider("Min Temp (C)", -10.0, 35.0, 12.0, 0.5)
        rain_today = st.selectbox("Rain Today?", ["No", "Yes"])
        month = st.selectbox("Month", list(range(1, 13)), index=0)

    input_dict = {c: 0.0 for c in feature_columns}
    input_dict.update({
        "Humidity3pm": humidity3pm, "Humidity9am": humidity9am,
        "Pressure3pm": pressure3pm, "Pressure9am": pressure9am,
        "Sunshine": sunshine, "Rainfall": rainfall,
        "Cloud3pm": cloud3pm, "Cloud9am": cloud3pm,
        "WindGustSpeed": wind_gust, "MaxTemp": temp_max, "MinTemp": temp_min,
        "Temp9am": (temp_min + temp_max) / 2, "Temp3pm": temp_max - 1,
        "Evaporation": medians.get("Evaporation", 4.8),
        "WindSpeed9am": medians.get("WindSpeed9am", 9.0),
        "WindSpeed3pm": medians.get("WindSpeed3pm", 13.0),
        "RainToday": 1 if rain_today == "Yes" else 0,
        "Month": month,
    })
    loc_keys = list(location_means.keys()) if hasattr(location_means, "keys") else list(location_means.index)
    input_dict["Location"] = location_means[loc_keys[0]]

    input_df = pd.DataFrame([input_dict])[feature_columns]
    for col in num_features_to_scale:
        if col in input_df.columns:
            input_df[col] = scaler.transform(input_df[num_features_to_scale])[0][num_features_to_scale.index(col)]

    prob = gb_tuned.predict_proba(input_df)[0][1]
    pred = "Rain" if prob >= 0.5 else "No Rain"
    pct = prob * 100
    bar_color = f"hsl({max(0, 120 - pct * 1.2)}, 80%, 50%)"

    st.markdown("---")
    section_header("Prediction Result", "bolt")

    res_c1, res_c2 = st.columns([1, 2])
    with res_c1:
        if pred == "Rain":
            metric_card("Prediction", "RAIN", "rainy", "mc-red")
        else:
            metric_card("Prediction", "NO RAIN", "sunny", "mc-green")

    with res_c2:
        st.markdown(f'<p style="font-weight:700;margin-bottom:.4rem;">Rain Probability: {pct:.1f}%</p>',
                    unsafe_allow_html=True)
        st.markdown(
            f'<div class="prob-track">'
            f'<div class="prob-fill" style="width:{pct}%;background:{bar_color};"></div></div>',
            unsafe_allow_html=True,
        )

    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number", value=pct,
        number={"suffix": "%", "font": {"size": 48}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1},
            "bar": {"color": bar_color},
            "bgcolor": "#1e1e2f",
            "steps": [
                {"range": [0, 30], "color": "rgba(56,239,125,.19)"},
                {"range": [30, 60], "color": "rgba(242,153,74,.19)"},
                {"range": [60, 100], "color": "rgba(235,51,73,.19)"},
            ],
            "threshold": {"line": {"color": "white", "width": 3}, "thickness": 0.8, "value": 50},
        },
    ))
    fig_gauge = transparent_layout(fig_gauge, h=300)
    st.plotly_chart(fig_gauge, use_container_width=True)
    export_button(fig_gauge, "prediction_gauge.png")


# ═════════════════════════════════════════════════════════════════════════════
#  PAGE: THRESHOLD TUNER
# ═════════════════════════════════════════════════════════════════════════════
elif page == "Threshold Tuner":
    page_title("Decision Threshold Tuner", "tune")
    st.markdown(
        '<p class="anim-enter anim-enter-delay-1" style="opacity:.7;">'
        'Drag the threshold slider to see how precision, recall, F1, and the '
        'confusion matrix change in real time on the <b>held-out test set</b>.</p>',
        unsafe_allow_html=True,
    )

    model_name = st.selectbox("Model", [n for n in test_results if n != "Baseline (Majority)"],
                              index=len(test_results) - 2)
    y_prob = test_results[model_name]["y_prob"]
    threshold = st.slider("Decision Threshold", 0.0, 1.0, 0.5, 0.01)

    y_pred_t = (y_prob >= threshold).astype(int)
    acc_t  = accuracy_score(y_test, y_pred_t)
    prec_t = precision_score(y_test, y_pred_t, zero_division=0)
    rec_t  = recall_score(y_test, y_pred_t, zero_division=0)
    f1_t   = f1_score(y_test, y_pred_t, zero_division=0)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Accuracy", f"{acc_t:.4f}", "check_circle", "mc-purple", 1)
    with c2:
        metric_card("Precision", f"{prec_t:.4f}", "target", "mc-green", 2)
    with c3:
        metric_card("Recall", f"{rec_t:.4f}", "radar", "mc-orange", 3)
    with c4:
        metric_card("F1 Score", f"{f1_t:.4f}", "star", "mc-red", 4)

    col_left, col_right = st.columns(2)

    with col_left:
        section_header("Confusion Matrix", "grid_view")
        cm = confusion_matrix(y_test, y_pred_t)
        fig_cm = px.imshow(
            cm, text_auto=True, x=["No Rain", "Rain"], y=["No Rain", "Rain"],
            color_continuous_scale="Blues",
            labels=dict(x="Predicted", y="Actual", color="Count"),
        )
        fig_cm = transparent_layout(fig_cm, h=400)
        st.plotly_chart(fig_cm, use_container_width=True)
        export_button(fig_cm, "threshold_confusion_matrix.png")

    with col_right:
        section_header("Precision-Recall Curve", "ssid_chart")
        prec_arr, rec_arr, thresholds_pr = precision_recall_curve(y_test, y_prob)
        fig_pr = go.Figure()
        fig_pr.add_trace(go.Scatter(
            x=rec_arr, y=prec_arr, mode="lines",
            name="PR Curve", line=dict(color="#667eea", width=2.5),
        ))
        idx = np.argmin(np.abs(thresholds_pr - threshold))
        fig_pr.add_trace(go.Scatter(
            x=[rec_arr[idx]], y=[prec_arr[idx]], mode="markers",
            name=f"Threshold={threshold:.2f}",
            marker=dict(size=14, color="#eb3349", symbol="x"),
        ))
        fig_pr = transparent_layout(fig_pr, h=400,
                                    xaxis_title="Recall", yaxis_title="Precision")
        st.plotly_chart(fig_pr, use_container_width=True)
        export_button(fig_pr, "precision_recall_curve.png")

    section_header("ROC Curve with Operating Point", "show_chart")
    fpr, tpr, thresholds_roc = roc_curve(y_test, y_prob)
    fig_roc = go.Figure()
    fig_roc.add_trace(go.Scatter(
        x=fpr, y=tpr, mode="lines",
        name="ROC", line=dict(color="#667eea", width=2.5),
    ))
    idx_roc = np.argmin(np.abs(thresholds_roc - threshold))
    fig_roc.add_trace(go.Scatter(
        x=[fpr[idx_roc]], y=[tpr[idx_roc]], mode="markers",
        name=f"Threshold={threshold:.2f}",
        marker=dict(size=14, color="#eb3349", symbol="x"),
    ))
    fig_roc.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines",
        name="Random", line=dict(dash="dash", color="gray"),
    ))
    fig_roc = transparent_layout(
        fig_roc, h=450,
        xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
    )
    st.plotly_chart(fig_roc, use_container_width=True)
    export_button(fig_roc, "threshold_roc_curve.png")
