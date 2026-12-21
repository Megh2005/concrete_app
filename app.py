import sys

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import sklearn
import streamlit as st

from sklearn._loss import _loss as sklearn_loss

st.set_page_config(
    page_title="Concrete Strength & Safety Margin Calibration",
    layout="wide",
)


@st.cache_resource
def load_bundle():
    if sklearn.__version__ != "1.6.1":
        st.error(
            "This model was saved with scikit-learn 1.6.1, but the current "
            f"environment has {sklearn.__version__}. Use Python 3.13 or 3.12, "
            "then reinstall the dependencies from requirements.txt."
        )
        st.stop()

    sys.modules.setdefault("_loss", sklearn_loss)
    return joblib.load("concrete_cqr_gbr_bundle.joblib")


bundle = load_bundle()
models = bundle["models"]
q_hat = float(bundle["q_hat"])
feature_columns = bundle["feature_columns"]

st.title("Concrete Strength & Safety Margin Verification")
st.caption(
    "Quantile Regression Gradient Boosting with Conformalized Quantile Regression (CQR)"
)

with st.sidebar:
    st.header("Mix Proportions (kg/m³)")
    cement = st.number_input("Cement", min_value=0.0, value=300.0, step=1.0)
    slag = st.number_input("Blast Furnace Slag", min_value=0.0, value=50.0, step=1.0)
    flyash = st.number_input("Fly Ash", min_value=0.0, value=0.0, step=1.0)
    water = st.number_input("Water", min_value=0.0, value=180.0, step=1.0)
    superplasticizer = st.number_input(
        "Superplasticizer", min_value=0.0, value=5.0, step=0.5
    )
    coarse_agg = st.number_input(
        "Coarse Aggregate", min_value=0.0, value=1000.0, step=5.0
    )
    fine_agg = st.number_input("Fine Aggregate", min_value=0.0, value=800.0, step=5.0)
    age = st.slider("Curing Age (days)", min_value=1, max_value=365, value=28)

    st.divider()
    target_grade = st.selectbox(
        "Target Concrete Grade fck (MPa)",
        options=[15, 20, 25, 30, 35, 40, 45, 50, 60],
        index=2,
    )
    predict_clicked = st.button("Evaluate Mix Reliability", type="primary", use_container_width=True)

if predict_clicked:
    total_binder = cement + slag + flyash
    total_agg = fine_agg + coarse_agg

    if total_binder <= 0 or total_agg <= 0:
        st.error("Total binder and total aggregate must both be greater than zero.")
        st.stop()

    wb_ratio = water / total_binder
    fa_ratio = fine_agg / total_agg

    row = {
        "Cement": cement,
        "Slag": slag,
        "FlyAsh": flyash,
        "Water": water,
        "Superplasticizer": superplasticizer,
        "CoarseAgg": coarse_agg,
        "FineAgg": fine_agg,
        "Age": age,
        "Water_Binder_Ratio": wb_ratio,
        "Fine_TotalAgg_Ratio": fa_ratio,
    }
    input_df = pd.DataFrame([row])[feature_columns]

    raw_lo = float(models[0.05].predict(input_df)[0])
    med = float(models[0.50].predict(input_df)[0])
    raw_hi = float(models[0.95].predict(input_df)[0])
    raw_lo, raw_hi = min(raw_lo, raw_hi), max(raw_lo, raw_hi)

    cqr_lo = raw_lo - q_hat
    cqr_hi = raw_hi + q_hat
    width = cqr_hi - cqr_lo
    gap = cqr_lo - target_grade

    if cqr_lo >= target_grade:
        st.success(f"QC Status for M{target_grade}: PASS (Low Risk)")
        bar_color = "#16a34a"
    elif cqr_lo >= target_grade - 3.0:
        st.warning(f"QC Status for M{target_grade}: BORDERLINE (Adjust Margin)")
        bar_color = "#ca8a04"
    else:
        st.error(f"QC Status for M{target_grade}: FAIL (High Risk)")
        bar_color = "#dc2626"

    col1, col2, col3 = st.columns(3)
    col1.metric("CQR Lower Bound (5%)", f"{cqr_lo:.2f} MPa")
    col2.metric("Median Strength (50%)", f"{med:.2f} MPa")
    col3.metric("CQR Upper Bound (95%)", f"{cqr_hi:.2f} MPa")

    st.divider()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Water / Binder Ratio", f"{wb_ratio:.3f}")
    m2.metric("Safety Gap (Lower - fck)", f"{gap:+.2f} MPa")
    m3.metric("Interval Width", f"{width:.2f} MPa")
    m4.metric("CQR Margin (q_hat)", f"±{q_hat:.2f} MPa")

    fig, ax = plt.subplots(figsize=(9, 2.8), dpi=150)
    ax.barh(
        ["Strength"],
        [cqr_hi - cqr_lo],
        left=[cqr_lo],
        height=0.36,
        color=bar_color,
        alpha=0.28,
        edgecolor=bar_color,
        linewidth=1.8,
        label="CQR 90% Interval",
    )
    ax.barh(
        ["Strength"],
        [raw_hi - raw_lo],
        left=[raw_lo],
        height=0.16,
        color="#334155",
        alpha=0.35,
        label="Raw 90% Interval",
    )
    ax.scatter(
        [med],
        ["Strength"],
        color="#1e3a8a",
        s=110,
        zorder=5,
        label=f"Median ({med:.1f} MPa)",
    )
    ax.axvline(
        target_grade,
        color="#dc2626",
        linestyle="--",
        linewidth=2.0,
        label=f"Target M{target_grade} ({target_grade} MPa)",
    )

    x_min = max(0, min(cqr_lo, target_grade) - 6)
    x_max = max(cqr_hi, target_grade) + 6
    ax.set_xlim(x_min, x_max)
    ax.set_xlabel("Compressive Strength (MPa)")
    ax.set_yticks([])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", linestyle=":", alpha=0.6)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.35), ncol=4, frameon=False)
    plt.tight_layout()

    st.pyplot(fig)
else:
    st.info(
        "Adjust the concrete mix proportions in the sidebar and click **Evaluate Mix Reliability**."
    )