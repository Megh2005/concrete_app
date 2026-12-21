import sys

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import sklearn
import streamlit as st

from sklearn._loss import _loss as sklearn_loss

st.set_page_config(
    page_title="Concrete Strength | Mix Assurance",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --dashboard-border: rgba(127, 127, 127, 0.4);
        --dashboard-card: rgba(127, 127, 127, 0.07);
        --dashboard-accent: #2457a7;
    }
    .stApp {
        background: transparent !important;
        color: inherit !important;
    }
    [data-testid="stHeader"] {
        background: transparent !important;
    }
    [data-testid="stSidebar"] {
        background: transparent !important;
        border-right: 1px solid var(--dashboard-border);
    }
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: inherit;
        letter-spacing: -0.02em;
    }
    .block-container {
        max-width: 1440px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    .eyebrow {
        color: inherit;
        font-size: 0.76rem;
        font-weight: 750;
        letter-spacing: 0.12em;
        margin: 0 0 0.55rem 0;
        opacity: 0.78;
        text-transform: uppercase;
    }
    .hero-title {
        color: inherit;
        font-size: clamp(2rem, 3.2vw, 2.85rem);
        font-weight: 750;
        letter-spacing: -0.045em;
        line-height: 1.08;
        margin: 0;
    }
    .hero-copy {
        color: inherit;
        font-size: 1.02rem;
        line-height: 1.6;
        margin: 0.8rem 0 1.8rem 0;
        opacity: 0.78;
        max-width: 760px;
    }
    .section-heading {
        color: inherit;
        font-size: 1.18rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin: 0 0 0.15rem 0;
    }
    .section-copy {
        color: inherit;
        font-size: 0.9rem;
        margin: 0 0 1rem 0;
        opacity: 0.76;
    }
    .metric-card {
        background: var(--dashboard-card);
        border: 1px solid var(--dashboard-border);
        border-radius: 14px;
        box-shadow: 0 3px 12px rgba(0, 0, 0, 0.06);
        color: inherit;
        height: 100%;
        min-height: 116px;
        padding: 1rem 1.1rem;
    }
    .metric-label {
        color: inherit;
        font-size: 0.79rem;
        font-weight: 650;
        line-height: 1.4;
        margin: 0 0 0.72rem 0;
        opacity: 0.76;
    }
    .metric-value {
        color: inherit;
        font-size: clamp(1.3rem, 2vw, 1.8rem);
        font-weight: 750;
        letter-spacing: -0.035em;
        line-height: 1.15;
        margin: 0;
    }
    .status-banner {
        align-items: flex-start;
        border: 1px solid;
        border-radius: 14px;
        display: flex;
        gap: 1rem;
        margin: 1rem 0 1.6rem 0;
        padding: 1.1rem 1.25rem;
    }
    .status-banner.pass {
        background: rgba(22, 163, 74, 0.12);
        border-color: rgba(22, 163, 74, 0.55);
        border-left: 6px solid #16a34a;
        color: inherit;
    }
    .status-banner.borderline {
        background: rgba(202, 138, 4, 0.13);
        border-color: rgba(202, 138, 4, 0.58);
        border-left: 6px solid #ca8a04;
        color: inherit;
    }
    .status-banner.fail {
        background: rgba(220, 38, 38, 0.12);
        border-color: rgba(220, 38, 38, 0.55);
        border-left: 6px solid #dc2626;
        color: inherit;
    }
    .status-title {
        font-size: 1rem;
        font-weight: 800;
        letter-spacing: 0.045em;
        margin: 0 0 0.2rem 0;
    }
    .status-copy {
        font-size: 0.9rem;
        line-height: 1.5;
        margin: 0;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: transparent !important;
        border-color: var(--dashboard-border);
        border-radius: 14px;
        box-shadow: 0 3px 12px rgba(0, 0, 0, 0.06);
    }
    button[data-testid="stBaseButton-primaryFormSubmit"],
    [data-testid="stFormSubmitButton"] button {
        background: var(--dashboard-accent) !important;
        border: 1px solid var(--dashboard-accent) !important;
        border-radius: 10px;
        color: #ffffff !important;
        font-weight: 700;
        min-height: 2.9rem;
    }
    button[data-testid="stBaseButton-primaryFormSubmit"] p,
    [data-testid="stFormSubmitButton"] button p {
        color: #ffffff !important;
    }
    button[data-testid="stBaseButton-primaryFormSubmit"]:hover,
    [data-testid="stFormSubmitButton"] button:hover {
        background: #1d4789 !important;
        border-color: #1d4789 !important;
        color: #ffffff !important;
    }
    button:focus-visible,
    input:focus-visible,
    [role="combobox"]:focus-visible,
    [role="slider"]:focus-visible {
        outline: 3px solid #3b82f6 !important;
        outline-offset: 2px;
    }
    [data-testid="stNumberInput"] [data-baseweb="input"],
    [data-testid="stSelectbox"] [data-baseweb="select"] > div {
        background: var(--dashboard-card) !important;
        border-color: var(--dashboard-border) !important;
        color: inherit !important;
    }
    [data-testid="stNumberInput"] input,
    [data-testid="stSelectbox"] [role="combobox"] {
        background: transparent !important;
        color: inherit !important;
    }
    [data-testid="stNumberInput"] button {
        background: transparent !important;
        border-color: var(--dashboard-border) !important;
        color: inherit !important;
    }
    [data-testid="stNumberInput"] button svg {
        fill: currentColor;
    }
    [data-testid="stNumberInput"] button:hover:not(:disabled) {
        background: var(--dashboard-accent) !important;
        color: #ffffff !important;
    }
    [data-testid="stNumberInput"] button:disabled {
        opacity: 0.48;
    }
    [data-testid="stNumberInput"] [data-baseweb="input"]:focus-within,
    [data-testid="stSelectbox"] [data-baseweb="select"]:focus-within > div {
        border-color: var(--dashboard-accent) !important;
    }
    hr {
        border-color: var(--dashboard-border);
        margin: 1.6rem 0;
    }
    @media (max-width: 760px) {
        .block-container {
            padding-left: 1rem;
            padding-right: 1rem;
        }
        .metric-card {
            min-height: 100px;
            padding: 0.9rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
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


def metric_card(label, value):
    st.markdown(
        f"""
        <div class="metric-card">
            <p class="metric-label">{label}</p>
            <p class="metric-value">{value}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


bundle = load_bundle()
models = bundle["models"]
q_hat = float(bundle["q_hat"])
feature_columns = bundle["feature_columns"]

st.markdown('<p class="eyebrow">Mix assurance · CQR 90% interval</p>', unsafe_allow_html=True)
st.markdown(
    '<h1 class="hero-title">Concrete strength &amp; safety margin</h1>',
    unsafe_allow_html=True,
)
st.markdown(
    """
    <p class="hero-copy">
        Evaluate a concrete mix against its target grade using quantile gradient
        boosting and conformalized uncertainty bounds. Enter the mix proportions
        in the sidebar to generate a calibrated strength assessment.
    </p>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## Mix design")
    st.caption("All material quantities are entered by mass per unit volume.")

    with st.form("mix_design", border=False):
        st.markdown("### Binder & water")
        cement = st.number_input("Cement (kg/m³)", min_value=0.0, value=300.0, step=1.0)
        slag = st.number_input(
            "Blast Furnace Slag (kg/m³)", min_value=0.0, value=50.0, step=1.0
        )
        flyash = st.number_input("Fly Ash (kg/m³)", min_value=0.0, value=0.0, step=1.0)
        water = st.number_input("Water (kg/m³)", min_value=0.0, value=180.0, step=1.0)
        superplasticizer = st.number_input(
            "Superplasticizer (kg/m³)", min_value=0.0, value=5.0, step=0.5
        )

        st.markdown("### Aggregates & curing")
        coarse_agg = st.number_input(
            "Coarse Aggregate (kg/m³)", min_value=0.0, value=1000.0, step=5.0
        )
        fine_agg = st.number_input(
            "Fine Aggregate (kg/m³)", min_value=0.0, value=800.0, step=5.0
        )
        age = st.slider("Curing Age (days)", min_value=1, max_value=365, value=28)

        st.markdown("### Acceptance target")
        target_grade = st.selectbox(
            "Target Concrete Grade fck (MPa)",
            options=[15, 20, 25, 30, 35, 40, 45, 50, 60],
            index=2,
        )
        predict_clicked = st.form_submit_button(
            "Evaluate mix reliability",
            type="primary",
            width="stretch",
        )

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
        status = "PASS"
        status_class = "pass"
        status_copy = "The calibrated lower bound meets or exceeds the target grade."
    elif cqr_lo >= target_grade - 3.0:
        status = "BORDERLINE"
        status_class = "borderline"
        status_copy = "The calibrated lower bound is within 3 MPa below the target; review the mix margin."
    else:
        status = "FAIL"
        status_class = "fail"
        status_copy = "The calibrated lower bound is more than 3 MPa below the target grade."

    st.markdown(
        f"""
        <div class="status-banner {status_class}" role="status">
            <div>
                <p class="status-title">QUALITY CONTROL · {status} · M{target_grade}</p>
                <p class="status-copy">{status_copy}</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<p class="section-heading">Predicted compressive strength</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="section-copy">Quantile model estimates with conformal calibration applied to the 90% interval.</p>',
        unsafe_allow_html=True,
    )
    strength_columns = st.columns(3)
    with strength_columns[0]:
        metric_card("CQR Lower Bound (5%) (MPa)", f"{cqr_lo:.2f} MPa")
    with strength_columns[1]:
        metric_card("Median Strength (50%) (MPa)", f"{med:.2f} MPa")
    with strength_columns[2]:
        metric_card("CQR Upper Bound (95%) (MPa)", f"{cqr_hi:.2f} MPa")

    st.markdown("")
    st.markdown('<p class="section-heading">Mix ratios &amp; safety margin</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="section-copy">Dimensionless mix ratios and calibrated acceptance metrics.</p>',
        unsafe_allow_html=True,
    )
    ratio_columns = st.columns(3)
    ratio_metrics = [
        ("Water-to-Binder Ratio (dimensionless)", f"{wb_ratio:.3f}"),
        ("Fine-to-Total Aggregate Ratio (dimensionless)", f"{fa_ratio:.3f}"),
        ("Safety Gap (MPa)", f"{gap:+.2f} MPa"),
        ("Interval Width (MPa)", f"{width:.2f} MPa"),
        ("CQR Margin (MPa)", f"±{q_hat:.2f} MPa"),
    ]
    for index, (label, value) in enumerate(ratio_metrics):
        with ratio_columns[index % len(ratio_columns)]:
            metric_card(label, value)

    st.markdown("")
    st.markdown('<p class="section-heading">Strength interval comparison</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="section-copy">Raw model interval versus the conformalized interval, with the predicted median and target threshold.</p>',
        unsafe_allow_html=True,
    )

    fig, ax = plt.subplots(figsize=(11, 4.2), dpi=160)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    cqr_color = "#2457a7"
    raw_color = "#94a3b8"
    median_color = "#152e59"
    target_color = "#d14343"
    ax.barh(
        1,
        cqr_hi - cqr_lo,
        left=cqr_lo,
        height=0.34,
        color=cqr_color,
        alpha=0.88,
        edgecolor=cqr_color,
        linewidth=1.2,
        label="CQR-calibrated 90% interval",
        zorder=2,
    )
    ax.barh(
        0,
        raw_hi - raw_lo,
        left=raw_lo,
        height=0.34,
        color=raw_color,
        alpha=0.88,
        edgecolor=raw_color,
        linewidth=1.2,
        label="Raw 90% interval",
        zorder=2,
    )
    ax.axvline(
        med,
        color=median_color,
        linestyle="-.",
        linewidth=1.8,
        label=f"Predicted median ({med:.2f} MPa)",
        zorder=3,
    )
    ax.axvline(
        target_grade,
        color=target_color,
        linestyle="--",
        linewidth=1.8,
        label=f"Target grade fck ({target_grade} MPa)",
        zorder=3,
    )
    ax.set_yticks([1, 0], ["CQR-calibrated 90%", "Raw 90%"])
    ax.set_xlabel("Compressive Strength (MPa)", labelpad=12, color="#475569")
    ax.set_xlim(
        max(0, min(cqr_lo, raw_lo, med, target_grade) - 6),
        max(cqr_hi, raw_hi, med, target_grade) + 6,
    )
    ax.tick_params(axis="x", colors="#64748b", labelsize=9)
    ax.tick_params(axis="y", colors="#334155", labelsize=10, length=0, pad=12)
    ax.grid(axis="x", color="#e2e8f0", linestyle=":", linewidth=1)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.16),
        ncol=2,
        frameon=False,
        fontsize=9,
    )
    fig.tight_layout(pad=1.5)

    with st.container(border=True):
        st.pyplot(fig, width="stretch")
    plt.close(fig)

    st.caption(
        "QC thresholds: Pass when the CQR lower bound meets fck; Borderline when it is within 3 MPa below fck; Fail when it is more than 3 MPa below fck."
    )
else:
    st.info("Enter the mix design in the sidebar, then select **Evaluate mix reliability**.")
