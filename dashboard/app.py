from pathlib import Path
from datetime import datetime
from io import BytesIO
import zipfile
import sys

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# Add project root to Python's module search path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from simulation.core import load_cycle
from evaluation import compare_all_controllers as baseline

# ============================================================
# VELOCITY | HEV INTELLIGENCE PLATFORM
# ============================================================

st.set_page_config(
    page_title="VELOCITY | HEV Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
DASHBOARD_RESULTS = RESULTS_DIR / "dashboard_runs"

CYCLES = {
    "WLTC Class 3b": {
        "path": ROOT / "data" / "wltc_class3b.csv",
        "description": "Worldwide harmonized light-duty driving cycle",
        "category": "Global standard",
    },
    "EPA FTP-75": {
        "path": ROOT / "data" / "ftp75.csv",
        "description": "US Federal Test Procedure driving cycle",
        "category": "Urban driving",
    },
    "Development Cycle": {
        "path": ROOT / "data" / "development_cycle.csv",
        "description": "Project development driving profile",
        "category": "Development",
    },
}

CONTROLLERS = {
    "Rule-Based EMS": {
        "type": "rule",
        "description": "Conventional rule-based energy management",
        "color": "#8FA8C7",
    },
    "Original V3 SAC": {
        "type": "v3",
        "description": "Original Soft Actor-Critic controller",
        "color": "#F0A35E",
    },
    "SOC Feedback K5": {
        "type": "feedback",
        "description": "State-of-charge feedback controller",
        "color": "#48D8E8",
    },
    "Residual SAC": {
        "type": "residual",
        "description": "SOC feedback with learned SAC residual",
        "color": "#40D6A0",
    },
}

CONTROLLER_ORDER = list(CONTROLLERS.keys())


# ============================================================
# VISUAL DESIGN
# ============================================================

st.markdown(
    """
    <style>
    @import url(
        'https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap'
    );

    :root {
        --bg: #080d16;
        --panel: #111e30;
        --line: rgba(148,163,184,0.16);
        --text: #edf4ff;
        --muted: #91a3bb;
        --cyan: #48d8e8;
        --green: #40d6a0;
    }

    html, body, [class*="css"] {
        font-family: 'Manrope', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(
                ellipse at 80% 0%,
                rgba(26,104,139,.17),
                transparent 35%
            ),
            linear-gradient(
                145deg,
                #080d16 0%,
                #0b1422 55%,
                #09111d 100%
            );
        color: var(--text);
    }

    header[data-testid="stHeader"] {
        background: transparent;
    }

    .block-container {
        max-width: 1550px;
        padding-top: 1.7rem;
        padding-bottom: 3rem;
    }

    section[data-testid="stSidebar"] {
        background: #0b1421;
        border-right: 1px solid var(--line);
    }

    section[data-testid="stSidebar"] * {
        color: var(--text);
    }

    /* High-contrast selectboxes: light field with dark readable text */
    div[data-baseweb="select"] > div {
        background-color: #f1f5f9 !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 9px !important;
    }

    div[data-baseweb="select"] input,
    div[data-baseweb="select"] span,
    div[data-baseweb="select"] svg {
        color: #172033 !important;
        fill: #172033 !important;
    }

    div[data-baseweb="popover"] {
        background-color: #f1f5f9 !important;
    }

    div[data-baseweb="popover"] li {
        color: #172033 !important;
    }

    div[data-baseweb="popover"] li:hover {
        background-color: #dbeafe !important;
    }

    /* Keep dropdown menu options readable */
    ul[role="listbox"] li {
        color: #172033 !important;
    }

    h1, h2, h3 {
        color: var(--text);
        letter-spacing: -0.04em;
    }

    p, label {
        color: var(--muted);
    }

    .hero {
        background:
            radial-gradient(
                circle at 85% 20%,
                rgba(72,216,232,.18),
                transparent 32%
            ),
            linear-gradient(115deg, #12253a, #0d1929 70%);
        border: 1px solid rgba(72,216,232,.24);
        border-radius: 23px;
        padding: 34px 38px;
        margin-bottom: 27px;
    }

    .hero-tag {
        display: inline-block;
        border: 1px solid rgba(72,216,232,.4);
        color: #69e3ee;
        background: rgba(72,216,232,.08);
        border-radius: 30px;
        padding: 7px 13px;
        font-size: 10px;
        letter-spacing: .13em;
        font-weight: 800;
        margin-bottom: 18px;
    }

    .hero-title {
        font-size: 39px;
        font-weight: 800;
        letter-spacing: -.055em;
        color: #f4f9ff;
        line-height: 1.15;
    }

    .hero-subtitle {
        color: #a8bed2;
        font-size: 12px;
        margin-top: 12px;
        letter-spacing: .09em;
        text-transform: uppercase;
    }

    .section-label {
        color: #6edce7;
        font-size: 10px;
        font-weight: 800;
        letter-spacing: .16em;
        text-transform: uppercase;
        margin: 24px 0 12px 0;
    }

    .metric-card {
        background: linear-gradient(145deg, #142338, #101b2a);
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: 19px;
        min-height: 120px;
    }

    .metric-label {
        font-size: 10px;
        color: #9badc3;
        text-transform: uppercase;
        letter-spacing: .11em;
        font-weight: 800;
    }

    .metric-value {
        font-size: 27px;
        color: #f1f7ff;
        font-weight: 800;
        margin-top: 11px;
        letter-spacing: -.04em;
    }

    .metric-foot {
        color: #8298b2;
        font-size: 10px;
        margin-top: 5px;
    }

    .panel {
        background: rgba(17,29,46,.82);
        border: 1px solid var(--line);
        border-radius: 17px;
        padding: 20px;
    }

    .status-pill {
        display: inline-block;
        color: #49dda7;
        background: rgba(64,214,160,.09);
        border: 1px solid rgba(64,214,160,.24);
        border-radius: 30px;
        padding: 6px 12px;
        font-size: 10px;
        font-weight: 800;
        letter-spacing: .08em;
    }

    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, #142338, #101b2a);
        border: 1px solid var(--line);
        border-radius: 15px;
        padding: 15px;
    }

    div[data-testid="stMetricLabel"] {
        color: #a5b5c9;
    }

    div[data-testid="stMetricValue"] {
        color: #f2f7ff;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: #0d1827;
        border-radius: 12px;
        padding: 6px;
    }

    .stTabs [data-baseweb="tab"] {
        color: #a5b5c9;
        border-radius: 9px;
        font-weight: 700;
    }

    .stTabs [aria-selected="true"] {
        background: #1b344b;
        color: #6fe2eb;
    }

    .stButton button {
        border-radius: 10px;
        font-weight: 800;
        min-height: 44px;
    }

    .stDownloadButton button {
        border-radius: 10px;
        font-weight: 700;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 12px;
    }

    hr {
        border-color: var(--line);
    }

    footer, #MainMenu {
        visibility: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# DATA AND MODEL HELPERS
# ============================================================

@st.cache_data(show_spinner=False)
def read_cycle(path_string):
    return load_cycle(path_string)


@st.cache_resource(show_spinner="Loading reinforcement-learning model...")
def load_sac_model(path_string):
    from stable_baselines3 import SAC
    return SAC.load(path_string)


def integrate_kwh(power, time_s):
    return float(
        np.trapezoid(
            np.asarray(power, dtype=float),
            np.asarray(time_s, dtype=float),
        ) / 3600.0
    )


def get_cycle_metrics(t, v):
    distance = float(np.trapezoid(v, t) / 3600.0)

    return {
        "duration": float(t[-1] - t[0]),
        "distance": distance,
        "maximum_speed": float(np.max(v)),
        "average_speed": float(np.mean(v)),
        "samples": len(t),
    }


def metric_card(label, value, foot=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-foot">{foot}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def create_figure():
    fig, ax = plt.subplots(figsize=(12, 4))
    fig.patch.set_facecolor("#101b2a")
    ax.set_facecolor("#101b2a")

    ax.tick_params(colors="#a5b5c9")
    ax.xaxis.label.set_color("#a5b5c9")
    ax.yaxis.label.set_color("#a5b5c9")
    ax.title.set_color("#edf4ff")

    ax.grid(color="#53657a", alpha=0.20)

    for spine in ax.spines.values():
        spine.set_color("#34465b")

    return fig, ax


def finish_chart(fig):
    fig.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def safe_controller_filename(name):
    return name.lower().replace(" ", "_")


def create_export_zip(result):
    buffer = BytesIO()

    with zipfile.ZipFile(
        buffer,
        "w",
        compression=zipfile.ZIP_DEFLATED,
    ) as archive:

        archive.writestr(
            "controller_comparison_summary.csv",
            result["summary_df"].to_csv(index=False),
        )

        for name, df in result["timeseries"].items():
            filename = (
                safe_controller_filename(name)
                + "_timeseries.csv"
            )

            archive.writestr(
                filename,
                df.to_csv(index=False),
            )

    buffer.seek(0)
    return buffer.getvalue()


# ============================================================
# EXPERIMENT RUNNER
# ============================================================

def execute_experiment(
    cycle_name,
    initial_soc_percent,
    selected_mode,
    selected_controller,
    t,
    v,
):
    """
    Reuses the existing validated controller simulation.

    A new output folder is created for every dashboard experiment.
    Existing simulation results and checkpoints are not overwritten.
    """

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    output_folder = (
        DASHBOARD_RESULTS / f"{timestamp}_{cycle_name.lower().replace(' ', '_')}"
    )

    output_folder.mkdir(parents=True, exist_ok=False)

    soc_value = initial_soc_percent / 100.0

    # The existing comparison module uses these global settings.
    old_soc = baseline.INITIAL_SOC
    old_output_dir = baseline.OUTPUT_DIR

    baseline.INITIAL_SOC = soc_value
    baseline.OUTPUT_DIR = str(output_folder)

    try:
        controller_jobs = (
            CONTROLLER_ORDER
            if selected_mode == "Compare all four controllers"
            else [selected_controller]
        )

        needs_v3 = any(
            CONTROLLERS[name]["type"] == "v3"
            for name in controller_jobs
        )

        needs_residual = any(
            CONTROLLERS[name]["type"] == "residual"
            for name in controller_jobs
        )

        v3_model = None
        residual_model = None

        if needs_v3:
            model_path = ROOT / "results" / "sac_model_reward_v3.zip"

            if not model_path.exists():
                raise FileNotFoundError(
                    f"Original V3 model not found: {model_path}"
                )

            v3_model = load_sac_model(str(model_path))

        if needs_residual:
            model_path = ROOT / "results" / "sac_residual_model.zip"

            if not model_path.exists():
                raise FileNotFoundError(
                    f"Residual SAC model not found: {model_path}"
                )

            residual_model = load_sac_model(str(model_path))

        summaries = []
        timeseries = {}

        progress = st.progress(0)
        status = st.empty()

        for index, controller_name in enumerate(controller_jobs):

            status.write(
                f"Running controller {index + 1}/{len(controller_jobs)}: "
                f"**{controller_name}**"
            )

            controller_type = CONTROLLERS[controller_name]["type"]

            summary = baseline.run_controller(
                name=controller_name,
                controller_type=controller_type,
                t=t,
                v=v,
                v3_model=v3_model,
                residual_model=residual_model,
            )

            summary["driving_cycle"] = cycle_name
            summary["distance_km"] = float(
                np.trapezoid(v, t) / 3600.0
            )

            distance = summary["distance_km"]

            summary["fuel_kwh_per_100km"] = (
                summary["fuel_energy_kwh"] / distance * 100.0
                if distance > 0 else np.nan
            )

            summary["equivalent_fuel_kwh_per_100km"] = (
                summary["equivalent_fuel_estimate_kwh"]
                / distance * 100.0
                if distance > 0 else np.nan
            )

            summaries.append(summary)

            filename = (
                f"final_comparison_"
                f"{safe_controller_filename(controller_name)}"
                f"_timeseries.csv"
            )

            timeseries[controller_name] = pd.read_csv(
                output_folder / filename
            )

            progress.progress(
                int((index + 1) / len(controller_jobs) * 100)
            )

        status.success("All requested simulations completed.")

        summary_df = pd.DataFrame(summaries)

        summary_df.to_csv(
            output_folder / "dashboard_comparison_summary.csv",
            index=False,
        )

        return {
            "cycle": cycle_name,
            "initial_soc": initial_soc_percent,
            "mode": selected_mode,
            "summary_df": summary_df,
            "timeseries": timeseries,
            "output_folder": str(output_folder),
            "timestamp": timestamp,
        }

    finally:
        baseline.INITIAL_SOC = old_soc
        baseline.OUTPUT_DIR = old_output_dir


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div style="padding:12px 0 25px 0;">
            <div style="
                font-size:29px;
                font-weight:800;
                letter-spacing:-2px;
                color:#eff8ff;
            ">
                VELOCITY<span style="color:#48d8e8;">.</span>
            </div>
            <div style="
                font-size:9px;
                letter-spacing:2px;
                color:#8298b2;
                font-weight:800;
            ">
                HEV INTELLIGENCE PLATFORM
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### SIMULATION CONTROL")

    selected_cycle = st.selectbox(
        "Driving cycle",
        list(CYCLES.keys()),
    )

    cycle_info = CYCLES[selected_cycle]

    st.caption(cycle_info["description"])

    initial_soc = st.slider(
        "Initial battery SOC",
        min_value=40,
        max_value=80,
        value=70,
        step=5,
        format="%d%%",
    )

    st.markdown("---")

    st.markdown("### CONTROLLER CONFIGURATION")

    simulation_mode = st.radio(
        "Evaluation mode",
        [
            "Compare all four controllers",
            "Run one controller",
        ],
    )

    selected_controller = st.selectbox(
        "Individual controller",
        CONTROLLER_ORDER,
        disabled=(simulation_mode == "Compare all four controllers"),
    )

    st.markdown("---")

    st.markdown("### POWERTRAIN MODEL")

    st.markdown(
        """
        <div style="font-size:12px;line-height:2.1;color:#9aadc4;">
        <b style="color:#e5f1ff;">Vehicle</b> · 1500 kg<br>
        <b style="color:#e5f1ff;">Engine</b> · 60 kW maximum<br>
        <b style="color:#e5f1ff;">Motor</b> · 40 kW maximum<br>
        <b style="color:#e5f1ff;">Battery</b> · 1.5 kWh nominal<br>
        <b style="color:#e5f1ff;">Engine efficiency</b> · 32% fixed<br>
        <b style="color:#e5f1ff;">Battery SOC limits</b> · 40–80%
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")

    run_button = st.button(
        "⚡ EXECUTE SIMULATION",
        width="stretch",
        type="primary",
    )

    st.caption(
        "All calculations execute locally using the project simulation."
    )


# ============================================================
# HERO
# ============================================================

st.markdown(
    """
    <div class="hero">
        <div class="hero-tag">ADVANCED POWERTRAIN ANALYTICS</div>
        <div class="hero-title">
            Hybrid Energy.<br>
            Intelligent Control.
        </div>
        <div class="hero-subtitle">
            Simulation · Reinforcement learning · Battery intelligence
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

col_a, col_b = st.columns([3, 1])

with col_a:
    st.markdown("## Simulation cockpit")
    st.caption(
        "Configure, simulate and compare hybrid electric vehicle "
        "energy-management strategies."
    )

with col_b:
    st.markdown(
        '<div style="text-align:right;padding-top:10px;">'
        '<span class="status-pill">● SIMULATION ENGINE READY</span>'
        '</div>',
        unsafe_allow_html=True,
    )


# ============================================================
# LOAD DRIVING CYCLE
# ============================================================

cycle_path = cycle_info["path"]

try:
    if not cycle_path.exists():
        raise FileNotFoundError(
            f"Driving-cycle file is missing: {cycle_path}"
        )

    t_preview, v_preview = read_cycle(str(cycle_path))

    cycle_metrics = get_cycle_metrics(
        t_preview,
        v_preview,
    )

except Exception as error:
    st.error(f"Driving-cycle loading failed: {error}")
    st.stop()


# ============================================================
# CYCLE PROFILE
# ============================================================

st.markdown(
    '<div class="section-label">DRIVING CYCLE PROFILE</div>',
    unsafe_allow_html=True,
)

st.markdown("### Reference vehicle-speed profile")

fig, ax = create_figure()

ax.plot(
    t_preview,
    v_preview,
    color="#48D8E8",
    linewidth=1.7,
)

ax.set_xlabel("Time (seconds)")
ax.set_ylabel("Vehicle speed (km/h)")
ax.set_title(selected_cycle)

finish_chart(fig)

c1, c2, c3, c4 = st.columns(4)

with c1:
    metric_card(
        "Cycle distance",
        f"{cycle_metrics['distance']:.2f} km",
        "Integrated reference speed",
    )

with c2:
    metric_card(
        "Cycle duration",
        f"{cycle_metrics['duration']/60:.1f} min",
        "Prescribed simulation time",
    )

with c3:
    metric_card(
        "Maximum speed",
        f"{cycle_metrics['maximum_speed']:.1f} km/h",
        "Driving-cycle maximum",
    )

with c4:
    metric_card(
        "Initial battery SOC",
        f"{initial_soc}%",
        "Selected experiment condition",
    )


# ============================================================
# EXECUTE EXPERIMENT
# ============================================================

if run_button:

    try:
        with st.spinner(
            "Running vehicle dynamics and controller simulations..."
        ):

            experiment = execute_experiment(
                cycle_name=selected_cycle,
                initial_soc_percent=initial_soc,
                selected_mode=simulation_mode,
                selected_controller=selected_controller,
                t=t_preview,
                v=v_preview,
            )

            st.session_state["velocity_experiment"] = experiment

        st.success("Simulation completed successfully.")

    except Exception as error:
        st.error(f"Simulation failed: {error}")


# ============================================================
# DISPLAY EXPERIMENT RESULTS
# ============================================================

experiment = st.session_state.get("velocity_experiment")

if experiment is not None:

    summary_df = experiment["summary_df"]
    timeseries = experiment["timeseries"]

    active_cycle = experiment["cycle"]
    active_soc = experiment["initial_soc"]

    st.markdown("---")

    st.markdown(
        f"""
        <span class="status-pill">● EXPERIMENT COMPLETE</span>
        <span style="color:#8095ae;font-size:11px;margin-left:12px;">
            {active_cycle} · Initial SOC {active_soc}%
        </span>
        """,
        unsafe_allow_html=True,
    )

    # --------------------------------------------------------
    # SELECT ACTIVE CONTROLLER FOR DETAILED ANALYSIS
    # --------------------------------------------------------

    available_controllers = list(timeseries.keys())

    default_controller = (
        "Residual SAC"
        if "Residual SAC" in available_controllers
        else available_controllers[0]
    )

    active_controller = st.selectbox(
        "Controller for detailed analysis",
        available_controllers,
        index=available_controllers.index(default_controller),
        key="velocity_active_controller",
    )

    active_df = timeseries[active_controller]

    active_summary = summary_df[
        summary_df["controller"] == active_controller
    ].iloc[0]

    # --------------------------------------------------------
    # KPI ROW
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-label">01 / PERFORMANCE OVERVIEW</div>',
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)

    with k1:
        metric_card(
            "Fuel energy",
            f"{active_summary['fuel_energy_kwh']:.3f} kWh",
            "Integrated fuel input",
        )

    with k2:
        metric_card(
            "Final battery SOC",
            f"{active_summary['final_soc']*100:.2f}%",
            f"Initial SOC: {active_soc}%",
        )

    with k3:
        metric_card(
            "Peak battery temperature",
            f"{active_summary['max_temperature_c']:.2f} °C",
            "Maximum simulated temperature",
        )

    with k4:
        metric_card(
            "Equivalent fuel estimate",
            f"{active_summary['equivalent_fuel_estimate_kwh']:.3f} kWh",
            "Approximate SOC-corrected estimate",
        )

    # --------------------------------------------------------
    # TABS
    # --------------------------------------------------------

    tab_overview, tab_compare, tab_battery, tab_power, tab_data = (
        st.tabs(
            [
                "◈ Overview",
                "⚖ Controller comparison",
                "▣ Battery intelligence",
                "ϟ Powertrain analytics",
                "▤ Research data & export",
            ]
        )
    )

    # ========================================================
    # OVERVIEW
    # ========================================================

    with tab_overview:

        st.markdown(
            '<div class="section-label">EXPERIMENT OVERVIEW</div>',
            unsafe_allow_html=True,
        )

        left, right = st.columns(2)

        with left:

            st.markdown("### Battery SOC trajectory")

            fig, ax = create_figure()

            for name, df in timeseries.items():
                ax.plot(
                    df["time_s"],
                    df["soc"] * 100,
                    label=name,
                    color=CONTROLLERS[name]["color"],
                    linewidth=1.6,
                )

            ax.axhline(
                70,
                color="#D5DCE6",
                linestyle="--",
                linewidth=1,
                alpha=0.7,
                label="70% reference",
            )

            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Battery SOC (%)")
            ax.legend(fontsize=8)

            finish_chart(fig)

        with right:

            st.markdown("### Battery temperature")

            fig, ax = create_figure()

            for name, df in timeseries.items():
                ax.plot(
                    df["time_s"],
                    df["temperature_c"],
                    label=name,
                    color=CONTROLLERS[name]["color"],
                    linewidth=1.6,
                )

            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Temperature (°C)")
            ax.legend(fontsize=8)

            finish_chart(fig)

        st.markdown(
            '<div class="section-label">SIMULATION SUMMARY</div>',
            unsafe_allow_html=True,
        )

        x1, x2, x3, x4 = st.columns(4)

        x1.metric(
            "Distance",
            f"{cycle_metrics['distance']:.2f} km",
        )

        x2.metric(
            "Duration",
            f"{cycle_metrics['duration']/60:.1f} min",
        )

        x3.metric(
            "Minimum SOC",
            f"{active_summary['min_soc']*100:.2f}%",
        )

        x4.metric(
            "Final SOH proxy",
            f"{active_summary['final_soh']*100:.2f}%",
        )

        st.caption(
            "The SOH value is an illustrative simulation proxy, displayed to "
            "two decimal places; it is not a calibrated battery-life prediction."
        )

    # ========================================================
    # CONTROLLER COMPARISON
    # ========================================================

    with tab_compare:

        st.markdown(
            '<div class="section-label">CONTROLLER BENCHMARKING</div>',
            unsafe_allow_html=True,
        )

        st.markdown("### Four-controller performance comparison")

        display_columns = [
            "controller",
            "final_soc",
            "min_soc",
            "fuel_energy_kwh",
            "equivalent_fuel_estimate_kwh",
            "fuel_kwh_per_100km",
            "max_temperature_c",
            "regen_mechanical_kwh",
            "friction_braking_kwh",
        ]

        available_columns = [
            col for col in display_columns
            if col in summary_df.columns
        ]

        display_df = summary_df[available_columns].copy()

        display_df = display_df.rename(
            columns={
                "controller": "Controller",
                "final_soc": "Final SOC",
                "min_soc": "Minimum SOC",
                "fuel_energy_kwh": "Fuel energy (kWh)",
                "equivalent_fuel_estimate_kwh": (
                    "Equivalent fuel estimate (kWh)"
                ),
                "fuel_kwh_per_100km": "Fuel (kWh/100 km)",
                "max_temperature_c": "Peak temperature (°C)",
                "regen_mechanical_kwh": "Regen energy (kWh)",
                "friction_braking_kwh": "Friction braking (kWh)",
            }
        )

        for col in ["Final SOC", "Minimum SOC"]:
            if col in display_df.columns:
                display_df[col] = display_df[col] * 100

        st.dataframe(
            display_df,
            width="stretch",
            hide_index=True,
        )

        st.markdown("### Fuel-energy comparison")

        fig, ax = create_figure()

        positions = np.arange(len(summary_df))
        width = 0.36

        ax.bar(
            positions - width / 2,
            summary_df["fuel_energy_kwh"],
            width,
            label="Raw fuel energy",
            color="#48D8E8",
        )

        ax.bar(
            positions + width / 2,
            summary_df["equivalent_fuel_estimate_kwh"],
            width,
            label="Approx. equivalent fuel",
            color="#40D6A0",
        )

        ax.set_xticks(positions)
        ax.set_xticklabels(
            summary_df["controller"],
            rotation=15,
            ha="right",
        )

        ax.set_ylabel("Energy (kWh)")
        ax.legend(fontsize=8)

        finish_chart(fig)

        st.markdown("### Final battery SOC comparison")

        fig, ax = create_figure()

        colors = [
            CONTROLLERS[name]["color"]
            for name in summary_df["controller"]
        ]

        ax.bar(
            summary_df["controller"],
            summary_df["final_soc"] * 100,
            color=colors,
        )

        ax.axhline(
            70,
            color="#E6EAF0",
            linestyle="--",
            label="70% reference SOC",
        )

        ax.set_ylabel("Final SOC (%)")
        ax.tick_params(axis="x", rotation=15)
        ax.legend(fontsize=8)

        finish_chart(fig)

        st.info(
            "Raw fuel consumption alone does not establish better HEV "
            "efficiency when controllers finish at different battery SOC. "
            "The equivalent-fuel estimate is an approximate correction, "
            "not a calibrated fuel-economy measurement."
        )

    # ========================================================
    # BATTERY INTELLIGENCE
    # ========================================================

    with tab_battery:

        st.markdown(
            '<div class="section-label">BATTERY INTELLIGENCE</div>',
            unsafe_allow_html=True,
        )

        left, right = st.columns(2)

        with left:

            st.markdown("### State of charge")

            fig, ax = create_figure()

            ax.plot(
                active_df["time_s"],
                active_df["soc"] * 100,
                color="#40D6A0",
                linewidth=1.8,
            )

            ax.axhline(
                80,
                color="#E9A36B",
                linestyle="--",
                label="Upper SOC limit",
            )

            ax.axhline(
                40,
                color="#E9A36B",
                linestyle="--",
                label="Lower SOC limit",
            )

            ax.set_xlabel("Time (s)")
            ax.set_ylabel("SOC (%)")
            ax.legend(fontsize=8)

            finish_chart(fig)

        with right:

            st.markdown("### Battery temperature")

            fig, ax = create_figure()

            ax.plot(
                active_df["time_s"],
                active_df["temperature_c"],
                color="#F0A35E",
                linewidth=1.8,
            )

            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Temperature (°C)")

            finish_chart(fig)

        st.markdown("### Battery electrical power")

        fig, ax = create_figure()

        ax.plot(
            active_df["time_s"],
            active_df["battery_kw"],
            color="#48D8E8",
            linewidth=1.4,
        )

        ax.axhline(0, color="white", alpha=0.4)

        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Battery power (kW)")

        finish_chart(fig)

        discharge_energy = integrate_kwh(
            np.maximum(active_df["battery_kw"], 0),
            active_df["time_s"],
        )

        charge_energy = integrate_kwh(
            np.maximum(-active_df["battery_kw"], 0),
            active_df["time_s"],
        )

        battery_loss = integrate_kwh(
            active_df["battery_loss_kw"],
            active_df["time_s"],
        )

        b1, b2, b3 = st.columns(3)

        b1.metric(
            "Battery discharge",
            f"{discharge_energy:.3f} kWh",
        )

        b2.metric(
            "Battery charging",
            f"{charge_energy:.3f} kWh",
        )

        b3.metric(
            "Battery losses",
            f"{battery_loss:.3f} kWh",
        )

        st.info(
            "Positive battery power represents discharge; negative "
            "battery power represents charging. SOH is illustrative "
            "and is not physically calibrated."
        )

    # ========================================================
    # POWERTRAIN ANALYTICS
    # ========================================================

    with tab_power:

        st.markdown(
            '<div class="section-label">POWERTRAIN ANALYTICS</div>',
            unsafe_allow_html=True,
        )

        st.markdown("### Wheel demand and engine output")

        fig, ax = create_figure()

        ax.plot(
            active_df["time_s"],
            active_df["wheel_demand_kw"],
            label="Wheel demand",
            color="#E8EDF5",
            linewidth=1.3,
        )

        ax.plot(
            active_df["time_s"],
            active_df["engine_kw"],
            label="Engine mechanical output",
            color="#48D8E8",
            linewidth=1.4,
        )

        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Mechanical power (kW)")
        ax.legend(fontsize=8)
        finish_chart(fig)

        st.markdown("### Motor propulsion assistance")

        fig, ax = create_figure()
        ax.plot(
            active_df["time_s"],
            np.maximum(active_df["motor_kw"], 0),
            color="#40D6A0",
            linewidth=1.3,
            label="Motor propulsion power",
        )
        ax.axhline(0, color="white", alpha=0.35)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Motor propulsion power (kW)")
        ax.legend(fontsize=8)
        finish_chart(fig)

        st.markdown("### Regenerative braking power")

        fig, ax = create_figure()
        ax.plot(
            active_df["time_s"],
            np.maximum(-active_df["motor_kw"], 0),
            color="#48D8E8",
            linewidth=1.3,
            label="Regenerative mechanical power",
        )
        ax.axhline(0, color="white", alpha=0.35)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Regenerative power (kW)")
        ax.legend(fontsize=8)
        finish_chart(fig)

        st.caption(
            "Motor propulsion and regenerative braking are shown separately. "
            "Regenerative power is plotted as a positive magnitude for readability; "
            "the underlying motor_kw time series retains its original sign convention."
        )

        engine_energy = integrate_kwh(
            active_df["engine_kw"],
            active_df["time_s"],
        )

        motor_positive = integrate_kwh(
            np.maximum(active_df["motor_kw"], 0),
            active_df["time_s"],
        )

        motor_regen = integrate_kwh(
            np.maximum(-active_df["motor_kw"], 0),
            active_df["time_s"],
        )

        p1, p2, p3 = st.columns(3)

        p1.metric(
            "Engine mechanical output",
            f"{engine_energy:.3f} kWh",
        )

        p2.metric(
            "Motor propulsion output",
            f"{motor_positive:.3f} kWh",
        )

        p3.metric(
            "Regenerative mechanical energy",
            f"{motor_regen:.3f} kWh",
        )

        st.markdown("### Braking behaviour")

        fig, ax = create_figure()

        ax.plot(
            active_df["time_s"],
            active_df["friction_brake_kw"],
            color="#F0A35E",
            linewidth=1.4,
        )

        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Friction braking power (kW)")

        finish_chart(fig)

        st.metric(
            "Integrated friction-braking energy",
            f"{integrate_kwh(active_df['friction_brake_kw'], active_df['time_s']):.4f} kWh",
        )

    # ========================================================
    # RESEARCH DATA AND EXPORT
    # ========================================================

    with tab_data:

        st.markdown(
            '<div class="section-label">RESEARCH DATA & EXPORT</div>',
            unsafe_allow_html=True,
        )

        st.markdown("### Simulation timeseries")

        st.dataframe(
            active_df,
            width="stretch",
            height=400,
        )

        st.download_button(
            "↓ DOWNLOAD ACTIVE CONTROLLER CSV",
            data=active_df.to_csv(index=False).encode("utf-8"),
            file_name=(
                safe_controller_filename(active_controller)
                + "_timeseries.csv"
            ),
            mime="text/csv",
        )

        st.markdown("### Experiment summary")

        st.dataframe(
            summary_df,
            width="stretch",
            hide_index=True,
        )

        st.download_button(
            "↓ DOWNLOAD COMPARISON SUMMARY CSV",
            data=summary_df.to_csv(index=False).encode("utf-8"),
            file_name="velocity_controller_comparison.csv",
            mime="text/csv",
        )

        st.download_button(
            "↓ DOWNLOAD COMPLETE EXPERIMENT ZIP",
            data=create_export_zip(experiment),
            file_name=f"velocity_experiment_{experiment['timestamp']}.zip",
            mime="application/zip",
        )

        st.caption(
            f"Experiment files saved locally in: "
            f"{experiment['output_folder']}"
        )

    # ========================================================
    # MODEL DIAGNOSTICS
    # ========================================================

    st.markdown("---")

    st.markdown(
        '<div class="section-label">MODEL DIAGNOSTICS</div>',
        unsafe_allow_html=True,
    )

    d1, d2, d3 = st.columns(3)

    d1.metric(
        "Power balance error",
        f"{active_summary['max_power_balance_error_kw']:.2e} kW",
    )

    d2.metric(
        "Unmet propulsion",
        f"{active_summary['max_unmet_propulsion_kw']:.2e} kW",
    )

    d3.metric(
        "Peak temperature",
        f"{active_summary['max_temperature_c']:.2f} °C",
    )

    if active_summary["max_unmet_propulsion_kw"] < 1e-8:
        st.success(
            "No meaningful unmet propulsion demand was detected "
            "in this simulation."
        )
    else:
        st.warning(
            "Unmet propulsion demand was detected. "
            "Inspect the powertrain timeseries."
        )

    if active_summary["max_power_balance_error_kw"] > 1e-8:
        st.warning(
            "A significant power-balance residual was detected."
        )


# ============================================================
# LANDING SCREEN
# ============================================================

else:

    st.markdown(
        '<div class="section-label">SYSTEM OVERVIEW</div>',
        unsafe_allow_html=True,
    )

    a, b, c = st.columns(3)

    with a:
        metric_card(
            "Vehicle platform",
            "HEV",
            "Longitudinal vehicle dynamics model",
        )

    with b:
        metric_card(
            "Energy source",
            "Hybrid",
            "Engine + motor + battery",
        )

    with c:
        metric_card(
            "Controller architecture",
            "4 strategies",
            "Rule-based, SAC and feedback-based",
        )

    st.markdown(
        '<div class="section-label">AVAILABLE CONTROLLERS</div>',
        unsafe_allow_html=True,
    )

    for name in CONTROLLER_ORDER:
        controller_info = CONTROLLERS[name]

        st.markdown(
            f"""
            <div class="panel" style="margin-bottom:10px;">
                <div style="
                    font-size:15px;
                    font-weight:800;
                    color:{controller_info['color']};
                ">
                    {name}
                </div>
                <div style="
                    color:#91a3bb;
                    font-size:11px;
                    margin-top:5px;
                ">
                    {controller_info['description']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.info(
        "Select the driving cycle, initial battery SOC and evaluation "
        "mode in the sidebar. Then click EXECUTE SIMULATION."
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.markdown(
    """
    <div style="
        display:flex;
        justify-content:space-between;
        flex-wrap:wrap;
        gap:10px;
    ">
        <div style="font-size:11px;color:#8094ad;">
            VELOCITY · HEV INTELLIGENCE PLATFORM
        </div>
        <div style="font-size:11px;color:#8094ad;">
            Research simulation · Not physical vehicle validation
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
