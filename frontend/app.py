import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sys
from pathlib import Path

import streamlit as st
from models_ui import evaluation, explain, learn
from monitor import live, mapping, overview, predictions, reports, spectral
from ui import BASE, S, api, metrics, table

from backend.schema import C, Y

st.set_page_config(page_title="Smart Farm Intelligence", page_icon="🌱", layout="wide")
dark = S.get("theme_choice", "Light") == "Dark"
st.markdown(
    """<style>
[data-testid="stHeader"]{background:transparent;height:2.4rem}
.block-container{padding-top:2.6rem;max-width:1500px}
[data-testid="stSidebar"]{background:#173c30}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],[data-testid="stSidebar"] label{color:#eff6ee!important}
[data-testid="stSidebar"] [role="radiogroup"]{gap:.32rem}
[data-testid="stSidebar"] [role="radiogroup"] label{padding:.22rem 0}
.brand{font-size:24px;letter-spacing:-1px;font-weight:710;color:#eff6ee;line-height:1.15;margin:6px 0 16px}
.brand small{display:block;font-size:12px;font-weight:450;letter-spacing:.03em;color:#bcd3c2;margin:7px 0 22px}
h1{letter-spacing:-.045em;font-size:2.65rem!important}h3{letter-spacing:-.025em}
[data-testid="stMetricValue"]{font-weight:640;letter-spacing:-.04em;font-size:clamp(1.2rem,2.1vw,2rem)}
[data-testid="stMetricValue"] div{white-space:normal;overflow-wrap:anywhere}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p{color:#b9cfbe}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){background:#2a5442;border-radius:6px}
[data-testid="stSidebar"] [role="radiogroup"] label{padding-left:.5rem}
[data-testid="stAppDeployButton"]{display:none}
[data-testid="stVerticalBlockBorderWrapper"]{border-radius:14px}
.source-chip{display:inline-block;color:#32674d;background:#e4f0df;border:1px solid #cbdcc9;padding:4px 12px;border-radius:20px;font-size:12px;font-weight:650}
</style>""",
    unsafe_allow_html=True,
)
if dark:
    st.markdown(
        "<style>.stApp,[data-testid=stHeader]{background:#13241c;color:#e7eee8}.stApp h1,.stApp h2,.stApp h3,.stApp p,.stApp label,.stApp [data-testid=stMetricValue]{color:#e7eee8}</style>",
        unsafe_allow_html=True,
    )
modes = {"Simulation": "simulation", "Dataset": "dataset", "Live rover": "live_rover"}
pages = [
    "Overview",
    "Live Monitoring",
    "Spectral Analysis",
    "Crop-Stress Predictions",
    "GPS Crop-Stress Mapping",
    "Self-Learning Threshold Engine",
    "ML Model Evaluation",
    "Explainable AI",
    "Rover Status",
    "Historical Records and Reports",
    "Simulation Lab",
    "Settings",
]
with st.sidebar:
    st.markdown(
        '<div class="brand">Smart Farm<br>Intelligence<small>Mobile spectral sensing rover</small></div>',
        unsafe_allow_html=True,
    )
    mode = st.selectbox("Operating mode", list(modes), key="operating_mode")
    page = st.radio("Workspace", pages, label_visibility="collapsed")
    st.divider()
    st.caption("NMIT Bengaluru · ECE · 2026–27")
src = modes[mode]
f = {"source": src}
st.markdown(
    '<span class="source-chip">'
    + {
        "simulation": "Simulation · synthetic data",
        "dataset": "Dataset · uploaded records",
        "live_rover": "Live rover · hardware records",
    }[src]
    + "</span>",
    unsafe_allow_html=True,
)
st.title(
    {
        "Overview": "Field overview",
        "GPS Crop-Stress Mapping": "Crop-stress map",
        "Self-Learning Threshold Engine": "Self-learning threshold engine",
    }.get(page, page)
)
if page == "Overview":
    st.caption("AI-Driven Crop Stress Monitoring and Adaptive Learning")
if page in [pages[i] for i in (0, 1, 2, 3, 4, 7, 9)]:
    with st.expander("Filter measurements"):
        a, b, c = st.columns(3)
        field = a.text_input("Field", key="filter_field")
        zone = b.text_input("Zone", key="filter_zone")
        cls = c.selectbox("Prediction class", ["", C, Y])
        a, b = st.columns(2)
        start = a.date_input("From date", value=None)
        end = b.date_input("Through date", value=None)
        f.update(
            {
                k: str(v)
                for k, v in dict(
                    field=field, zone=zone, classification=cls, start=start, end=end
                ).items()
                if v
            }
        )


def simulation():
    st.caption(
        "Generated observations use the synthetic source. The latent plant condition supplies independent simulation truth."
    )
    s = api("simulation/status")
    st.write("Generator status", s["status"])
    with st.form("simulation"):
        a, b, c = st.columns(3)
        count = a.number_input("Samples per batch", 1, 2000, 10)
        seed = b.number_input("Random seed", 0, 2**31, 42)
        zones = c.number_input("Zones", 1, 40, 4)
        field = a.text_input("Field ID", S.get("default_field", "North field"))
        width = b.number_input("Field width (m)", 1.0, 5000.0, 90.0)
        height = c.number_input("Field length (m)", 1.0, 5000.0, 55.0)
        stress = a.slider("Stress proportion", 0.0, 1.0, 0.4)
        noise = b.slider("Measurement noise", 0.0, 0.2, 0.018, step=0.001)
        interval = c.number_input("Interval (seconds)", 0.5, 86400.0, 5.0)
        with st.expander("Failure injection"):
            gps = st.slider("GPS failure probability", 0.0, 1.0, 0.04)
            invalid = st.slider("Invalid value probability", 0.0, 1.0, 0.0)
            missing = st.slider("Missing channel probability", 0.0, 1.0, 0.0)
            disconnect = st.slider("Connectivity loss probability", 0.0, 1.0, 0.0)
        cfg = dict(
            count=count,
            seed=seed,
            zones=zones,
            field_id=field,
            width_m=width,
            height_m=height,
            stress=stress,
            noise=noise,
            interval=interval,
            gps_failure=gps,
            invalid=invalid,
            missing=missing,
            disconnect=disconnect,
        )
        gen = st.form_submit_button("Generate samples", type="primary")
        auto = st.form_submit_button("Start automatic simulation")
        if gen:
            result = api("simulation/generate", "POST", body=cfg)
            st.success(
                f"Stored {result['stored']} · Invalid {result['invalid']} · Disconnected {result['disconnected']}"
            )
        if auto:
            api("simulation/start", "POST", body=cfg)
            st.rerun()
    if st.button("Stop automatic simulation"):
        api("simulation/stop", "POST")
        st.rerun()
    with st.expander("Reset simulation data"):
        confirm = st.checkbox(
            "Delete simulated samples, outcomes and threshold history"
        )
        if st.button("Reset simulation", disabled=not confirm):
            api("simulation/reset", "DELETE", {"confirm": True})
            st.rerun()


def rover():
    r = api("rover/status")
    metrics(
        [
            ("ESP32 connection", "Connected" if r["connected"] else "Offline"),
            ("Last sample", r["last_sample"] or "Unavailable"),
        ]
    )
    table(r["rovers"])
    st.subheader("Connection setup")
    st.write(
        "Use the laptop LAN address, port 8000, and the rover credential in the X-API-Key header. Heartbeat timeout is 30 seconds."
    )
    st.code("POST " + S.get("api_url", BASE) + "/api/v1/samples")
    st.code(
        (Path(__file__).resolve().parents[1] / "firmware/example.json").read_text(),
        language="json",
    )
    if st.button("Test backend connection"):
        st.json(api("health"))
    st.button("Motor controls · hardware integration pending", disabled=True)
    st.subheader("Recent application log")
    table(api("logs"))


def settings():
    st.caption(
        "Select the operating mode in the sidebar. Preferences apply to this dashboard session."
    )
    with st.form("preferences"):
        url = st.text_input("API base URL", S.get("api_url", BASE))
        token = st.text_input(
            "Admin API key", type="password", value=S.get("api_key", "")
        )
        field = st.text_input(
            "Default simulation field", S.get("default_field", "North field")
        )
        refresh = st.number_input(
            "Live refresh (seconds)", 1, 600, S.get("refresh", 10)
        )
        tools = st.checkbox("Show chart toolbar", S.get("tools", False))
        fmt = st.selectbox(
            "Export format", ["csv", "json"], index=int(S.get("export_fmt") == "json")
        )
        theme = st.selectbox("Dashboard theme", ["Light", "Dark"], index=int(dark))
        if st.form_submit_button("Save preferences"):
            S.update(
                api_url=url,
                api_key=token,
                default_field=field,
                refresh=refresh,
                tools=tools,
                export_fmt=fmt,
                theme_choice=theme,
            )
            st.rerun()
    st.caption(
        "Model selection is available in ML Model Evaluation. Batch learning parameters are available in Self-Learning Threshold Engine."
    )


views = [
    lambda: overview(f),
    lambda: live(f),
    lambda: spectral(f),
    lambda: predictions(f),
    lambda: mapping(f),
    lambda: learn(f),
    lambda: evaluation(f),
    lambda: explain(f),
    rover,
    lambda: reports(f),
    simulation,
    settings,
]
views[pages.index(page)]()
