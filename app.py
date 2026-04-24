import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import time
from datetime import datetime
from ai_engine import RocketAnomalyDetector

# ── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Mission Control — AI Telemetry",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #0a0e1a; color: #e0e6f0; }

    [data-testid="stSidebar"] {
        background-color: #0d1224;
        border-right: 1px solid #1e2d4a;
    }
    [data-testid="metric-container"] {
        background-color: #111827;
        border: 1px solid #1e3a5f;
        border-radius: 10px;
        padding: 15px;
    }
    h1, h2, h3 {
        color: #4fc3f7 !important;
        font-family: 'Courier New', monospace;
        letter-spacing: 2px;
    }
    hr { border-color: #1e3a5f; }

    .section-header {
        background: linear-gradient(90deg, #0d1224, #111827);
        border-left: 3px solid #4fc3f7;
        padding: 8px 16px;
        border-radius: 0 8px 8px 0;
        font-family: 'Courier New', monospace;
        color: #4fc3f7;
        font-size: 14px;
        letter-spacing: 3px;
        margin: 8px 0;
    }
    .warning-box {
        background-color: #2a1a0a;
        border: 2px solid #ff9800;
        border-radius: 10px;
        padding: 10px 16px;
        margin: 4px 0;
        font-family: 'Courier New', monospace;
        color: #ffb74d;
        font-size: 13px;
    }
    .critical-box {
        background-color: #2a0a0a;
        border: 2px solid #ff4444;
        border-radius: 10px;
        padding: 10px 16px;
        margin: 4px 0;
        font-family: 'Courier New', monospace;
        color: #ff8a80;
        font-size: 13px;
    }
    .ok-box {
        background-color: #0a1a0a;
        border: 2px solid #00e676;
        border-radius: 10px;
        padding: 10px 16px;
        margin: 4px 0;
        font-family: 'Courier New', monospace;
        color: #69f0ae;
        font-size: 13px;
    }
    .ai-box {
        background-color: #0d0a2a;
        border: 2px solid #7c4dff;
        border-radius: 10px;
        padding: 10px 16px;
        margin: 4px 0;
        font-family: 'Courier New', monospace;
        color: #b39ddb;
        font-size: 13px;
    }
    .stat-card {
        background-color: #111827;
        border: 1px solid #1e3a5f;
        border-radius: 10px;
        padding: 14px;
        text-align: center;
        font-family: 'Courier New', monospace;
    }
    .footer {
        background-color: #0d1224;
        border-top: 1px solid #1e2d4a;
        padding: 16px;
        text-align: center;
        font-family: 'Courier New', monospace;
        color: #4a5568;
        font-size: 12px;
        margin-top: 40px;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)


# ── SESSION STATE ─────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = {k: [] for k in
        ["time","altitude","velocity","fuel","engine_temp","vibration"]}

if "detector" not in st.session_state:
    st.session_state.detector = RocketAnomalyDetector()
    st.session_state.detector.train()

if "mission_time"    not in st.session_state: st.session_state.mission_time    = 0
if "launch_started"  not in st.session_state: st.session_state.launch_started  = False
if "countdown"       not in st.session_state: st.session_state.countdown       = 10
if "phase"           not in st.session_state: st.session_state.phase           = "PRE-LAUNCH"
if "ai_results"      not in st.session_state: st.session_state.ai_results      = []
if "launch_time"     not in st.session_state: st.session_state.launch_time     = None
if "max_altitude"    not in st.session_state: st.session_state.max_altitude    = 0
if "max_velocity"    not in st.session_state: st.session_state.max_velocity    = 0
if "total_anomalies" not in st.session_state: st.session_state.total_anomalies = 0


# ── SIMULATION ────────────────────────────────────────────────────────────────
def simulate_telemetry(t):
    if t < 60:
        altitude = 0.5 * 9.8 * t**2 + np.random.uniform(-50, 50)
    else:
        altitude = 0.5 * 9.8 * 60**2 + (t - 60) * 800 + np.random.uniform(-80, 80)
    altitude = max(0, altitude)

    if t < 60:
        velocity = 9.8 * t + np.random.uniform(-5, 5)
    else:
        velocity = 9.8 * 60 + (t - 60) * 12 + np.random.uniform(-10, 10)
    velocity = max(0, velocity)

    fuel        = max(0, 100 - (t * 0.6) + np.random.uniform(-0.3, 0.3))
    engine_temp = min(3800, 800 + t * 35 + np.random.uniform(-30, 30))

    if t < 30:   vibration = 0.8 + np.random.uniform(0, 0.6)
    elif t < 60: vibration = 0.5 + np.random.uniform(0, 0.3)
    else:        vibration = 0.3 + np.random.uniform(0, 0.15)

    return {
        "altitude":    round(altitude, 1),
        "velocity":    round(velocity, 1),
        "fuel":        round(fuel, 1),
        "engine_temp": round(engine_temp, 0),
        "vibration":   round(vibration, 3),
    }


def get_mission_phase(t, fuel, velocity):
    if t == 0:            return "PRE-LAUNCH"
    elif t < 10:          return "IGNITION 🔥"
    elif t < 60:          return "MAX-Q ⚠️"
    elif fuel < 15:       return "FUEL CRITICAL 🚨"
    elif velocity > 7000: return "ORBIT ACHIEVED 🏆"
    else:                 return "ASCENT 🚀"


# ── CHART BUILDERS ────────────────────────────────────────────────────────────
def make_gauge(title, value, max_val, unit, color):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=value,
        title={"text": title, "font": {"color": "#4fc3f7", "size": 13}},
        number={"suffix": unit, "font": {"color": "#e0e6f0", "size": 16}},
        gauge={
            "axis":        {"range": [0, max_val], "tickcolor": "#4fc3f7"},
            "bar":         {"color": color},
            "bgcolor":     "#111827",
            "bordercolor": "#1e3a5f",
            "steps": [
                {"range": [0,            max_val*0.6],  "color": "#0d1224"},
                {"range": [max_val*0.6,  max_val*0.85], "color": "#1a2a1a"},
                {"range": [max_val*0.85, max_val],       "color": "#2a1a1a"},
            ],
            "threshold": {
                "line": {"color": "#ff4444", "width": 3},
                "thickness": 0.8, "value": max_val * 0.85
            }
        }
    ))
    fig.update_layout(paper_bgcolor="#0a0e1a", font_color="#e0e6f0",
                      height=210, margin=dict(l=10,r=10,t=40,b=10))
    return fig


def make_line_chart(x, y, label, color, y_title):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=y, mode="lines",
        line=dict(color=color, width=2),
        fill="tozeroy",
        fillcolor=f"rgba{tuple(list(bytes.fromhex(color.lstrip('#')))+[26])}",
        name=label
    ))
    fig.update_layout(
        paper_bgcolor="#0a0e1a", plot_bgcolor="#0d1224", font_color="#e0e6f0",
        xaxis=dict(title="Time (s)", gridcolor="#1e2d4a", color="#4fc3f7"),
        yaxis=dict(title=y_title,   gridcolor="#1e2d4a", color="#4fc3f7"),
        height=220, margin=dict(l=10,r=10,t=20,b=40), showlegend=False
    )
    return fig


def make_ai_chart(scores):
    colors = ["#ff4444" if s>60 else "#ff9800" if s>30 else "#00e676" for s in scores]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(range(len(scores))), y=scores,
        mode="lines+markers",
        line=dict(color="#7c4dff", width=2),
        marker=dict(color=colors, size=5),
        fill="tozeroy", fillcolor="rgba(124,77,255,0.1)",
        name="Anomaly Score"
    ))
    fig.add_hline(y=60, line_dash="dash", line_color="#ff4444",
                  annotation_text="CRITICAL", annotation_font_color="#ff4444")
    fig.add_hline(y=30, line_dash="dash", line_color="#ff9800",
                  annotation_text="WARNING",  annotation_font_color="#ff9800")
    fig.update_layout(
        paper_bgcolor="#0a0e1a", plot_bgcolor="#0d1224", font_color="#e0e6f0",
        xaxis=dict(title="Time (s)", gridcolor="#1e2d4a", color="#7c4dff"),
        yaxis=dict(title="Anomaly Score (0-100)", gridcolor="#1e2d4a",
                   color="#7c4dff", range=[0,105]),
        height=250, margin=dict(l=10,r=10,t=20,b=40), showlegend=False
    )
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# ── SIDEBAR ───────────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## ⚙️ MISSION CONFIG")
    st.divider()
    mission_name = st.text_input("Mission Name", value="ARTEMIS-7")
    launch_site  = st.selectbox("Launch Site",  ["Cape Canaveral","Vandenberg","Boca Chica"])
    rocket_type  = st.selectbox("Rocket Type",  ["Falcon 9","Starship","Artemis SLS","New Glenn"])

    st.divider()
    st.markdown("## 🚀 LAUNCH CONTROL")

    if not st.session_state.launch_started:
        if st.button("▶ INITIATE LAUNCH SEQUENCE", type="primary", use_container_width=True):
            st.session_state.launch_started  = True
            st.session_state.countdown       = 10
            st.session_state.mission_time    = 0
            st.session_state.ai_results      = []
            st.session_state.launch_time     = datetime.now()
            st.session_state.max_altitude    = 0
            st.session_state.max_velocity    = 0
            st.session_state.total_anomalies = 0
            st.session_state.history         = {k: [] for k in
                ["time","altitude","velocity","fuel","engine_temp","vibration"]}
            st.session_state.detector.reset()
    else:
        if st.button("⏹ ABORT MISSION", type="secondary", use_container_width=True):
            st.session_state.launch_started = False
            st.session_state.countdown      = 10
            st.session_state.mission_time   = 0
            st.session_state.phase          = "PRE-LAUNCH"

    st.divider()
    st.markdown("## 🤖 AI ENGINE")
    st.success("Model: Isolation Forest ✓")
    st.info("Status: Pre-trained & Armed")

    st.divider()
    st.markdown("## 📡 SIGNAL")
    if st.session_state.launch_started:
        st.success("● TELEMETRY LIVE")
        elapsed = (datetime.now() - st.session_state.launch_time).seconds \
                  if st.session_state.launch_time else 0
        st.info(f"MET: T+{st.session_state.mission_time}s")
        st.info(f"Wall time: {elapsed}s")
    else:
        st.warning("○ STANDBY")

    st.divider()
    st.markdown("## 💾 EXPORT DATA")
    anomaly_df = st.session_state.detector.get_anomaly_log()
    if not anomaly_df.empty:
        csv = anomaly_df.to_csv(index=False)
        st.download_button(
            label="⬇ Download Anomaly Report CSV",
            data=csv,
            file_name=f"{mission_name}_telemetry_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True
        )
        st.caption(f"{len(anomaly_df)} anomaly events logged")
    else:
        st.caption("No anomalies logged yet.")

    st.divider()
    st.caption("🚀 Mission Control v3.0")
    st.caption("AI-Powered Telemetry System")
    st.caption("Python · Streamlit · scikit-learn")


# ══════════════════════════════════════════════════════════════════════════════
# ── HEADER ────────────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
header_col1, header_col2 = st.columns([3, 1])

with header_col1:
    st.markdown(f"# 🚀 MISSION CONTROL — {mission_name}")
    st.markdown(
        f"**VEHICLE:** `{rocket_type}` &nbsp;|&nbsp; "
        f"**SITE:** `{launch_site}` &nbsp;|&nbsp; "
        f"**RANGE:** `SAFE` &nbsp;|&nbsp; "
        f"**MET:** `T+{st.session_state.mission_time}s`"
    )

with header_col2:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    st.markdown(f"""
    <div style="text-align:right; font-family:Courier New;
                color:#4fc3f7; font-size:13px; padding-top:10px;">
        🕐 {now}<br>
        <span style="color:#aab4c8;">UTC · MISSION CLOCK</span>
    </div>
    """, unsafe_allow_html=True)

st.divider()

# ── MISSION STATS BAR ─────────────────────────────────────────────────────────
s1, s2, s3, s4, s5 = st.columns(5)
s1.markdown(f"""<div class="stat-card">
    <div style="color:#4a5568; font-size:11px;">MISSION TIME</div>
    <div style="color:#4fc3f7; font-size:20px; font-weight:bold;">
        T+{st.session_state.mission_time}s
    </div></div>""", unsafe_allow_html=True)

s2.markdown(f"""<div class="stat-card">
    <div style="color:#4a5568; font-size:11px;">MAX ALTITUDE</div>
    <div style="color:#00e676; font-size:20px; font-weight:bold;">
        {st.session_state.max_altitude:,.0f}m
    </div></div>""", unsafe_allow_html=True)

s3.markdown(f"""<div class="stat-card">
    <div style="color:#4a5568; font-size:11px;">MAX VELOCITY</div>
    <div style="color:#00e676; font-size:20px; font-weight:bold;">
        {st.session_state.max_velocity:,.0f} m/s
    </div></div>""", unsafe_allow_html=True)

s4.markdown(f"""<div class="stat-card">
    <div style="color:#4a5568; font-size:11px;">AI ANOMALIES</div>
    <div style="color:{"#ff4444" if st.session_state.total_anomalies > 5 else "#ffb300"}; 
         font-size:20px; font-weight:bold;">
        {st.session_state.total_anomalies}
    </div></div>""", unsafe_allow_html=True)

s5.markdown(f"""<div class="stat-card">
    <div style="color:#4a5568; font-size:11px;">PHASE</div>
    <div style="color:#4fc3f7; font-size:16px; font-weight:bold;">
        {st.session_state.phase}
    </div></div>""", unsafe_allow_html=True)

st.divider()

# ── PLACEHOLDERS ──────────────────────────────────────────────────────────────
countdown_ph = st.empty()
metrics_ph   = st.empty()
gauges_ph    = st.empty()
charts_ph    = st.empty()
ai_ph        = st.empty()
status_ph    = st.empty()
log_ph       = st.empty()
footer_ph    = st.empty()


# ══════════════════════════════════════════════════════════════════════════════
# ── LIVE LOOP ─────────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state.launch_started:

    # COUNTDOWN
    if st.session_state.countdown > 0:
        for i in range(st.session_state.countdown, 0, -1):
            countdown_ph.markdown(f"""
            <div style="text-align:center; padding:40px; background:#0d1224;
                        border:2px solid #ff4444; border-radius:16px;">
                <div style="color:#4a5568; font-family:Courier New;
                            letter-spacing:4px; font-size:14px;">
                    LAUNCH SEQUENCE INITIATED — AI ENGINE ARMED
                </div>
                <h1 style="color:#ff4444; font-family:Courier New;
                           font-size:100px; letter-spacing:10px; margin:10px 0;">
                    T-{i:02d}
                </h1>
                <div style="color:#aab4c8; font-size:16px; letter-spacing:2px;">
                    {rocket_type} · {launch_site} · {mission_name}
                </div>
            </div>
            """, unsafe_allow_html=True)
            time.sleep(1)
        st.session_state.countdown = 0
        countdown_ph.empty()

    # MAIN LOOP
    while st.session_state.launch_started:
        t    = st.session_state.mission_time
        data = simulate_telemetry(t)
        h    = st.session_state.history

        # Update history
        h["time"].append(t)
        h["altitude"].append(data["altitude"])
        h["velocity"].append(data["velocity"])
        h["fuel"].append(data["fuel"])
        h["engine_temp"].append(data["engine_temp"])
        h["vibration"].append(data["vibration"])
        for key in h:
            if len(h[key]) > 120: h[key] = h[key][-120:]

        # Update session records
        if data["altitude"] > st.session_state.max_altitude:
            st.session_state.max_altitude = data["altitude"]
        if data["velocity"] > st.session_state.max_velocity:
            st.session_state.max_velocity = data["velocity"]

        # Run AI
        ai = st.session_state.detector.predict(
            altitude=data["altitude"], velocity=data["velocity"],
            fuel=data["fuel"],        engine_temp=data["engine_temp"],
            vibration=data["vibration"], mission_time=t
        )
        st.session_state.ai_results.append(ai["confidence"])
        if len(st.session_state.ai_results) > 120:
            st.session_state.ai_results = st.session_state.ai_results[-120:]

        if ai["is_anomaly"]:
            st.session_state.total_anomalies += 1

        phase = get_mission_phase(t, data["fuel"], data["velocity"])
        st.session_state.phase = phase

        # METRICS
        with metrics_ph.container():
            st.markdown('<div class="section-header">📊 &nbsp; LIVE TELEMETRY FEED</div>',
                        unsafe_allow_html=True)
            c1,c2,c3,c4,c5 = st.columns(5)
            prev = lambda k: h[k][-2] if len(h[k])>=2 else h[k][-1]
            c1.metric("🏔️ ALTITUDE",    f"{data['altitude']:,.0f} m",
                      f"{data['altitude']-prev('altitude'):+.1f} m")
            c2.metric("💨 VELOCITY",    f"{data['velocity']:,.1f} m/s",
                      f"{data['velocity']-prev('velocity'):+.1f} m/s")
            c3.metric("⛽ FUEL",        f"{data['fuel']:.1f}%",
                      f"{data['fuel']-prev('fuel'):+.1f}%")
            c4.metric("🌡️ ENGINE TEMP", f"{data['engine_temp']:,.0f} K",
                      f"{data['engine_temp']-prev('engine_temp'):+.0f} K")
            c5.metric("📳 VIBRATION",   f"{data['vibration']:.3f} g",
                      f"{data['vibration']-prev('vibration'):+.3f} g")

        # GAUGES
        with gauges_ph.container():
            st.markdown('<div class="section-header">🎯 &nbsp; SYSTEM GAUGES</div>',
                        unsafe_allow_html=True)
            g1,g2,g3,g4 = st.columns(4)
            g1.plotly_chart(make_gauge("ALTITUDE",    data["altitude"],    30000,"m",   "#4fc3f7"), use_container_width=True)
            g2.plotly_chart(make_gauge("VELOCITY",    data["velocity"],    8000, "m/s", "#00e676"), use_container_width=True)
            g3.plotly_chart(make_gauge("FUEL",        data["fuel"],        100,  "%",   "#ffb300"), use_container_width=True)
            g4.plotly_chart(make_gauge("ENGINE TEMP", data["engine_temp"], 4000, "K",   "#ff7043"), use_container_width=True)

        # CHARTS
        with charts_ph.container():
            st.markdown('<div class="section-header">📈 &nbsp; TELEMETRY HISTORY — ROLLING 120s</div>',
                        unsafe_allow_html=True)
            ch1,ch2 = st.columns(2)
            ch1.plotly_chart(make_line_chart(h["time"],h["altitude"],    "Altitude",   "#4fc3f7","Altitude (m)"),   use_container_width=True)
            ch2.plotly_chart(make_line_chart(h["time"],h["velocity"],    "Velocity",   "#00e676","Velocity (m/s)"), use_container_width=True)
            ch3,ch4 = st.columns(2)
            ch3.plotly_chart(make_line_chart(h["time"],h["fuel"],        "Fuel",       "#ffb300","Fuel (%)"),       use_container_width=True)
            ch4.plotly_chart(make_line_chart(h["time"],h["engine_temp"], "Eng Temp",   "#ff7043","Temp (K)"),       use_container_width=True)

        # AI PANEL
        with ai_ph.container():
            st.markdown('<div class="section-header">🤖 &nbsp; AI ANOMALY DETECTION — ISOLATION FOREST MODEL</div>',
                        unsafe_allow_html=True)
            ai_left, ai_right = st.columns([2,1])

            with ai_left:
                if len(st.session_state.ai_results) > 1:
                    st.plotly_chart(make_ai_chart(st.session_state.ai_results),
                                    use_container_width=True)

            with ai_right:
                score     = ai["confidence"]
                box_class = ("critical-box" if ai["severity"]=="CRITICAL"
                             else "warning-box" if ai["severity"]=="WARNING"
                             else "ok-box")
                icon      = ("🚨" if ai["severity"]=="CRITICAL"
                             else "⚠️" if ai["severity"]=="WARNING" else "✅")

                st.markdown(f"""
                <div class="{box_class}">
                    <strong>{icon} {ai['severity']}</strong><br>
                    Anomaly Score: <strong>{score:.1f} / 100</strong><br>
                    Algorithm: Isolation Forest<br>
                    Raw Score: {ai['raw_score']}
                </div>
                """, unsafe_allow_html=True)

                st.markdown("**AI Findings:**")
                for reason in ai["reasons"]:
                    rc = ("critical-box" if "CRITICAL" in reason
                          else "warning-box" if "WARNING" in reason
                          else "ai-box")
                    st.markdown(f'<div class="{rc}">{reason}</div>',
                                unsafe_allow_html=True)

        # STATUS BANNER
        phase_colors = {
            "PRE-LAUNCH":        "#aab4c8",
            "IGNITION 🔥":       "#ff4444",
            "MAX-Q ⚠️":          "#ff9800",
            "ASCENT 🚀":         "#4fc3f7",
            "FUEL CRITICAL 🚨":  "#ff4444",
            "ORBIT ACHIEVED 🏆": "#00e676",
        }
        pcolor = phase_colors.get(phase, "#4fc3f7")

        with status_ph.container():
            st.markdown('<div class="section-header">🚦 &nbsp; MISSION PHASE STATUS</div>',
                        unsafe_allow_html=True)
            st.markdown(f"""
            <div style="background:#111827; border:2px solid {pcolor};
                        border-radius:12px; padding:16px; text-align:center;">
                <h2 style="color:{pcolor}; font-family:Courier New;
                           letter-spacing:4px; margin:0;">{phase}</h2>
                <p style="color:#aab4c8; margin:6px 0 0 0; font-family:Courier New; font-size:13px;">
                    MET: T+{t}s &nbsp;·&nbsp;
                    MAX ALT: {st.session_state.max_altitude:,.0f}m &nbsp;·&nbsp;
                    MAX VEL: {st.session_state.max_velocity:,.0f} m/s &nbsp;·&nbsp;
                    ANOMALIES: {st.session_state.total_anomalies} &nbsp;·&nbsp;
                    AI: {ai['severity']}
                </p>
            </div>
            """, unsafe_allow_html=True)

        # ANOMALY LOG
        anomaly_df = st.session_state.detector.get_anomaly_log()
        with log_ph.container():
            if not anomaly_df.empty:
                st.markdown('<div class="section-header">📋 &nbsp; ANOMALY EVENT LOG</div>',
                            unsafe_allow_html=True)
                st.dataframe(
                    anomaly_df[["time","severity","reason","confidence"]].tail(8),
                    use_container_width=True,
                    hide_index=True
                )

        # FOOTER
        with footer_ph.container():
            st.markdown(f"""
            <div class="footer">
                🚀 AI ROCKET TELEMETRY MISSION CONTROL &nbsp;·&nbsp;
                Python 3.12 · Streamlit · Plotly · scikit-learn Isolation Forest &nbsp;·&nbsp;
                Built for Aerospace Portfolio &nbsp;·&nbsp;
                {datetime.now().strftime("%Y-%m-%d")}
            </div>
            """, unsafe_allow_html=True)

        st.session_state.mission_time += 1
        time.sleep(1)

# PRE-LAUNCH SCREEN
else:
    countdown_ph.markdown(f"""
    <div style="text-align:center; padding:60px 40px; background:#0d1224;
                border:2px solid #1e3a5f; border-radius:16px;">
        <div style="color:#4a5568; font-family:Courier New;
                    letter-spacing:6px; font-size:13px; margin-bottom:16px;">
            AI-POWERED AEROSPACE TELEMETRY SYSTEM
        </div>
        <h1 style="color:#4fc3f7; font-family:Courier New;
                   font-size:52px; letter-spacing:8px; margin:0;">
            🚀 MISSION CONTROL
        </h1>
        <h2 style="color:#e0e6f0; font-family:Courier New;
                   font-size:28px; letter-spacing:4px; margin:10px 0;">
            {mission_name}
        </h2>
        <div style="color:#aab4c8; font-size:16px; margin:20px 0; line-height:2;">
            VEHICLE: {rocket_type} &nbsp;·&nbsp; SITE: {launch_site}<br>
            AI ENGINE: <span style="color:#00e676;">ARMED</span> &nbsp;·&nbsp;
            MODEL: <span style="color:#7c4dff;">ISOLATION FOREST</span> &nbsp;·&nbsp;
            STATUS: <span style="color:#00e676;">ALL SYSTEMS GO</span>
        </div>
        <div style="color:#4a5568; font-family:Courier New;
                    font-size:13px; margin-top:24px; letter-spacing:2px;">
            ← Configure mission parameters in sidebar &nbsp;·&nbsp;
            Press ▶ INITIATE LAUNCH SEQUENCE to begin
        </div>
    </div>
    """, unsafe_allow_html=True)

    footer_ph.markdown(f"""
    <div class="footer">
        🚀 AI ROCKET TELEMETRY MISSION CONTROL &nbsp;·&nbsp;
        Python · Streamlit · Plotly · scikit-learn &nbsp;·&nbsp;
        {datetime.now().strftime("%Y-%m-%d")}
    </div>
    """, unsafe_allow_html=True)