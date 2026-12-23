from html import escape
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from assistant import render_assistant
from journal import render_journal
from prediction import render_prediction, render_demo_metrics

OUT = Path(__file__).resolve().parent.parent / "outputs"
ACTS = ["Walking", "Sitting", "Standing", "Lying"]
COLORS = ["#55c2b5", "#789ac0", "#a99acb", "#839fae"]
NAMES = {"WALKING": "Walking", "WALKING_UPSTAIRS": "Walking", "WALKING_DOWNSTAIRS": "Walking",
         "SITTING": "Sitting", "STANDING": "Standing", "LAYING": "Lying", "LYING": "Lying"}
st.set_page_config(page_title="SeniorCare | Movement intelligence", page_icon="✳", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
.stApp {background:#111b20;color:#e5f1f0;font-family:Inter,Arial,sans-serif}
[data-testid="stHeader"] {background:rgba(17,27,32,.94)}
[data-testid="stSidebar"] {background:#162329;border-right:1px solid #30444b}
[data-testid="stSidebar"] .block-container {padding-top:2.8rem}
.block-container {max-width:1280px;padding-top:3.8rem;padding-bottom:3rem}
h1,h2,h3 {color:#e5f1f0!important;letter-spacing:-.035em;font-family:Georgia,'Times New Roman',serif!important;font-weight:500!important}
.masthead {display:flex;align-items:center;gap:16px;padding:3px 0 18px;border-bottom:1px solid #30444b;margin-bottom:14px}
.masthead .mark {width:48px;height:48px;border-radius:15px;font-size:32px;flex-shrink:0}
.masthead-title {font:700 clamp(42px,6vw,76px)/1 Georgia,'Times New Roman',serif;letter-spacing:-.065em;color:#e5f1f0}
.masthead-caption {color:#83d6ca;font-size:11px;font-weight:700;letter-spacing:1.8px;text-transform:uppercase;margin-top:5px}
.brand {display:flex;align-items:center;gap:11px;font:700 24px Georgia,serif;letter-spacing:-1px;color:#e5f1f0}
.mark {display:grid;place-items:center;width:37px;height:37px;border-radius:12px;background:#55c2b5;color:#102722;font:25px Arial,sans-serif}
.kicker,.section {font-size:10px;font-weight:700;letter-spacing:1.6px;text-transform:uppercase;color:#83d6ca}
.section {margin:15px 0 2px}
.hero {position:relative;overflow:hidden;background:#1c2b32;border:1px solid #30444b;border-radius:22px;padding:25px 28px;margin:4px 0 12px;min-height:145px}
.hero:after {content:"✳";position:absolute;right:30px;top:4px;font:120px Georgia,serif;color:#356158;opacity:.65;line-height:1.2}
.hero-copy {position:relative;z-index:1;max-width:80%}
.hero h1 {font:500 clamp(34px,4vw,50px) Georgia,serif!important;line-height:1.12;margin:8px 0}
.muted {font-size:15px;color:#adc1c3;line-height:1.5}
.notice {display:flex;align-items:center;gap:13px;background:#253128;border:1px solid #394d3c;border-radius:15px;padding:13px 17px;margin:4px 0 14px}
.notice-icon {display:grid;place-items:center;flex-shrink:0;width:35px;height:35px;border-radius:11px;background:#354638;color:#b6d0b6;font-size:20px}
.notice strong {font-size:16px;color:#d1e2ce}
.notice p {margin:2px 0 0;color:#afc4ad;font-size:14px}
.notice.warn {background:#352a1d;border-color:#624c30}
.warn .notice-icon {background:#594025;color:#f2cb90}
.warn strong,.warn p {color:#ebc995}
.kpi,.evidence-strip {background:#1c2b32;border:1px solid #30444b;border-radius:16px;padding:16px 18px;transition:transform .18s ease,box-shadow .18s ease}
.kpi {min-height:110px;position:relative;overflow:hidden}
.kpi:before {content:"";position:absolute;top:0;left:18px;width:28px;height:2px;background:#55c2b5}
.kpi .label,.strip-title {font-size:11px;color:#adc1c3;font-weight:700;letter-spacing:.5px}
.kpi .value,.strip-value {font:600 clamp(22px,2.5vw,32px) Georgia,serif;color:#e5f1f0;margin:6px 0}
.kpi .sub,.strip-sub {font-size:12px;color:#a4b9bc}
.strip-title {color:#83d6ca;letter-spacing:1px}
[data-testid="stVerticalBlockBorderWrapper"] {background:#1c2b32;border-color:#30444b!important;border-radius:18px!important}
[data-testid="stMetricValue"] {color:#83d6ca;letter-spacing:-1px}
[data-testid="stButton"] button,[data-testid="stDownloadButton"] button,[data-testid="stPopover"] button {border-radius:12px;border-color:#385059;transition:transform .18s ease,background .18s ease}
[data-testid="stButton"] button:hover,[data-testid="stPopover"] button:hover {border-color:#55c2b5;transform:translateY(-1px)}
[data-testid="stBaseButton-primary"] {background:#55c2b5;color:#102722;border-color:#55c2b5}
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] {gap:4px}
[data-testid="stSidebar"] [data-testid="stRadio"] label {border-radius:10px;padding:9px 11px;min-height:37px;transition:background .15s ease}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {background:#28473f;color:#b8eee3;font-weight:700}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {background:#24363d}
[data-testid="stSidebar"] [data-testid="stRadio"] label > div:first-child {display:none}
@keyframes wordIn {from {opacity:.25;transform:translateY(8px)} to {opacity:1;transform:translateY(0)}}
.hero .word {display:inline-block;animation:wordIn .4s ease-out both}
.hero .word:nth-child(2) {animation-delay:.08s}
.hero .word:nth-child(3) {animation-delay:.16s}
.kpi:hover,.evidence-strip:hover {transform:translateY(-2px);box-shadow:0 5px 18px #0005}
@media (prefers-reduced-motion:reduce) {
 .hero .word {animation:none}
 .kpi,.evidence-strip,[data-testid="stButton"] button,[data-testid="stPopover"] button {transition:none}
 .kpi:hover,.evidence-strip:hover,[data-testid="stButton"] button:hover {transform:none}
}
@media(max-width:700px) {.hero {padding:18px}.hero:after {font-size:70px;right:12px}.hero-copy {max-width:85%}}

.hero {background:transparent;border:0;border-radius:0;padding:7px 0 9px;min-height:0;margin:3px 0 8px}
.hero:after {font-size:45px;right:8px;top:4px;opacity:.8}
.hero h1 {font-size:clamp(37px,4.2vw,58px);margin:7px 0}
[data-testid="stSidebar"] [data-testid="stButton"] button {justify-content:flex-start;border-radius:10px;min-height:38px}
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {background:#234039;border-color:#36594f;color:#a4e5d8}
[data-testid="stSidebar"] [data-testid="stBaseButton-tertiary"] {border-color:transparent;background:transparent}
[data-testid="stForm"] {background:#1c2b32;border:1px solid #30444b;border-radius:19px;padding:12px 15px}
[data-testid="stForm"] [data-baseweb="input"] {background:#1c2b32;border:0}

[data-testid="stSidebar"] [data-testid="stButton"] button > div {justify-content:flex-start;text-align:left}
[data-testid="stSidebar"] [data-testid="stButton"] button {padding-left:12px}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="masthead"><span class="mark" aria-hidden="true">✳</span>'
    '<div><div class="masthead-title" role="heading" aria-level="1">SeniorCare</div>'
    '<div class="masthead-caption">Caregiver movement workspace</div></div></div>',
    unsafe_allow_html=True,
)


def section(label):
    st.markdown(f'<div class="section">{escape(label)}</div>', unsafe_allow_html=True)


def card(column, label, value, subtitle):
    column.markdown(f'<div class="kpi"><div class="label">{escape(label)}</div>'
                    f'<div class="value">{escape(str(value))}</div>'
                    f'<div class="sub">{escape(subtitle)}</div></div>', unsafe_allow_html=True)


def load(name):
    return pd.read_csv(OUT / name)


def navigate(view):
    st.session_state.active_view = view


def select_person(person_id):
    st.session_state.selected_person = person_id
    st.session_state.pop("quick_answer", None)


with st.sidebar:
    st.markdown('<div class="brand"><span class="mark">✳</span> SeniorCare</div>', unsafe_allow_html=True)
    st.caption("Synthetic demonstration workspace")
    st.divider()
    st.caption("WORKSPACE")
    view = st.session_state.get("active_view", "Care overview")
    for label, icon in [
        ("Care overview", ":material/dashboard:"),
        ("Prediction lab", ":material/science:"),
        ("Model studio", ":material/analytics:"),
        ("Scenario lab", ":material/tune:"),
        ("Daily journal", ":material/edit_note:"),
        ("Care assistant", ":material/chat:"),
    ]:
        st.button(label, key=f"nav_{label}", icon=icon, width="stretch",
                  type="secondary" if view == label else "tertiary",
                  on_click=navigate, args=(label,))
    st.divider()
    real_path = OUT / "member2" / "activity.csv"
    sources = ["Synthetic demo"]
    source = st.selectbox("Data source", sources, on_change=lambda: st.session_state.pop("quick_answer", None))
    real_mode = source == "UCI HAR test predictions"
    if real_mode:
        activity = pd.read_csv(real_path)
    else:
        activity = load("activity.csv")
        activity["activity"] = activity.activity.astype(str).str.upper().map(NAMES)
        energy, clusters = load("energy.csv"), load("clusters.csv")
    people = sorted(activity.subject_id.unique().tolist())
    if not people:
        st.info("No activity recordings available.")
        st.stop()
    person_names = {pid: f"Person {i}" for i, pid in enumerate(people, start=1)}
    person = st.selectbox("Select person", people, format_func=lambda p: person_names[p], key="selected_person",
                          on_change=lambda: st.session_state.pop("quick_answer", None))
    person_name = person_names[person]
    st.caption(f"{len(people)} synthetic profiles · Human review required")

top_a, top_b = st.columns([5, 1], vertical_alignment="center")
top_a.caption("SeniorCare / " + view)
with top_b.popover("About"):
    st.write("SeniorCare helps caregivers review movement patterns. This research prototype does not "
             "diagnose illness or provide emergency monitoring.")

rows = activity[activity.subject_id == person]
confidence = pd.to_numeric(rows.confidence, errors="coerce").fillna(0).clip(0, 1)
intensity = None
if real_mode:
    totals = rows.groupby("activity").size().reindex(ACTS, fill_value=0).to_frame("windows")
    totals["duration_min"] = totals.windows * 1.28 / 60
    profile = "Unavailable"
    cluster_rows = pd.DataFrame()
    cluster_summary = pd.DataFrame()
    if (OUT / "member3" / "window_clusters.csv").exists():
        assignments = load("member3/window_clusters.csv")
        cluster_rows = rows[["window_id", "subject_id"]].merge(
            assignments, left_on=["window_id", "subject_id"], right_on=["window_id", "subject"],
            how="inner", validate="one_to_one")
        if len(cluster_rows):
            profile = f"Cluster {int(cluster_rows.cluster_id.mode().iloc[0])}"
        cluster_summary = load("member3/cluster_summary.csv")
    if (OUT / "member1" / "predictions.csv").exists():
        p = load("member1/predictions.csv")
        match = rows[["window_id", "subject_id"]].merge(
            p[["window_id", "subject", "predicted"]], left_on=["window_id", "subject_id"],
            right_on=["window_id", "subject"], how="inner", validate="one_to_one")
        if len(match):
            intensity = float(match.predicted.mean())
    measurement = f"{intensity:.3f} g" if intensity is not None else "Unavailable"
    measure_label = "Movement intensity"
else:
    totals = (energy[energy.subject_id == person].groupby("activity")[["duration_min", "energy_kcal"]]
              .sum().reindex(ACTS, fill_value=0))
    group = clusters.loc[clusters.subject_id == person, "cluster_name"]
    profile = str(group.iloc[0]) if len(group) else "Unavailable"
    measurement = f"{totals.energy_kcal.sum():.0f} kcal"
    measure_label = "Estimated energy"
    cluster_rows = pd.DataFrame()
    cluster_summary = pd.DataFrame()

rng = np.random.default_rng(int(person))
past = totals.loc["Walking", "duration_min"] * rng.uniform(.85, 1.15, 7)
usual = float(past.mean())
if "demo_drop" not in st.session_state:
    st.session_state.demo_drop = 0
drop = st.session_state.demo_drop
today = usual * (1 - drop / 100)
flag = usual > 0 and drop >= 40


def set_scenario(value):
    st.session_state.demo_drop = value
    st.session_state.custom_drop = value




def hero(title, subtitle, tag):
    words = " ".join(f'<span class="word">{escape(word)}</span>' for word in title.split())
    st.markdown(f'<div class="hero"><div class="hero-copy"><div class="kicker">{escape(tag)}</div>'
                f'<h1>{words}</h1><div class="muted">{escape(subtitle)}</div></div></div>',
                unsafe_allow_html=True)


def trend_chart():
    trend = pd.DataFrame({"Day": [f"Day {i}" for i in range(1, 8)] + ["Today"],
                          "Minutes": [*past, today], "Period": ["History"] * 7 + ["Scenario"]})
    pick = alt.selection_point(name="day", fields=["Day"], on="click", clear="dblclick")
    chart = alt.Chart(trend).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
        x=alt.X("Day:N", sort=list(trend.Day), title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Minutes:Q", title="Walking minutes"),
        color=alt.Color("Period:N", scale=alt.Scale(domain=["History", "Scenario"], range=["#527b80", "#55c2b5"]), legend=None),
        opacity=alt.condition(pick, alt.value(1), alt.value(.75)),
        tooltip=["Day:N", alt.Tooltip("Minutes:Q", format=".2f")]).add_params(pick).properties(height=245)
    selection = st.altair_chart(chart, width="stretch", on_select="rerun", key="walking_trend")
    chosen = selection.selection.get("day", [])
    if chosen:
        selected = trend[trend.Day == chosen[0].get("Day")]
        if len(selected):
            st.caption(f"{selected.iloc[0]['Day']} · {selected.iloc[0]['Minutes']:.2f} min · simulated")
    else:
        st.caption("Select a bar to inspect a simulated day.")


def notice():
    title = "No walking baseline" if usual == 0 else "A check-in may help" if flag else "Walking looks consistent"
    detail = ("No recorded walking is available for the scenario." if usual == 0 else
              f"Simulated walking is {drop}% below the baseline. Consider checking in." if flag else
              f"Simulated change is {drop}%, below the 40% check-in threshold.")
    st.markdown(f'<div class="notice {"warn" if flag else ""}"><div class="notice-icon">{"!" if flag else "✓"}</div>'
                f'<div><strong>{title}</strong><p>{detail}</p></div></div>', unsafe_allow_html=True)


def run_quick_navigator():
    query = st.session_state.get("quick_query", "").strip().lower()
    routes = [
        (("predict", "upload", "run model"), "Prediction lab"),
        (("journal", "daily log", "history entry"), "Daily journal"),
        (("scenario", "simulate", "alert demo"), "Scenario lab"),
        (("model", "accuracy", "f1", "regression", "cluster"), "Model studio"),
    ]
    for terms, destination in routes:
        if any(term in query for term in terms):
            st.session_state.active_view = destination
            st.session_state.pop("quick_answer", None)
            return
    if "walk" in query:
        answer = f"{person_name} has approximately {totals.loc['Walking', 'duration_min']:.1f} minutes of walking in this recording."
    elif "intensity" in query:
        answer = f"{person_name} · {measure_label}: {measurement}."
    elif "profile" in query:
        answer = f"{person_name} · Activity profile: {profile}."
    else:
        answer = "Try walking, intensity, profile, prediction, models, scenario, or journal."
    st.session_state.quick_answer = answer


if view == "Care overview":
    hero("Activity overview", f"{person_name} · Movement patterns and caregiver review", "Caregiver workspace")
    with st.container(border=True):
        st.subheader("People directory")
        st.caption("Select any of the 12 synthetic profiles to explore their dashboard.")
        for start in range(0, len(people), 4):
            columns = st.columns(4)
            for column, pid in zip(columns, people[start:start + 4]):
                matches = clusters.loc[clusters.subject_id == pid, "cluster_name"]
                group_name = str(matches.iloc[0]) if len(matches) else "Mixed"
                column.button(f"{person_names[pid]} · {group_name}", key=f"directory_{pid}",
                              type="primary" if pid == person else "secondary", width="stretch",
                              on_click=select_person, args=(pid,))
    with st.form("quick_navigator", border=True):
        st.text_input("Quick navigator", placeholder="Ask about walking or open a workspace…",
                      key="quick_query", label_visibility="collapsed")
        st.form_submit_button("Explore", on_click=run_quick_navigator)
    if "quick_answer" in st.session_state:
        st.info(st.session_state.quick_answer)
    notice()
    a, b, c = st.columns(3)
    card(a, "Recorded movement", f"{totals.duration_min.sum():.1f} min",
         "Approximate window time" if real_mode else "Across all activities")
    card(b, measure_label, measurement, "Member 1 sensor proxy" if real_mode else "Recording estimate")
    card(c, "Leading window cluster" if real_mode else "Activity profile", profile,
         "Most frequent assigned cluster" if real_mode else "Sample grouping")
    section("Movement analytics")
    left, right = st.columns([1, 1.4], gap="large")
    with left.container(border=True):
        st.subheader("Activity mix")
        st.caption("Predicted activity · approximate window time" if real_mode else "Sample recording breakdown")
        with st.popover("How to read this chart"):
            st.write("The segments show how much recorded time falls into each activity. "
                     "Walking includes stairs. Research window time is approximate.")
        mix = totals.reset_index().rename(columns={"activity": "Activity", "duration_min": "Minutes"})
        donut = alt.Chart(mix).mark_arc(innerRadius=55, outerRadius=92, cornerRadius=4).encode(
            theta="Minutes:Q", color=alt.Color("Activity:N", scale=alt.Scale(domain=ACTS, range=COLORS), legend=None),
            tooltip=["Activity:N", alt.Tooltip("Minutes:Q", format=".1f")]).properties(height=205)
        st.altair_chart(donut, width="stretch")
        for name, color in zip(ACTS, COLORS):
            st.markdown(f'<div style="display:flex;align-items:center;gap:9px;margin:5px 0;font-size:14px">'
                        f'<span style="background:{color};width:10px;height:10px;border-radius:50%"></span>'
                        f'{name}<b style="margin-left:auto">{totals.loc[name, "duration_min"]:.1f} min</b></div>',
                        unsafe_allow_html=True)
    with right.container(border=True):
        st.subheader("Walking trend")
        st.caption("Simulated seven-day baseline and scenario")
        with st.popover("About this trend"):
            st.write("This chart uses generated daily history. Open Scenario lab to change the simulated "
                     "drop. A 40% drop triggers a demonstration check-in suggestion.")
        trend_chart()
        x, y = st.columns(2)
        x.metric("Usual · simulated", f"{usual:.2f} min")
        y.metric("Scenario · simulated", f"{today:.2f} min", delta=f"-{drop}%" if drop else "0%")
    if real_mode and len(cluster_rows):
        section("Profile composition")
        with st.container(border=True):
            st.subheader("Activity clusters")
            st.caption("Window assignments for this subject · clusters describe sensor patterns.")
            distribution = (cluster_rows.cluster_id.value_counts().sort_index()
                            .rename_axis("Cluster").reset_index(name="Windows"))
            distribution["Cluster"] = distribution.Cluster.map(lambda v: f"Cluster {int(v)}")
            profile_chart = alt.Chart(distribution).mark_bar(cornerRadiusEnd=6).encode(
                x=alt.X("Windows:Q", title="Sensor windows"),
                y=alt.Y("Cluster:N", sort="-x", title=None),
                color=alt.Color("Cluster:N", scale=alt.Scale(scheme="tealblues"), legend=None),
                tooltip=["Cluster:N", "Windows:Q"]).properties(height=170)
            st.altair_chart(profile_chart, width="stretch")
            st.caption("Cluster IDs are arbitrary and can contain multiple activities.")
    if real_mode:
        section("Research snapshot")
        evidence = st.columns([1, 1, 1])
        if (OUT / "member2" / "evaluation.csv").exists():
            ev = load("member2/evaluation.csv")
            accuracy = (ev.actual == ev.predicted).mean()
            evidence[0].markdown(f'<div class="evidence-strip"><div class="strip-title">CLASSIFIER</div>'
                                 f'<div class="strip-value">{accuracy:.1%}</div>'
                                 f'<div class="strip-sub">Held-out accuracy</div></div>', unsafe_allow_html=True)
        if (OUT / "member1" / "predictions.csv").exists():
            p = load("member1/predictions.csv")
            variance = ((p.actual - p.actual.mean()) ** 2).sum()
            r2 = 1 - ((p.predicted - p.actual) ** 2).sum() / variance if variance else float("nan")
            evidence[1].markdown(f'<div class="evidence-strip"><div class="strip-title">REGRESSOR</div>'
                                 f'<div class="strip-value">R² {r2:.3f}</div>'
                                 f'<div class="strip-sub">Held-out intensity</div></div>', unsafe_allow_html=True)
        with evidence[2]:
            st.button("Explore model studio →", on_click=navigate, args=("Model studio",), width="stretch")
            st.caption("Inspect metrics and test windows")
    section("Caregiver review")
    with st.container(border=True):
        st.subheader("Follow-up")
        st.caption("Review decisions are kept for this session.")
        feedback = st.session_state.setdefault(f"feedback_{source}", {})
        x, y, z = st.columns([1, 1, 1])
        if x.button("Mark as expected", width="stretch"):
            feedback[person] = "Marked as expected."
        if y.button("Plan a check-in", type="primary", width="stretch"):
            feedback[person] = "Check-in noted."
        report = (f"# SeniorCare review\n\nPerson: {person_name}\n{measure_label}: {measurement}\n"
                  f"Profile: {profile}\nSimulated walking change: {drop}%\n"
                  f"Review: {feedback.get(person, 'Not reviewed')}\n\nDaily history is simulated. "
                  "This prototype does not diagnose illness or provide emergency monitoring.\n")
        z.download_button("Export review", report, "seniorcare-review.md", mime="text/markdown", width="stretch")
        if person in feedback:
            st.success(feedback[person])
            if st.button("Clear review"):
                del feedback[person]
                st.rerun()
        # Read the latest decision after button handling.
        st.caption("Use Scenario lab to demonstrate a change in walking.")
        nav1, nav2 = st.columns(2)
        nav1.button("Open scenario lab →", on_click=navigate, args=("Scenario lab",), width="stretch")
        nav2.button("Open daily journal →", on_click=navigate, args=("Daily journal",), width="stretch")

elif view == "Scenario lab":
    hero("Scenario lab", f"{person_name} · Explore a simulated change in walking", "Interactive demonstration")
    with st.container(border=True):
        st.subheader("Choose a scenario")
        st.caption("These controls change the simulated history and alert only.")
        a, b, c = st.columns(3)
        a.button("Usual day", on_click=set_scenario, args=(0,), width="stretch")
        b.button("Reduced walking", on_click=set_scenario, args=(25,), width="stretch")
        c.button("Check-in alert", on_click=set_scenario, args=(55,), type="primary", width="stretch")
        if "custom_drop" not in st.session_state:
            st.session_state.custom_drop = drop
        st.slider("Custom walking reduction (%)", 0, 100, step=5, key="custom_drop",
                  on_change=lambda: setattr(st.session_state, "demo_drop", st.session_state.custom_drop))
        st.caption(f"Active scenario · {drop}% reduction · Flag threshold 40%")
    notice()
    with st.container(border=True):
        st.subheader("Scenario impact")
        trend_chart()
        a, b, c = st.columns(3)
        a.metric("Baseline", f"{usual:.2f} min")
        b.metric("Scenario", f"{today:.2f} min")
        c.metric("Change", f"{drop}%")
    st.button("Return to care overview →", on_click=navigate, args=("Care overview",))

elif view == "Care assistant":
    hero("Care assistant", "Practical guidance for everyday caregiver questions.", "Care support")
    render_assistant()

elif view == "Daily journal":
    render_journal()

elif view == "Prediction lab":
    hero("Prediction lab", "Run the trained models on prepared sensor features.", "Interactive models")
    render_prediction()

else:
    hero("Model studio", "Explore models trained on synthetic movement features.", "Demo research workspace")
    render_demo_metrics()
    st.stop()
    if real_mode and (OUT / "member2" / "evaluation.csv").exists():
        evaluation = load("member2/evaluation.csv")
        matrix = pd.crosstab(evaluation.actual, evaluation.predicted)
        labels = sorted(set(matrix.index) | set(matrix.columns))
        matrix = matrix.reindex(index=labels, columns=labels, fill_value=0)
        correct = np.diag(matrix.to_numpy())
        denominator = matrix.sum(axis=1).to_numpy() + matrix.sum(axis=0).to_numpy()
        f1 = np.divide(2 * correct, denominator, out=np.zeros(len(labels)), where=denominator != 0).mean()
        with st.container(border=True):
            section("Member 2 · Classification")
            st.subheader("Activity recognition")
            a, b, c = st.columns(3)
            a.metric("Test accuracy", f"{(evaluation.actual == evaluation.predicted).mean():.1%}")
            b.metric("Macro F1", f"{f1:.3f}")
            c.metric("Test windows", f"{len(evaluation):,}")
            cells = matrix.rename_axis(index="Actual", columns="Predicted").stack().rename("Windows").reset_index()
            heat = alt.Chart(cells).mark_rect(cornerRadius=4).encode(
                x="Predicted:N", y="Actual:N", color=alt.Color("Windows:Q", scale=alt.Scale(scheme="tealblues")),
                tooltip=["Actual:N", "Predicted:N", "Windows:Q"]).properties(height=280)
            st.altair_chart(heat, width="stretch")
            st.caption("True labels are used for evaluation. Hover over a cell to inspect errors.")
    path = OUT / "member1" / "predictions.csv"
    if path.exists():
        p = pd.read_csv(path)
        error = p.predicted - p.actual
        variance = ((p.actual - p.actual.mean()) ** 2).sum()
        with st.container(border=True):
            section("Member 1 · Regression")
            st.subheader("Movement intensity")
            a, b, c, d = st.columns(4)
            a.metric("MAE", f"{error.abs().mean():.3f} g")
            b.metric("RMSE", f"{np.sqrt((error ** 2).mean()):.3f} g")
            c.metric("R²", f"{1 - (error ** 2).sum() / variance:.3f}" if variance else "N/A")
            d.metric("Unseen people", int(p.subject.nunique()))
            test_people = sorted(p.subject.unique().tolist())[:2]
            test_names = {pid: f"Person {i}" for i, pid in enumerate(test_people, start=1)}
            subject = st.selectbox("Inspect person", test_people, format_func=lambda pid: test_names[pid])
            subset = p[p.subject == subject]
            scatter = alt.Chart(subset).mark_circle(size=32, opacity=.55).encode(
                x=alt.X("actual:Q", title="Measured intensity (g)"),
                y=alt.Y("predicted:Q", title="Predicted intensity (g)"),
                color=alt.Color("activity:N", title="True activity"),
                tooltip=["window_id:Q", "activity:N", "actual:Q", "predicted:Q"])
            limit = float(p[["actual", "predicted"]].max().max())
            line = alt.Chart(pd.DataFrame({"x": [0, limit], "y": [0, limit]})).mark_line(
                strokeDash=[5, 5], color="#9daab5").encode(x="x:Q", y="y:Q")
            st.altair_chart((scatter + line).properties(height=300), width="stretch")
            st.caption("Dashed line indicates perfect agreement. Intensity is a sensor-derived proxy.")
            with st.expander("Inspect prediction windows"):
                st.dataframe(subset.drop(columns=["subject"]), hide_index=True)
    summary_path = OUT / "member3" / "cluster_summary.csv"
    if real_mode and summary_path.exists():
        summary = pd.read_csv(summary_path)
        with st.container(border=True):
            section("Member 3 · Clustering")
            st.subheader("Activity profile clusters")
            a, b, c = st.columns(3)
            a.metric("Clusters", int(summary.cluster_id.nunique()))
            b.metric("Test windows", f"{int(summary.test_windows.sum()):,}")
            c.metric("Silhouette", "0.106")
            st.caption("Silhouette was reported on a 2,000-window sample of the full dataset. "
                       "A low score indicates substantial overlap between clusters.")
            chart_data = summary.copy()
            chart_data["Cluster"] = chart_data.cluster_id.map(lambda v: f"Cluster {int(v)}")
            chart_data["Train windows"] = chart_data.train_windows
            chart_data["Test windows"] = chart_data.test_windows
            chart_data = chart_data.melt(id_vars=["Cluster"], value_vars=["Train windows", "Test windows"],
                                        var_name="Split", value_name="Windows")
            bars = alt.Chart(chart_data).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                x=alt.X("Cluster:N", title=None),
                y=alt.Y("Windows:Q", title="Windows"),
                color=alt.Color("Split:N", scale=alt.Scale(range=["#55c2b5", "#829887"])),
                tooltip=["Cluster:N", "Split:N", "Windows:Q"]).properties(height=250)
            st.altair_chart(bars, width="stretch")
            st.caption("K-means and scaling were fit on all windows, including the test split. "
                       "The split counts are descriptive and do not establish held-out clustering performance.")
            with st.expander("Interpret clusters"):
                st.dataframe(summary.rename(columns={
                    "cluster_id": "Cluster", "train_windows": "Train windows",
                    "test_windows": "Test windows", "mean_intensity_g": "Mean intensity (g)",
                    "dominant_activity": "Most common activity", "dominant_share": "Share",
                    "second_activity": "Second activity"}), hide_index=True)
                st.caption("Activity descriptions and intensity averages use the training portion.")
    live_metrics = Path(__file__).resolve().parent / "models" / "live_cluster_metrics.json"
    if live_metrics.exists():
        scores = json.loads(live_metrics.read_text())
        with st.container(border=True):
            section("Prediction lab · Train-only clustering")
            st.subheader("Reusable cluster pipeline")
            a, b, c = st.columns(3)
            a.metric("Training people", scores["training_subjects"])
            b.metric("Train silhouette", f"{scores['silhouette_train']:.3f}")
            c.metric("Test silhouette", f"{scores['silhouette_test']:.3f}")
            st.caption(f"Scaled and fitted on training subjects only. Test score uses a sample of "
                       f"{scores['silhouette_sample']:,} windows from {scores['test_subjects']} unseen people. "
                       "Weak separation remains. Cluster IDs differ from the original Member 3 analysis.")
    if not real_mode:
        st.caption("Model studio shows held-out research results when available.")

with st.expander("Method and limitations"):
    st.markdown("""
- SeniorCare supports human review and does not diagnose illness or provide emergency monitoring.
- UCI HAR participants were aged 19–48. Validation on older adults is needed.
- Daily history and check-in scenarios are simulated.
- UCI HAR duration uses one 1.28-second stride per window as an approximation.
- Member 3 clustered all windows together. Its silhouette score of 0.106 indicates weak separation.
- Movement intensity in g is a sensor-derived proxy. Confidence can be high for incorrect predictions.
""")
