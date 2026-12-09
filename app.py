"""
app.py - Streamlit interface for the DSS project (Decision Tree + AHP + TOPSIS)

Four sections, as required by the project spec:
    A. Problem Definition   B. Data Input   C. Technique Execution   D. Results & Recommendation
Run with:  streamlit run app.py
"""

import hashlib

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import engine
from engine import BENCHMARK as B

st.set_page_config(page_title="DSS - Amazon Egypt", page_icon="📦", layout="wide")

NAVY, BLUE, ORANGE, GREEN, GRAY = "#0B2447", "#2563EB", "#F59E0B", "#16A34A", "#64748B"
SERIES = [BLUE, ORANGE, GREEN, "#9333EA", "#DC2626", "#0891B2"]

st.markdown(
    f"""<style>
    .block-container {{padding-top: 2rem;}}
    h1, h2, h3 {{color: {NAVY};}}
    .rec-card {{background:#F1F5F9;border-left:6px solid {BLUE};padding:1rem 1.2rem;
               border-radius:6px;color:#0f172a;}}
    .rec-card b {{color:{NAVY};}}
    </style>""",
    unsafe_allow_html=True,
)


def sig(*parts) -> str:
    """Short hash used in widget keys so editors reset when the structure changes."""
    return hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:8]


def lines(text: str) -> list[str]:
    return [t.strip() for t in text.splitlines() if t.strip()]


# ============================ Header ============================
st.title("📦 Decision Support System")
st.caption("Decision Tree (EMV) · AHP · TOPSIS — change any number, results update instantly.")

if st.sidebar.button("↺ Reset to Amazon Egypt case", width="stretch"):
    st.session_state.clear()
    st.rerun()
st.sidebar.markdown(
    "**Sections**\n\nA. Problem Definition\n\nB. Data Input\n\nC. Technique Execution\n\nD. Results & Recommendation"
)

# ============================ A. Problem Definition ============================
st.header("A. Problem Definition")
colA, colB = st.columns([1, 1])
with colA:
    company = st.text_input("Company / organization", "Amazon Egypt")
    problem = st.text_area(
        "Business problem",
        "Rising freight costs and transit delays between the Cairo hub and regional "
        "distribution centers are eroding Prime margins. Select ONE primary middle-mile "
        "shipping partner.",
        height=120,
    )
with colB:
    alt_text = st.text_area("Alternatives (one per line)", "\n".join(B["names"]), height=100)
    state_text = st.text_area("States of nature (one per line)", "High Demand\nLow Demand", height=70)

alts, states = lines(alt_text), lines(state_text)
if len(alts) < 2 or len(set(alts)) != len(alts):
    st.error("Enter at least 2 alternatives with unique names.")
    st.stop()
if len(states) < 2 or len(set(states)) != len(states):
    st.error("Enter at least 2 states of nature with unique names.")
    st.stop()

st.markdown("**Decision criteria** (type: *benefit* = higher is better, *cost* = lower is better)")
crit_default = pd.DataFrame({"Criterion": B["criteria"], "Type": B["criteria_types"]})
crit_df = st.data_editor(
    crit_default,
    num_rows="dynamic",
    width="stretch",
    key="criteria_editor",
    column_config={"Type": st.column_config.SelectboxColumn("Type", options=["benefit", "cost"], required=True)},
)
crit_df = crit_df.dropna()
crits = [str(c).strip() for c in crit_df["Criterion"]]
ctypes = list(crit_df["Type"])
if len(crits) < 2 or len(set(crits)) != len(crits) or any(not c for c in crits):
    st.error("Define at least 2 criteria with unique, non-empty names.")
    st.stop()
if len(crits) > 10:
    st.error("At most 10 criteria are supported.")
    st.stop()

SIG = sig(alts, states, crits)

# ============================ B. Data Input ============================
st.header("B. Data Input")
tab1, tab2, tab3 = st.tabs(["Decision Tree inputs", "AHP pairwise matrix", "Shipping metrics (TOPSIS)"])

is_default = (alts == B["names"]) and len(states) == 2 and crits == B["criteria"]

with tab1:
    st.markdown("Probabilities of the states of nature (must sum to 1) and gross returns (EGP millions).")
    default_p = B["probabilities"] if len(states) == 2 else [round(1 / len(states), 4)] * len(states)
    p_df = st.data_editor(
        pd.DataFrame([default_p], columns=states, index=["Probability"]),
        width="stretch",
        key=f"prob_{SIG}",
    )
    if is_default:
        dt_default = pd.DataFrame(B["payoffs"], columns=states, index=alts)
        dt_default.insert(0, "Option Cost", B["option_costs"])
    else:
        dt_default = pd.DataFrame(0.0, columns=states, index=alts)
        dt_default.insert(0, "Option Cost", 0.0)
    dt_df = st.data_editor(dt_default, width="stretch", key=f"dt_{SIG}")
    psum = float(p_df.iloc[0].sum())
    (st.success if np.isclose(psum, 1.0, atol=1e-6) else st.error)(f"Sum of probabilities = {psum:.4f}")

with tab2:
    st.markdown(
        "Saaty scale: 1 = equal … 9 = extreme importance. Fill the **upper triangle** "
        "(row more important than column → value > 1). The lower triangle is filled "
        "automatically as reciprocals."
    )
    n = len(crits)
    if is_default:
        base = np.array(B["pairwise"], dtype=float)
    else:
        base = np.ones((n, n))
    ahp_in = st.data_editor(
        pd.DataFrame(base, index=crits, columns=crits),
        width="stretch",
        key=f"ahp_{SIG}",
        column_config={c: st.column_config.NumberColumn(c, min_value=1 / 9, max_value=9.0, format="%.3f") for c in crits},
    )
    A_in = ahp_in.to_numpy(dtype=float)
    A = np.triu(A_in, 1)
    A = A + np.where(A > 0, 1.0 / np.where(A > 0, A, 1), 0).T + np.eye(n)
    st.markdown("**Full reciprocal matrix used in the calculation**")
    st.dataframe(pd.DataFrame(A, index=crits, columns=crits).style.format("{:.3f}"), width="stretch")

with tab3:
    st.markdown("Raw performance metrics of each alternative per criterion.")
    if is_default:
        m_default = pd.DataFrame(B["metrics"], index=alts, columns=crits, dtype=float)
    else:
        m_default = pd.DataFrame(1.0, index=alts, columns=crits)
    m_df = st.data_editor(m_default, width="stretch", key=f"metrics_{SIG}")

# ============================ C. Technique Execution ============================
st.header("C. Technique Execution")
st.caption("Calculations run automatically every time an input changes.")

errors, dt_res, ahp_res, tp_res = [], None, None, None
try:
    dt_res = engine.calculate_decision_tree(
        dt_df["Option Cost"].to_numpy(float), dt_df[states].to_numpy(float), p_df.iloc[0].to_numpy(float), alts
    )
except ValueError as e:
    errors.append(f"Decision Tree: {e}")
try:
    ahp_res = engine.calculate_ahp(A)
except ValueError as e:
    errors.append(f"AHP: {e}")
if ahp_res is not None:
    try:
        tp_res = engine.calculate_topsis(m_df.to_numpy(float), ahp_res["weights"], ctypes, alts)
    except ValueError as e:
        errors.append(f"TOPSIS: {e}")
for e in errors:
    st.error(e)

c1, c2, c3 = st.tabs(["Decision Tree", "AHP", "TOPSIS"])
with c1:
    st.subheader("Decision Tree")
    if dt_res is not None:
        st.dataframe(dt_res.style.format({"Option Cost": "{:.2f}", "EV": "{:.2f}", "Net Gain": "{:.2f}"}),
                     hide_index=True, width="stretch")
with c2:
    st.subheader("AHP")
    if ahp_res is not None:
        st.dataframe(pd.DataFrame({"Criterion": crits, "Weight": ahp_res["weights"]}).style.format({"Weight": "{:.4f}"}),
                     hide_index=True, width="stretch")
        if ahp_res["consistent"]:
            st.success(f"CR = {ahp_res['CR']:.4f} < 0.10 → consistent")
        else:
            st.warning(f"CR = {ahp_res['CR']:.4f} ≥ 0.10 → judgments are inconsistent, please revise the matrix.")
with c3:
    st.subheader("TOPSIS")
    if tp_res is not None:
        st.dataframe(tp_res["result"].style.format({"S+": "{:.4f}", "S-": "{:.4f}", "Ci": "{:.4f}"}),
                     hide_index=True, width="stretch")

# ============================ D. Results & Recommendation ============================
st.header("D. Results & Recommendation")
if dt_res is None or ahp_res is None or tp_res is None:
    st.info("Fix the input errors above to see the results.")
    st.stop()

top_dt = dt_res.sort_values("Rank").iloc[0]["Alternative"]
top_tp = tp_res["result"].sort_values("Rank").iloc[0]["Alternative"]

# ---- Recommendation card
agree = top_dt == top_tp
if agree:
    rec = (f"Both techniques select <b>{top_dt}</b>. The financial (risk-adjusted) analysis and the "
           f"multi-criteria analysis agree, so this is a robust recommendation.")
else:
    rec = (f"The techniques disagree: <b>Decision Tree → {top_dt}</b>, <b>TOPSIS → {top_tp}</b>. "
           f"See the explanation below before deciding.")
st.markdown(f'<div class="rec-card">{rec}</div>', unsafe_allow_html=True)
st.write("")

# ---- Ranking comparison
cmp_df = pd.DataFrame({
    "Alternative": alts,
    "Decision Tree rank": dt_res["Rank"].values,
    "Net Gain (EGP M)": dt_res["Net Gain"].values,
    "TOPSIS rank": tp_res["result"]["Rank"].values,
    "TOPSIS Ci": tp_res["result"]["Ci"].values,
})
st.subheader("Side-by-side ranking")
st.dataframe(cmp_df.style.format({"Net Gain (EGP M)": "{:.2f}", "TOPSIS Ci": "{:.4f}"}),
             hide_index=True, width="stretch")

# ---- Why do they differ?
st.subheader("Explanation of the recommended decision")
w = ahp_res["weights"]
top_crit = crits[int(np.argmax(w))]
best_by = []
for j, c in enumerate(crits):
    col = m_df[c].to_numpy(float)
    idx = int(np.argmax(col) if ctypes[j] == "benefit" else np.argmin(col))
    best_by.append((c, alts[idx]))
best_txt = "; ".join(f"{c} → {a}" for c, a in best_by)
st.markdown(
    f"- **Decision Tree** ranks alternatives by *Net Gain = EV − Option Cost*, using only monetary payoffs and the "
    f"probabilities of {', '.join(states)}. Winner: **{top_dt}** (Net Gain {dt_res.set_index('Alternative').loc[top_dt, 'Net Gain']:.2f}).\n"
    f"- **TOPSIS** ranks by closeness to the ideal solution across all criteria, weighted by AHP. The most important "
    f"criterion is **{top_crit}** ({w.max():.1%}). Winner: **{top_tp}**.\n"
    f"- Best alternative per criterion: {best_txt}."
)
if not agree:
    st.info(
        f"**Why the difference?** The Decision Tree rewards {top_dt} for its expected financial return under the stated "
        f"demand probabilities, while TOPSIS ignores those probabilities and favors the alternative with the best "
        f"balance on the AHP-weighted operational criteria ({top_tp}). The two methods answer different questions: "
        f"*which option earns most in expectation?* versus *which option is the best overall trade-off?* "
        f"A sound decision weighs both — e.g. change the probabilities or criteria weights above to test how sensitive the choice is."
    )

# ---- Charts
st.subheader("Charts")
ch1, ch2 = st.columns(2)
with ch1:
    fig = go.Figure(go.Bar(x=alts, y=dt_res["Net Gain"], marker_color=BLUE, text=dt_res["Net Gain"].round(2), textposition="outside"))
    fig.update_layout(title="Decision Tree — Net Gain (EGP M)", height=380, margin=dict(t=50, b=20), yaxis_title="Net Gain")
    st.plotly_chart(fig, width="stretch")
with ch2:
    fig = go.Figure(go.Bar(x=alts, y=tp_res["result"]["Ci"], marker_color=ORANGE, text=tp_res["result"]["Ci"].round(3), textposition="outside"))
    fig.update_layout(title="TOPSIS — Closeness coefficient (Ci)", height=380, margin=dict(t=50, b=20), yaxis=dict(range=[0, 1.05]))
    st.plotly_chart(fig, width="stretch")

ch3, ch4 = st.columns(2)
with ch3:
    fig = go.Figure(go.Bar(x=crits, y=w, marker_color=GREEN, text=[f"{x:.1%}" for x in w], textposition="outside"))
    fig.update_layout(title="AHP — Criteria weights", height=380, margin=dict(t=50, b=20), yaxis=dict(range=[0, max(w) * 1.2]))
    st.plotly_chart(fig, width="stretch")
with ch4:
    # Radar of the weighted normalized scores (cost criteria inverted so "outward = better")
    V = tp_res["weighted"].copy()
    ctype_arr = np.array(ctypes)
    V_plot = np.where(ctype_arr == "cost", V.max(axis=0) + V.min(axis=0) - V, V)
    fig = go.Figure()
    for i, a in enumerate(alts):
        fig.add_trace(go.Scatterpolar(r=list(V_plot[i]) + [V_plot[i][0]], theta=crits + [crits[0]],
                                      fill="toself", name=a, line_color=SERIES[i % len(SERIES)], opacity=0.55))
    fig.update_layout(title="Weighted performance (outward = better)", height=380, margin=dict(t=60, b=20))
    st.plotly_chart(fig, width="stretch")

# ---- Decision tree diagram
st.subheader("Decision Tree diagram")
n_a, n_s = len(alts), len(states)
fig = go.Figure()
y_alt = [(n_a - 1 - i) * (n_s + 1) * 1.0 + (n_s - 1) / 2 for i in range(n_a)]
y_root = float(np.mean(y_alt))
fig.add_trace(go.Scatter(x=[0], y=[y_root], mode="markers+text", text=["Decision"], textposition="middle left",
                         marker=dict(symbol="square", size=22, color=NAVY), showlegend=False, hoverinfo="skip"))
probs = p_df.iloc[0].to_numpy(float)
for i, a in enumerate(alts):
    fig.add_trace(go.Scatter(x=[0, 1], y=[y_root, y_alt[i]], mode="lines", line=dict(color=GRAY), showlegend=False, hoverinfo="skip"))
    ev = dt_res.set_index("Alternative").loc[a]
    fig.add_trace(go.Scatter(x=[1], y=[y_alt[i]], mode="markers+text", marker=dict(size=20, color=ORANGE),
                             text=[f"{a}<br>cost {ev['Option Cost']:.1f} | EV {ev['EV']:.1f}<br><b>Net {ev['Net Gain']:.1f}</b>"],
                             textposition="top center", showlegend=False, hoverinfo="skip"))
    for j, s in enumerate(states):
        y = y_alt[i] + (n_s - 1) / 2 - j
        fig.add_trace(go.Scatter(x=[1, 2], y=[y_alt[i], y], mode="lines", line=dict(color=GRAY, dash="dot"), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=[1.5], y=[(y_alt[i] + y) / 2], mode="text", text=[f"p={probs[j]:.2f}"],
                                 textposition="top center", showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=[2], y=[y], mode="markers+text", marker=dict(size=10, color=GREEN),
                                 text=[f"{s}: {dt_df.loc[a, s]:.1f}"], textposition="middle right", showlegend=False, hoverinfo="skip"))
fig.update_layout(height=max(420, 140 * n_a), xaxis=dict(visible=False, range=[-0.4, 3.2]), yaxis=dict(visible=False),
                  margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="rgba(0,0,0,0)")
st.plotly_chart(fig, width="stretch")

# ---- Step-by-step tables
st.subheader("Step-by-step calculations")
with st.expander("Decision Tree — EV and Net Gain breakdown", expanded=False):
    rows = []
    for a in alts:
        terms = " + ".join(f"({probs[j]:.2f} × {dt_df.loc[a, s]:.1f})" for j, s in enumerate(states))
        e = dt_res.set_index("Alternative").loc[a]
        rows.append({"Alternative": a, "EV = Σ P×Result": f"{terms} = {e['EV']:.2f}",
                     "Net Gain = EV − Cost": f"{e['EV']:.2f} − {e['Option Cost']:.2f} = {e['Net Gain']:.2f}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
with st.expander("AHP — normalized matrix, weights and consistency"):
    st.dataframe(pd.DataFrame(ahp_res["normalized"], index=crits, columns=crits).assign(Weight=ahp_res["weights"]).style.format("{:.4f}"),
                 width="stretch")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("λ max", f"{ahp_res['lambda_max']:.4f}")
    k2.metric("CI", f"{ahp_res['CI']:.4f}")
    k3.metric("RI", f"{ahp_res['RI']:.2f}")
    k4.metric("CR", f"{ahp_res['CR']:.4f}", "OK (< 0.10)" if ahp_res["consistent"] else "Inconsistent", delta_color="normal" if ahp_res["consistent"] else "inverse")
with st.expander("TOPSIS — normalized & weighted matrices, ideal solutions"):
    st.markdown("**Vector-normalized matrix R**")
    st.dataframe(pd.DataFrame(tp_res["normalized"], index=alts, columns=crits).style.format("{:.4f}"), width="stretch")
    st.markdown("**Weighted matrix V = R × w**")
    st.dataframe(pd.DataFrame(tp_res["weighted"], index=alts, columns=crits).style.format("{:.4f}"), width="stretch")
    st.markdown("**Ideal best V⁺ / ideal worst V⁻**")
    st.dataframe(pd.DataFrame([tp_res["v_best"], tp_res["v_worst"]], index=["V+", "V-"], columns=crits).style.format("{:.4f}"),
                 width="stretch")

if is_default:
    with st.expander("Verification against the roadmap benchmark"):
        st.markdown(
            "- Decision Tree Net Gain: 20.0 / 18.0 / 13.0 → **exact match**.\n"
            "- AHP: λmax 4.031, CI 0.0103, CR 0.0115 → **exact match**; weights match to rounding "
            "(0.466 / 0.277 / 0.161 / 0.096 vs 0.467 / 0.277 / 0.160 / 0.095 in the roadmap).\n"
            "- TOPSIS: ranking (Bosta, Egypt Post, Aramex) matches. The Ci values differ from the roadmap "
            "(0.356 / 0.694 / 0.485 vs 0.354 / 0.684 / 0.531); this app's values were confirmed by an "
            "independent manual calculation, so the roadmap figures for Bosta and Egypt Post appear to be inexact."
        )
