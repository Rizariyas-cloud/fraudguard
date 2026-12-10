"""FraudGuard 2.0 dashboard (Streamlit).

Scoring goes through the FastAPI service over HTTP; this file never loads the model.
Pages:
  Overview, Explainability   -> scored batch, NO ground-truth labels (a scorer does not know the outcome)
  Model performance          -> offline evaluation, labels visible
  Monitoring                 -> simulated drift on the static dataset

    streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_recall_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import constants as C  # noqa: E402  (constants and cost maths only, no model)
from src.threshold import THRESHOLD_GRID, cost_row, no_model_cost_per_day  # noqa: E402

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")

# ------------------------------------------------------------------ palette: graphite, brass, brick, sage
BG, PANEL, PANEL2, LINE = "#141311", "#1C1A17", "#24211D", "#34302A"
TEXT, MUTED, FAINT = "#EDE6DA", "#A0968A", "#6E665C"
BRASS, BRICK, SAGE, SAND = "#D9A441", "#C8553D", "#7FA97A", "#B9A88C"
FONT = "IBM Plex Sans, -apple-system, Helvetica Neue, Arial, sans-serif"
MONO = "IBM Plex Mono, SFMono-Regular, Menlo, monospace"

st.set_page_config(page_title="FraudGuard 2.0", page_icon="🛡️", layout="wide", initial_sidebar_state="expanded")

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Serif:wght@500;600&display=swap');
html, body, .stApp, .stMarkdown, p, label, input, textarea, button {{ font-family: {FONT}; }}
[data-testid="stIconMaterial"] {{ font-family: "Material Symbols Rounded" !important; }}
.stApp {{ background: {BG}; }}
header[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stToolbar"], [data-testid="stDecoration"] {{ display: none; }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1500px; }}
section[data-testid="stSidebar"] {{ background: #11100E; border-right: 1px solid {LINE}; }}
section[data-testid="stSidebar"] .block-container {{ padding-top: 1.2rem; }}

/* sidebar navigation: radio styled as a menu */
section[data-testid="stSidebar"] div[role="radiogroup"] {{ gap: 2px; width: 100%; }}
section[data-testid="stSidebar"] div[role="radiogroup"] > div {{ width: 100%; }}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] {{
  padding: 9px 12px; border-radius: 6px; margin: 0; width: 100%; border-left: 3px solid transparent; }}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child {{ display: none; }}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] p {{ font-size: 0.95rem; color: {MUTED}; }}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] {{
  background: {PANEL2}; border-left: 3px solid {BRASS}; }}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] p {{ color: {TEXT}; font-weight: 600; }}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover {{ background: {PANEL}; }}
section[data-testid="stSidebar"] div[role="radiogroup"][aria-orientation="horizontal"] > div {{ width: auto; }}

/* bordered containers become panels */
div[data-testid="stVerticalBlockBorderWrapper"], div[data-testid="stContainer"] {{
  background: {PANEL}; border: 1px solid {LINE} !important; border-radius: 10px; }}

h1, h2, h3 {{ font-family: 'IBM Plex Serif', Georgia, serif !important; color: {TEXT}; letter-spacing: -0.01em; }}
.fg-brand {{ display: flex; gap: 10px; align-items: center; margin-bottom: 4px; }}
.fg-brand b {{ font-family: 'IBM Plex Serif', Georgia, serif; font-size: 1.35rem; color: {TEXT}; }}
.fg-brand small {{ display: block; color: {MUTED}; font-size: .78rem; margin-top: 2px; }}
.fg-side-label {{ font-family: {MONO}; font-size: .7rem; letter-spacing: .12em; text-transform: uppercase;
  color: {FAINT}; margin: 18px 0 6px 2px; }}
.fg-side-card {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 8px; padding: 10px 12px;
  font-size: .85rem; color: {MUTED}; line-height: 1.6; }}
.fg-side-card b {{ color: {TEXT}; font-weight: 500; font-family: {MONO}; }}

.fg-head {{ display: flex; justify-content: space-between; align-items: flex-end; gap: 20px;
  border-bottom: 1px solid {LINE}; padding-bottom: 14px; margin-bottom: 18px; }}
.fg-head h1 {{ margin: 0; padding: 0; font-size: 2.0rem; font-weight: 600; }}
.fg-head p {{ margin: 4px 0 0 0; color: {MUTED}; font-size: .95rem; }}
.fg-pills {{ display: flex; gap: 8px; flex-wrap: wrap; justify-content: flex-end; }}
.fg-pill {{ font-family: {MONO}; font-size: .75rem; color: {MUTED}; border: 1px solid {LINE}; background: {PANEL};
  padding: 5px 10px; border-radius: 999px; white-space: nowrap; }}
.fg-pill i {{ display: inline-block; width: 7px; height: 7px; border-radius: 50%; margin-right: 6px; }}

.fg-kpi {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 10px; padding: 16px 18px 14px;
  position: relative; overflow: hidden; min-height: 148px; }}
.fg-kpi::before {{ content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 3px; background: var(--tone); }}
.fg-kpi-label {{ font-family: {MONO}; font-size: .7rem; letter-spacing: .1em; text-transform: uppercase; color: {MUTED}; }}
.fg-kpi-value {{ font-size: 2.0rem; font-weight: 600; color: {TEXT}; margin: 6px 0 2px; font-variant-numeric: tabular-nums; }}
.fg-kpi-sub {{ font-size: .8rem; color: {MUTED}; min-height: 1.1rem; }}
.fg-bar {{ height: 5px; background: {PANEL2}; border-radius: 3px; margin-top: 10px; overflow: hidden; }}
.fg-bar span {{ display: block; height: 100%; border-radius: 3px; }}

.fg-title {{ font-size: 1.02rem; font-weight: 600; color: {TEXT}; margin: 2px 0 0 2px; }}
.fg-title span {{ display: block; font-weight: 400; font-size: .8rem; color: {MUTED}; margin-top: 2px; }}
.fg-note {{ border-left: 3px solid {BRASS}; background: {PANEL}; padding: 9px 14px; border-radius: 0 6px 6px 0;
  color: {SAND}; font-size: .86rem; margin: 0 0 16px 0; }}
.fg-shap-row {{ display: grid; grid-template-columns: 170px 1fr 64px; gap: 10px; align-items: center;
  font-size: .85rem; color: {TEXT}; margin: 8px 0; }}
.fg-shap-row em {{ font-style: normal; color: {MUTED}; font-size: .75rem; display: block; }}
.fg-shap-track {{ height: 10px; background: {PANEL2}; border-radius: 2px; overflow: hidden; }}
.fg-shap-track span {{ display: block; height: 100%; }}
.fg-shap-val {{ font-family: {MONO}; text-align: right; font-size: .8rem; }}
.fg-tx {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin: 6px 0 12px; }}
.fg-tx div {{ background: {PANEL2}; border-radius: 6px; padding: 8px 10px; font-size: .75rem; color: {MUTED}; }}
.fg-tx b {{ display: block; color: {TEXT}; font-family: {MONO}; font-size: .95rem; font-weight: 500; margin-top: 2px; }}
div[data-testid="stTabs"] button p {{ font-size: .9rem; }}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ small HTML helpers
def header(title: str, subtitle: str, pills: list[tuple[str, str]]) -> None:
    pill_html = "".join(f'<span class="fg-pill"><i style="background:{c}"></i>{t}</span>' for t, c in pills)
    st.markdown(f'<div class="fg-head"><div><h1>{title}</h1><p>{subtitle}</p></div>'
                f'<div class="fg-pills">{pill_html}</div></div>', unsafe_allow_html=True)


def kpi(col, label: str, value: str, sub: str = "", tone: str = BRASS, bar: float | None = None,
        bar_color: str | None = None) -> None:
    bar_html = ""
    if bar is not None:
        bar_html = (f'<div class="fg-bar"><span style="width:{max(min(bar, 1), 0) * 100:.1f}%;'
                    f'background:{bar_color or tone}"></span></div>')
    col.markdown(f'<div class="fg-kpi" style="--tone:{tone}"><div class="fg-kpi-label">{label}</div>'
                 f'<div class="fg-kpi-value">{value}</div><div class="fg-kpi-sub">{sub}</div>{bar_html}</div>',
                 unsafe_allow_html=True)


def title(text: str, sub: str = "") -> None:
    st.markdown(f'<div class="fg-title">{text}<span>{sub}</span></div>', unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f'<div class="fg-note">{text}</div>', unsafe_allow_html=True)


def style(fig: go.Figure, height: int = 300, legend: bool = False) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=12, b=8), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(family=FONT, size=12, color=MUTED), showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor=PANEL2, bordercolor=LINE, font=dict(family=FONT, color=TEXT)))
    fig.update_xaxes(gridcolor=LINE, zerolinecolor=LINE, linecolor=LINE, tickfont=dict(family=MONO, size=11))
    fig.update_yaxes(gridcolor=LINE, zerolinecolor=LINE, linecolor=LINE, tickfont=dict(family=MONO, size=11))
    return fig


def shap_bars(features: list[dict]) -> str:
    scale = max(abs(f["shap"]) for f in features) or 1.0
    rows = []
    for f in features:
        color = BRICK if f["shap"] > 0 else SAGE
        name = f["feature"] if f["feature"] in ("Time", "Amount") else f"{f['feature']}"
        kind = {"Time": "seconds since first transaction", "Amount": "amount in EUR"}.get(
            f["feature"], "latent PCA component")
        rows.append(
            f'<div class="fg-shap-row"><div>{name} = {f["value"]:,.2f}<em>{kind}</em></div>'
            f'<div class="fg-shap-track"><span style="width:{abs(f["shap"]) / scale * 100:.0f}%;background:{color}">'
            f'</span></div><div class="fg-shap-val" style="color:{color}">{f["shap"]:+.2f}</div></div>')
    return "".join(rows)


# ------------------------------------------------------------------ data access
@st.cache_data(ttl=30, show_spinner=False)
def api_get(path: str):
    try:
        r = requests.get(f"{API_URL}{path}", timeout=5)
        r.raise_for_status()
        return r.json()
    except requests.RequestException:
        return None


@st.cache_data(show_spinner=False)
def api_score_batch(csv_bytes: bytes) -> dict:
    r = requests.post(f"{API_URL}/score/batch", files={"file": ("batch.csv", csv_bytes, "text/csv")}, timeout=180)
    if r.status_code != 200:
        raise RuntimeError(f"API returned {r.status_code}: {r.text[:300]}")
    return r.json()


@st.cache_data(show_spinner=False)
def load_results():
    r = C.RESULTS
    if not (r / "metrics.json").exists():
        return None
    out = {"metrics": json.loads((r / "metrics.json").read_text()),
           "comparison": pd.read_csv(r / "model_comparison.csv"),
           "val": pd.read_csv(r / "val_predictions.csv.gz"),
           "test": pd.read_csv(r / "test_predictions.csv.gz"),
           "drift": pd.read_csv(r / "drift.csv")}
    if (r / "shap_global.csv").exists():
        out["shap_global"] = pd.read_csv(r / "shap_global.csv")
    return out


@st.cache_data(show_spinner=False)
def cost_curve(y, prob, amount, days, cost_review, capacity):
    return pd.DataFrame([cost_row(y, prob, amount, t, days, cost_per_review=cost_review, capacity=capacity)
                         for t in THRESHOLD_GRID])


# ------------------------------------------------------------------ sidebar
health, info = api_get("/health"), api_get("/model/info")
api_ok = bool(health and health.get("model_loaded"))
st.sidebar.markdown(
    f'<div class="fg-brand"><svg width="30" height="34" viewBox="0 0 30 34"><path d="M15 1 L28 6 V16 C28 25 22 30 15 33 '
    f'C8 30 2 25 2 16 V6 Z" fill="none" stroke="{BRASS}" stroke-width="2.2"/><path d="M9 17 L13.5 21.5 L21.5 12.5" '
    f'fill="none" stroke="{TEXT}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg>'
    f'<div><b>FraudGuard</b><small>Card fraud risk scoring · v2.0</small></div></div>', unsafe_allow_html=True)
st.sidebar.markdown('<div class="fg-side-label">Navigate</div>', unsafe_allow_html=True)
page = st.sidebar.radio("Navigate", ["Overview", "Explainability", "Model performance", "Monitoring"],
                        label_visibility="collapsed")

st.sidebar.markdown('<div class="fg-side-label">Batch to score</div>', unsafe_allow_html=True)
source = st.sidebar.radio("Batch", ["Demo batch", "Upload CSV"], horizontal=True, label_visibility="collapsed")
csv_bytes, batch_name = None, None
demo_path = C.DEMO_DIR / "demo_batch.csv"
if source == "Demo batch":
    if demo_path.exists():
        csv_bytes, batch_name = demo_path.read_bytes(), "Demo batch"
else:
    up = st.sidebar.file_uploader("CSV with Time, V1–V28, Amount", type="csv", label_visibility="collapsed")
    if up is not None:
        csv_bytes, batch_name = up.getvalue(), up.name

st.sidebar.markdown('<div class="fg-side-label">Model</div>', unsafe_allow_html=True)
if info:
    st.sidebar.markdown(
        f'<div class="fg-side-card">Model <b>{info["model_name"]}</b><br>Alert threshold <b>{info["threshold"]:.4f}</b><br>'
        f'Version <b>{info["model_version"]}</b> · trained <b>{info["trained_at"][:10]}</b></div>', unsafe_allow_html=True)
status = ("API connected", SAGE) if api_ok else (f"API not reachable ({API_URL})", BRICK)
st.sidebar.markdown(f'<div class="fg-side-label">Status</div><div class="fg-side-card">'
                    f'<span style="color:{status[1]}">●</span> {status[0]}<br>Batch scoring · no transaction feed</div>',
                    unsafe_allow_html=True)

batch = None
if api_ok and csv_bytes is not None:
    try:
        batch = api_score_batch(csv_bytes)
    except (RuntimeError, requests.RequestException) as exc:
        st.sidebar.error(str(exc))
pills = [(f"model · {info['model_name']}" if info else "model · not loaded", BRASS),
         (f"threshold · {info['threshold']:.3f}" if info else "threshold · n/a", SAND),
         ("API connected" if api_ok else "API offline", SAGE if api_ok else BRICK)]


def need_batch() -> bool:
    if not api_ok:
        st.error(f"The API is not reachable at {API_URL}. Start it with `make serve`, then refresh.")
        return False
    if batch is None:
        st.info("Choose a batch in the sidebar. The demo batch appears after `make train`.")
        return False
    return True


# ================================================================== OVERVIEW
def overview() -> None:
    header("Fraud risk overview", f"Scored batch: {batch_name or 'none'} · ranked for analyst review", pills)
    if not need_batch():
        return
    note("No ground-truth labels on this page: a scoring system does not know the outcome when it scores. "
         + ("The demo batch is enriched with extra known frauds, so its flag rate is not representative. "
            if batch_name == "Demo batch" else "") + "Model accuracy is on the Model performance page.")
    df = pd.DataFrame(batch["results"])
    flagged = df["decision"] == "flag_for_review"
    t = batch["threshold"]

    c = st.columns(4)
    kpi(c[0], "Transactions scored", f"{batch['n_rows']:,}", "in this batch", SAND)
    kpi(c[1], "Flagged for review", f"{batch['n_flagged']:,}", f"probability ≥ {t:.3f}", BRICK)
    kpi(c[2], "Flag rate", f"{batch['n_flagged'] / batch['n_rows']:.2%}", "share of batch sent to analysts", BRASS,
        bar=batch["n_flagged"] / batch["n_rows"] * 10, bar_color=BRASS)
    total_value = df["amount"].sum()
    kpi(c[3], "Flagged value", f"€{batch['total_value_flagged']:,.0f}",
        f"{batch['total_value_flagged'] / total_value:.1%} of €{total_value:,.0f} scored", SAGE,
        bar=batch["total_value_flagged"] / max(total_value, 1e-9), bar_color=SAGE)
    st.write("")

    left, mid, right = st.columns([5, 3.2, 3.8], gap="medium")
    with left, st.container(border=True):
        title("Risk score by rank", "every transaction, highest risk first · log scale")
        fig = go.Figure()
        fig.add_scatter(x=df["rank"], y=df["probability"], mode="lines", line=dict(color=BRASS, width=2),
                        fill="tozeroy", fillcolor="rgba(217,164,65,0.10)", hovertemplate="rank %{x}<br>p = %{y:.5f}")
        fig.add_scatter(x=df.loc[flagged, "rank"], y=df.loc[flagged, "probability"], mode="markers",
                        marker=dict(color=BRICK, size=6), hovertemplate="rank %{x}<br>p = %{y:.5f}<extra>flagged</extra>")
        fig.add_hline(y=t, line_dash="dot", line_color=SAND,
                      annotation=dict(text=f"threshold {t:.3f}", font=dict(color=SAND, family=MONO, size=11)))
        fig.update_yaxes(type="log", title=None)
        fig.update_xaxes(title=None)
        st.plotly_chart(style(fig, 290), width="stretch", config={"displayModeBar": False})
    with mid, st.container(border=True):
        title("Amount by decision", "EUR · count on log scale")
        fig = go.Figure()
        bins = dict(start=0, end=float(min(df["amount"].quantile(0.995), 3000)), size=50)
        fig.add_histogram(x=df.loc[~flagged, "amount"], name="Cleared", marker_color=SAND, opacity=0.55, xbins=bins)
        fig.add_histogram(x=df.loc[flagged, "amount"], name="Flagged", marker_color=BRICK, opacity=0.95, xbins=bins)
        fig.update_layout(barmode="overlay")
        fig.update_yaxes(type="log")
        st.plotly_chart(style(fig, 290, legend=True), width="stretch", config={"displayModeBar": False})
    with right, st.container(border=True):
        title("Flagged by elapsed hour", "day × hour since the first transaction, not clock time")
        hours = (df["time"] // 3600).astype(int)
        grid = pd.crosstab(hours[flagged] // 24, hours[flagged] % 24).reindex(
            index=range(int(hours.max() // 24) + 1), columns=range(24), fill_value=0)
        fig = go.Figure(go.Heatmap(
            z=grid.values, x=list(range(24)), y=[f"Day {d + 1}" for d in grid.index],
            colorscale=[[0, PANEL2], [0.35, "#6B4A2A"], [0.7, BRASS], [1, BRICK]], xgap=2, ygap=2,
            showscale=False, hovertemplate="%{y}, hour %{x}<br>%{z} flagged<extra></extra>"))
        fig.update_xaxes(dtick=4, showgrid=False)
        fig.update_yaxes(showgrid=False, autorange="reversed")
        st.plotly_chart(style(fig, 290), width="stretch", config={"displayModeBar": False})

    q_col, s_col = st.columns([7, 5], gap="medium")
    with q_col, st.container(border=True):
        title("Review queue", "highest risk first · the analyst works down this list")
        queue = df.head(300).assign(
            top_reason=df["top_features"].map(lambda f: f"{f[0]['feature']} ({f[0]['direction']})"),
            decision=df["decision"].map({"flag_for_review": "Review", "clear": "Clear"}))
        st.dataframe(queue[["rank", "row_id", "amount", "probability", "decision", "top_reason"]],
                     width="stretch", hide_index=True, height=330,
                     column_config={
                         "rank": st.column_config.NumberColumn("#", width="small"),
                         "row_id": st.column_config.NumberColumn("Row", width="small"),
                         "amount": st.column_config.NumberColumn("Amount (EUR)", format="%.2f"),
                         "probability": st.column_config.ProgressColumn("Risk", min_value=0.0, max_value=1.0,
                                                                        format="%.4f"),
                         "decision": st.column_config.TextColumn("Decision"),
                         "top_reason": st.column_config.TextColumn("Main driver")})
    with s_col, st.container(border=True):
        explain_panel(df, key="overview")


def explain_panel(df: pd.DataFrame, key: str) -> None:
    title("Why this score?", "SHAP contributions in log-odds · brick raises risk, sage lowers it")
    options = df.head(50)
    choice = st.selectbox("Transaction", options.index,
                          format_func=lambda i: f"#{options.at[i, 'rank']} · row {options.at[i, 'row_id']} · "
                                                f"€{options.at[i, 'amount']:,.2f}", key=f"tx_{key}",
                          label_visibility="collapsed")
    row = df.loc[choice]
    decision = "Review" if row["decision"] == "flag_for_review" else "Clear"
    st.markdown(
        f'<div class="fg-tx"><div>Risk<b>{row["probability"]:.4f}</b></div><div>Decision<b>{decision}</b></div>'
        f'<div>Amount<b>€{row["amount"]:,.2f}</b></div><div>Elapsed hour<b>{int(row["time"] // 3600)}</b></div></div>'
        + shap_bars(row["top_features"]), unsafe_allow_html=True)
    st.caption("V1–V28 are anonymised PCA components, so the explanation names a latent component, "
               "not a business reason. Only Time and Amount can be read directly.")


# ================================================================== EXPLAINABILITY
def explainability() -> None:
    header("Explainability", "What drives the model, and why each transaction scored as it did", pills)
    data = load_results()
    g, loc = st.columns([6, 5], gap="medium")
    with g, st.container(border=True):
        title("Global importance", "mean |SHAP| on a validation sample · top 12")
        if data is not None and "shap_global" in data:
            top = data["shap_global"].head(12).iloc[::-1]
            colors = [BRASS if f in ("Time", "Amount") else SAND for f in top["feature"]]
            fig = go.Figure(go.Bar(x=top["mean_abs_shap"], y=top["feature"], orientation="h", marker_color=colors,
                                   hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
            st.plotly_chart(style(fig, 390), width="stretch", config={"displayModeBar": False})
            st.caption("Sand bars are latent PCA components; brass bars (Time, Amount) are directly interpretable.")
        elif (C.FIGURES / "shap_bar.png").exists():
            st.image(str(C.FIGURES / "shap_bar.png"))
        else:
            st.info("Run `make train` to compute explanations.")
    with loc, st.container(border=True):
        if need_batch():
            explain_panel(pd.DataFrame(batch["results"]), key="explain")
    if (C.FIGURES / "shap_beeswarm.png").exists():
        with st.expander("SHAP beeswarm (validation sample)"):
            st.image(str(C.FIGURES / "shap_beeswarm.png"), width=720)


# ================================================================== MODEL PERFORMANCE
def model_performance() -> None:
    header("Model performance", "Offline evaluation on held-out data · labels visible here only", pills)
    data = load_results()
    if data is None:
        st.warning("No results yet. Run `make train`.")
        return
    m, t = data["metrics"], data["metrics"]["test"]
    ci, base = t["ci95"], t["pr_auc_no_skill_baseline"]

    c = st.columns(4)
    kpi(c[0], "PR-AUC (test)", f"{t['pr_auc']:.3f}", f"95% CI {ci['pr_auc'][0]:.3f}–{ci['pr_auc'][1]:.3f} · "
        f"no-skill {base:.4f}", BRASS, bar=t["pr_auc"])
    kpi(c[1], "Recall at threshold", f"{t['recall']:.1%}", f"{t['tp']} of {t['tp'] + t['fn']} frauds caught · "
        f"CI {ci['recall'][0]:.0%}–{ci['recall'][1]:.0%}", SAGE, bar=t["recall"])
    kpi(c[2], "Precision at threshold", f"{t['precision']:.1%}", f"{t['tp']} of {t['tp'] + t['fp']} alerts were fraud · "
        f"CI {ci['precision'][0]:.0%}–{ci['precision'][1]:.0%}", SAND, bar=t["precision"])
    cost, none = t["cost_per_day"]["total_cost_per_day"], t["no_model_cost_per_day"]
    kpi(c[3], "Expected cost per day", f"€{cost:,.0f}", f"vs €{none:,.0f} with no model · stated assumptions", BRICK,
        bar=cost / max(none, 1e-9), bar_color=BRICK)
    st.write("")
    note(f"<b>{m['selected_model']['name']}</b> selected. {m['selection']['verdict']} Threshold "
         f"{m['threshold']['value']:.4f} chosen on validation; the test set ({m['dataset']['splits']['test']['frauds']} "
         "frauds) was scored once.")

    tabs = st.tabs(["Model comparison", "Precision–recall", "Confusion matrix", "Threshold & cost"])
    with tabs[0], st.container(border=True):
        comp = data["comparison"].sort_values("val_pr_auc_mean")
        selected = m["selected_model"]["name"]
        fig = go.Figure(go.Bar(
            x=comp["val_pr_auc_mean"], y=comp["model"], orientation="h",
            error_x=dict(type="data", array=comp["val_pr_auc_std"], color=MUTED, thickness=1.2),
            marker_color=[BRASS if x == selected else SAND for x in comp["model"]],
            hovertemplate="%{y}<br>PR-AUC %{x:.4f}<extra></extra>"))
        fig.update_xaxes(range=[0, 1], title="Validation PR-AUC (mean ± std over seeds)")
        st.plotly_chart(style(fig, 280), width="stretch", config={"displayModeBar": False})
        show = data["comparison"][["model", "val_pr_auc_mean", "val_pr_auc_std", "val_roc_auc_mean",
                                   "precision_at_tuned", "recall_at_tuned", "f1_at_tuned", "fit_seconds"]]
        st.dataframe(show.round(4), width="stretch", hide_index=True, column_config={
            "model": "Model", "val_pr_auc_mean": "PR-AUC", "val_pr_auc_std": "± std", "val_roc_auc_mean": "ROC-AUC",
            "precision_at_tuned": "Precision*", "recall_at_tuned": "Recall*", "f1_at_tuned": "F1*",
            "fit_seconds": "Fit (s)"})
        st.caption("*At each model's F1-best validation threshold, for comparison only.")
    test = data["test"]
    with tabs[1], st.container(border=True):
        prec, rec, _ = precision_recall_curve(test["y"], test["prob"])
        fig = go.Figure(go.Scatter(x=rec, y=prec, mode="lines", line=dict(color=BRASS, width=2.5), name="Model",
                                   fill="tozeroy", fillcolor="rgba(217,164,65,0.08)"))
        fig.add_hline(y=base, line_dash="dot", line_color=MUTED,
                      annotation=dict(text=f"no-skill {base:.4f}", font=dict(family=MONO, size=11, color=MUTED)))
        fig.add_scatter(x=[t["recall"]], y=[t["precision"]], mode="markers", marker=dict(color=BRICK, size=11),
                        name="Chosen threshold")
        fig.update_xaxes(title="Recall", range=[0, 1.02]); fig.update_yaxes(title="Precision", range=[0, 1.05])
        st.plotly_chart(style(fig, 360, legend=True), width="stretch", config={"displayModeBar": False})
    with tabs[2], st.container(border=True):
        cm = confusion_matrix(test["y"], test["prob"] >= m["threshold"]["value"], labels=[0, 1])
        labels = [["True negative", "False positive"], ["False negative", "True positive"]]
        text = [[f"{labels[i][j]}<br><b>{cm[i, j]:,}</b>" for j in range(2)] for i in range(2)]
        fig = go.Figure(go.Heatmap(z=np.log1p(cm), x=["Predicted clear", "Predicted fraud"],
                                   y=["Actual legitimate", "Actual fraud"], text=text, texttemplate="%{text}",
                                   textfont=dict(family=FONT, size=14, color=TEXT), showscale=False, xgap=3, ygap=3,
                                   colorscale=[[0, PANEL2], [0.6, "#6B4A2A"], [1, BRASS]], hoverinfo="skip"))
        fig.update_yaxes(autorange="reversed", showgrid=False); fig.update_xaxes(showgrid=False)
        st.plotly_chart(style(fig, 330), width="stretch", config={"displayModeBar": False})
    with tabs[3]:
        threshold_tab(data)


def threshold_tab(data: dict) -> None:
    m, val = data["metrics"], data["val"]
    days = m["dataset"]["days_covered"] * len(val) / m["dataset"]["n_rows"]
    with st.container(border=True):
        title("Missed fraud vs analyst workload", "validation set · change the assumptions and the threshold")
        a = st.columns(3)
        cost_review = a[0].number_input("Cost per alert reviewed (EUR)", 0.0, 100.0, float(C.COST_PER_REVIEW), 0.5)
        capacity = a[1].number_input("Analyst capacity (alerts per day)", 10, 100_000, int(C.DAILY_REVIEW_CAPACITY), 50)
        thr = a[2].slider("Alert threshold", 0.001, 0.99, float(m["threshold"]["value"]), 0.001, format="%.3f")
        row = cost_row(val["y"], val["prob"], val["Amount"], thr, days, cost_per_review=cost_review, capacity=capacity)
        baseline = no_model_cost_per_day(val["y"], val["Amount"], days)
        k = st.columns(4)
        kpi(k[0], "Alerts per day", f"{row['alerts_per_day']:,.0f}",
            "within capacity" if row["within_capacity"] else "over capacity",
            SAGE if row["within_capacity"] else BRICK, bar=row["alerts_per_day"] / capacity)
        kpi(k[1], "Fraud caught", f"{row['recall']:.1%}", f"{row['tp']} caught · {row['fn']} missed", SAGE,
            bar=row["recall"])
        kpi(k[2], "Alerts that are fraud", f"{row['precision']:.1%}", f"{row['fp']} false alarms", SAND,
            bar=row["precision"])
        kpi(k[3], "Expected cost per day", f"€{row['total_cost_per_day']:,.0f}",
            f"€{baseline - row['total_cost_per_day']:,.0f} below no model", BRICK,
            bar=row["total_cost_per_day"] / max(baseline, 1e-9))
        curve = cost_curve(val["y"], val["prob"], val["Amount"], days, cost_review, capacity)
        fig = go.Figure()
        fig.add_scatter(x=curve["threshold"], y=curve["total_cost_per_day"], name="Total cost / day",
                        line=dict(color=BRASS, width=2.5))
        fig.add_scatter(x=curve["threshold"], y=curve["fraud_loss_per_day"], name="Missed-fraud loss",
                        line=dict(color=BRICK, width=1.5, dash="dot"))
        fig.add_scatter(x=curve["threshold"], y=curve["review_cost_per_day"], name="Review cost",
                        line=dict(color=SAGE, width=1.5, dash="dot"))
        over = curve.loc[~curve["within_capacity"], "threshold"]
        if len(over):
            fig.add_vrect(x0=float(THRESHOLD_GRID.min()), x1=float(over.max()), fillcolor=BRICK, opacity=0.07, line_width=0,
                          annotation=dict(text="over capacity", font=dict(color=BRICK, size=11, family=MONO)))
        fig.add_vline(x=thr, line_color=TEXT, line_dash="dash")
        fig.update_xaxes(type="log", title="Alert threshold (log scale)",
                         range=[np.log10(THRESHOLD_GRID.min()), 0])
        fig.update_yaxes(title="EUR per day")
        st.plotly_chart(style(fig, 320, legend=True), width="stretch", config={"displayModeBar": False})
        st.caption(f"Assumptions: a missed fraud costs its amount; each alert costs the review cost above. No model "
                   f"(every fraud lost): €{baseline:,.0f}/day. Threshold chosen in training: {m['threshold']['value']:.4f}.")


# ================================================================== MONITORING
def monitoring() -> None:
    header("Monitoring", "Simulated drift across a static two-day dataset", pills)
    data = load_results()
    if data is None:
        st.warning("No results yet. Run `make train`.")
        return
    note("Simulated: the test set is cut into time windows and each is compared with the training data. "
         "No live traffic is monitored. With two days of data, normal day/night patterns and real drift cannot be "
         "fully separated; a real system would compare the same hours on earlier days.")
    d = data["drift"]
    c = st.columns(3)
    kpi(c[0], "Windows checked", f"{len(d)}", f"{int(d['n'].sum()):,} test transactions in time order", SAND)
    kpi(c[1], "Data-drift flags", f"{int(d['drift_flag'].sum())}", f"feature PSI > {C.PSI_THRESHOLD} (Time excluded)",
        BRASS)
    kpi(c[2], "Performance flags", f"{int(d['performance_flag'].sum())}",
        f"PR-AUC drop > {C.PRAUC_DROP_TOLERANCE}, only with ≥ {C.MIN_WINDOW_FRAUDS} frauds", BRICK)
    st.write("")
    a, b = st.columns(2, gap="medium")
    with a, st.container(border=True):
        title("Largest feature shift per window", "population stability index vs training data")
        fig = go.Figure(go.Bar(x=d["window"], y=d["max_psi"], text=d["max_psi_feature"], textposition="outside",
                               marker_color=[BRICK if f else SAND for f in d["drift_flag"]],
                               textfont=dict(family=MONO, size=11, color=MUTED)))
        fig.add_hline(y=C.PSI_THRESHOLD, line_dash="dot", line_color=TEXT,
                      annotation=dict(text=f"PSI {C.PSI_THRESHOLD}", font=dict(family=MONO, size=11, color=TEXT)))
        fig.update_xaxes(title="Window (time order)", dtick=1)
        st.plotly_chart(style(fig, 300), width="stretch", config={"displayModeBar": False})
    with b, st.container(border=True):
        title("PR-AUC per window", "hollow markers: too few frauds for the check")
        enough = d.get("enough_frauds_for_pr_auc", pd.Series([True] * len(d)))
        fig = go.Figure(go.Scatter(
            x=d["window"], y=d["pr_auc"], mode="lines+markers", line=dict(color=BRASS, width=2),
            marker=dict(size=11, color=[BRASS if e else BG for e in enough], line=dict(color=BRASS, width=2)),
            customdata=d["n_fraud"], hovertemplate="window %{x}<br>PR-AUC %{y:.3f}<br>%{customdata} frauds<extra></extra>"))
        fig.update_xaxes(title="Window (time order)", dtick=1)
        fig.update_yaxes(range=[0, 1.05])
        st.plotly_chart(style(fig, 300), width="stretch", config={"displayModeBar": False})
    with st.container(border=True):
        title("Window detail")
        cols = [col for col in ["window", "hours_covered", "n", "n_fraud", "max_psi", "max_psi_feature",
                                "score_ks_stat", "pr_auc", "drift_flag", "performance_flag", "retrain_trigger"]
                if col in d.columns]
        st.dataframe(d[cols].round(3), width="stretch", hide_index=True)


{"Overview": overview, "Explainability": explainability, "Model performance": model_performance,
 "Monitoring": monitoring}[page]()
