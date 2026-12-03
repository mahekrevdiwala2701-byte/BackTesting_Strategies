"""📊 Mutual Funds page for Nippon India Large Cap, top to bottom:
  1. Information ratio: read straight from the Google Sheet IR_SHEET_ID (tab "Nippon_large_cap", column K)
  2. Sharpe ratio of the fund only (NAV from MF_NAV_History, ONLY_FUND below)
  3. Recovery phase of the Information ratio: IR drops below a level → lowest point → back above

Where the data comes from:
  Google Sheet "MF_NAV_History" (Drive folder BackTesting): one tab per fund
      Date | NAV - Regular Growth | NAV - Direct Growth
  plus an "Index" tab with each fund's name, category and AMFI scheme codes.
  History = AMFI's daily NAV files (from 3-Apr-2006); the sheet's Apps Script adds each new day at ~6 AM IST
  from api.mfapi.in. The sheet must be shared as "Anyone with the link → Viewer".
  The last good download is kept on disk and used if Google Sheets can't be reached.
"""
import csv
import html
import io
import os
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
import streamlit as st

import plotly.graph_objects as go

from src.ui import (panel, hero, note, section, kpi_row, chart, sidebar_nav, PLOT_LAYOUT,
                    BAD, AMBER, VIOLET, EMERALD, INDIGO, TEAL)
from src.everyday_portfolio_page import sharpe_at, week_dates_back
from src.ui import hex_rgba, GOOD, FAINT
from src.data_loader import parse_dates
from src.mf_recovery import clean_nav, as_years_months
from src.period_picker import LAST_DATE          # 15-10-2026: last date shown anywhere in the app
from src.period_picker import DEFAULT_START      # 01-01-2018: default From date on every page

MF_SHEET_ID = "1kTBWCUK0Sk4qESVATUitjr6KAgN0V3tnbprGl0KtK-g"          # MF_NAV_History
MF_SHEET_LINK = f"https://docs.google.com/spreadsheets/d/{MF_SHEET_ID}/edit"
INDEX_GID = 737861081
# tab name -> gid (tab ids in the MF_NAV_History sheet)
FUND_TABS = {
    "LC - Mirae Asset": 1215407722, "LC - SBI": 1603216962, "LC - Invesco India": 1875256281,
    "LC - Nippon India": 885908979, "LC - ICICI Prudential": 895240370, "LC - Canara Robeco": 1088794199,
    "MC - Kotak": 1586544532, "MC - Invesco India": 137465654, "MC - HDFC": 895093236,
    "MC - Edelweiss": 920137933, "MC - Tata": 1934635721, "MC - Axis": 749543225,
    "SC - Nippon India": 1422255950, "SC - SBI": 1915893857, "SC - Axis": 930035628,
    "SC - HDFC": 2135183426, "SC - HSBC": 1414816242, "SC - Kotak": 2019375923,
}
# The page shows only this one fund. Use any tab name from FUND_TABS above.
ONLY_FUND = "LC - Nippon India"
GROUP_OF_PREFIX = {"LC": "Large Cap", "MC": "Mid Cap", "SC": "Small Cap"}
CACHE_FILE = os.path.join(tempfile.gettempdir(), "multi_asset_lab_sheets", f"mf_nav_{ONLY_FUND.replace(' ', '')}.pkl")



# ---------------------------------------------------------
# Loading
# ---------------------------------------------------------
def _csv_text(gid: int, sheet_id: str = MF_SHEET_ID) -> str:
    url = f"https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv&gid={gid}"
    r = requests.get(url, timeout=(6, 60), headers={"User-Agent": "Mozilla/5.0"})
    if r.status_code in (401, 403) or "text/html" in r.headers.get("Content-Type", ""):
        raise ValueError(f"Google returned a sign-in page (HTTP {r.status_code}) instead of the CSV: "
                         "Share → General access → 'Anyone with the link' → Viewer")
    r.raise_for_status()
    return r.text


def _csv(gid: int) -> pd.DataFrame:
    return pd.read_csv(io.StringIO(_csv_text(gid)), header=None, dtype=str)


def _ragged_csv(text: str) -> pd.DataFrame:
    """CSV whose rows have different lengths (e.g. the IR columns only start after the first year)."""
    rows = list(csv.reader(io.StringIO(text)))
    width = max((len(r) for r in rows), default=0)
    return pd.DataFrame([r + [""] * (width - len(r)) for r in rows], dtype=str)


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(",", "").str.strip(), errors="coerce")


def _index_info(raw: pd.DataFrame) -> dict:
    """{tab: (fund name, group, current regular code)} from the Index tab (header row has 'Tab')."""
    hdr = raw.index[raw.iloc[:, 0].astype(str).str.strip() == "Tab"]
    if not len(hdr):
        return {}
    t = raw.iloc[hdr[0] + 1:].copy()
    t.columns = [str(c).strip() for c in raw.iloc[hdr[0]]]
    out = {}
    for _, r in t.iterrows():
        tab = str(r.get("Tab", "")).strip()
        if tab in FUND_TABS:
            name = re.sub(r"\s*\(.*?\)", "", str(r.get("Fund", tab))).strip()
            codes = re.findall(r"\d+", str(r.get("AMFI code - Regular", "")))
            out[tab] = (name, str(r.get("Category", "")).strip(), int(codes[-1]) if codes else 0)
    return out


def _fund_frame(tab: str, raw: pd.DataFrame, info: dict) -> pd.DataFrame:
    body = raw.iloc[1:]
    df = pd.DataFrame({"Date": parse_dates(body.iloc[:, 0]),
                       "NAV_Regular": _num(body.iloc[:, 1]),
                       "NAV_Direct": _num(body.iloc[:, 2]) if body.shape[1] > 2 else np.nan})
    df = df.dropna(subset=["Date"])
    name, group, code = info.get(tab, (None, None, 0))
    prefix = tab.split(" - ")[0]
    df["Fund"] = name or tab.split(" - ", 1)[-1] + " " + GROUP_OF_PREFIX.get(prefix, "")
    df["Group"] = group or GROUP_OF_PREFIX.get(prefix, "Other")
    df["Code"] = code
    return df


@st.cache_data(show_spinner="Loading mutual fund NAVs from Google Sheets...", ttl=3600)
def load_mf_history():
    """ONLY_FUND, both plans. Returns (df, source, error).
    df columns: Date, Fund, Group, Code, NAV_Regular, NAV_Direct."""
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            idx_f = pool.submit(_csv, INDEX_GID)
            tab_f = {ONLY_FUND: pool.submit(_csv, FUND_TABS[ONLY_FUND])}
            info = _index_info(idx_f.result())
            frames = [_fund_frame(tab, f.result(), info) for tab, f in tab_f.items()]
        df = pd.concat(frames, ignore_index=True)
        if df.empty:
            raise ValueError("the fund tabs are empty")
        try:
            os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
            df.to_pickle(CACHE_FILE)
        except OSError:
            pass
        return df, "live", None
    except Exception as e:                                   # noqa: BLE001  (shown to the user)
        err = str(e)[:160]
    try:
        return pd.read_pickle(CACHE_FILE), "saved", err
    except Exception:                                        # noqa: BLE001
        return pd.DataFrame(columns=["Date", "Fund", "Group", "Code", "NAV_Regular", "NAV_Direct"]), "none", err



# ---------------------------------------------------------
# 1) Information ratio, read straight from the Google Sheet (tab "Nippon_large_cap")
#    The numbers are NOT recalculated here: the app shows exactly what the sheet's formulas give.
#      A Date | B NAV - Regular Growth | C NIFTY 50 Close | D, E daily log growth | F D − E
#      G Tracking error | H fund 1Y return | I Nifty 1Y return | J (H − I) × 100 | K Info. ratio = J ÷ G × 100
# ---------------------------------------------------------
IR_SHEET_ID = "1X_8WaVrsIwpvTjc3InwoOjKt92u8FDFy4kznW_KfNtI"
IR_SHEET_GID = 0
IR_SHEET_LINK = f"https://docs.google.com/spreadsheets/d/{IR_SHEET_ID}/edit?gid={IR_SHEET_GID}"
IR_BACKUP_CSV = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "nippon_lc_ir.csv")
IR_CACHE_FILE = os.path.join(tempfile.gettempdir(), "multi_asset_lab_sheets", "nippon_lc_ir.pkl")
IR_COLS = ["NAV", "Nifty", "Fund 1Y Return (%)", "Nifty 1Y Return (%)", "Excess 1Y Return (%)", "Tracking error",
           "Information ratio"]


def _ir_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Sheet columns by position (the IR columns have no header in row 1)."""
    if raw.shape[1] < 11:
        raise ValueError("the IR sheet has fewer than 11 columns (needs A…K)")
    df = pd.DataFrame({"Date": parse_dates(raw.iloc[:, 0]),
                       "NAV": _num(raw.iloc[:, 1]),
                       "Nifty": _num(raw.iloc[:, 2]),
                       "Fund 1Y Return (%)": _num(raw.iloc[:, 7]) * 100,
                       "Nifty 1Y Return (%)": _num(raw.iloc[:, 8]) * 100,
                       "Excess 1Y Return (%)": _num(raw.iloc[:, 9]),
                       "Tracking error": _num(raw.iloc[:, 6]),
                       "Information ratio": _num(raw.iloc[:, 10])})
    df = df.dropna(subset=["Date", "Information ratio"])
    df = df.drop_duplicates("Date", keep="last").set_index("Date").sort_index()
    if df.empty:
        raise ValueError("no Information ratio values in column K")
    return df


@st.cache_data(show_spinner="Loading the Information ratio from Google Sheets...", ttl=3600)
def _ir_live() -> pd.DataFrame:
    """Live download. Only a SUCCESS is cached (an exception is never cached, so a failed try is retried
    on the next page load instead of being remembered for an hour)."""
    return _ir_frame(_ragged_csv(_csv_text(IR_SHEET_GID, IR_SHEET_ID)))


def load_ir_sheet():
    """Returns (df indexed by Date with IR_COLS, source, error). source = live / saved / backup / none."""
    try:
        df = _ir_live()
        try:
            os.makedirs(os.path.dirname(IR_CACHE_FILE), exist_ok=True)
            df.to_pickle(IR_CACHE_FILE)
        except OSError:
            pass
        return df, "live", None
    except Exception as e:                                   # noqa: BLE001  (shown to the user)
        err = str(e)[:160]
    try:
        return pd.read_pickle(IR_CACHE_FILE), "saved", err
    except Exception:                                        # noqa: BLE001
        pass
    try:
        with open(IR_BACKUP_CSV, encoding="utf-8-sig") as f:
            return _ir_frame(_ragged_csv(f.read())), "backup", err
    except Exception:                                        # noqa: BLE001
        return pd.DataFrame(columns=IR_COLS), "none", err


def _line_chart(main: str, m: pd.DataFrame, metric: str, title: str, color: str, key: str,
                hover_cols: tuple, hover_names: tuple, hover_fmt: tuple = ("+.2f", ".2f"),
                hover_units: tuple = ("%", "%")):
    """Green fill above 0, red below, dashed average, range slider underneath."""
    m = m.dropna(subset=[metric]).sort_index()
    xs, y = m.index.strftime("%Y-%m-%d"), m[metric].round(3)
    fig = go.Figure()
    for vals, fill in ((y.clip(lower=0), hex_rgba(GOOD, 0.22)), (y.clip(upper=0), hex_rgba(BAD, 0.25))):
        fig.add_trace(go.Scatter(x=xs, y=vals, mode="lines", line=dict(width=0), fill="tozeroy",
                                 fillcolor=fill, hoverinfo="skip", showlegend=False))
    c1, c2 = hover_cols
    n1, n2 = hover_names
    f1, f2 = hover_fmt
    u1, u2 = hover_units
    fig.add_trace(go.Scatter(
        x=xs, y=y, mode="lines", name=f"{main[:28]} {metric}", line=dict(color=color, width=1.8),
        customdata=np.stack([m.index.strftime("%d-%m-%Y"), m[c1].round(2), m[c2].round(2)], axis=1),
        hovertemplate="%{customdata[0]}<br>" + n1 + " %{customdata[1]:" + f1 + "}" + u1 + " · " + n2
                      + " %{customdata[2]:" + f2 + "}" + u2 + "<br><b>" + metric + " %{y:.2f}</b><extra>"
                      + main[:30] + "</extra>"))
    fig.add_hline(y=0, line_color=FAINT, line_dash="dot")
    fig.add_hline(y=y.mean(), line_color=VIOLET, line_dash="dash", annotation_text=f"average {y.mean():.2f}",
                  annotation_position="top left", annotation_font=dict(color=VIOLET, size=11))
    fig.update_layout(**PLOT_LAYOUT, height=430, hovermode="x unified", title=title, showlegend=False,
                      yaxis=dict(title=metric), xaxis=dict(rangeslider=dict(visible=True, thickness=0.05)))
    with panel():
        chart(fig, key=key)


def render_ir_sheet(ir_all: pd.DataFrame, source: str, err, fund: str, d_from, d_to):
    """Information ratio section (first on the page): ONLY the "Info. ratio" column (K) of the sheet,
    exactly as the sheet shows it. Returns the IR rows inside the dates picked."""
    section("Information ratio", "The “Info. ratio” column of the Nippon_large_cap Google Sheet", "🎯", VIOLET)
    if ir_all.empty:
        note(f"Couldn't load the <a href='{IR_SHEET_LINK}' target='_blank'>Information ratio sheet</a> "
             f"({html.escape(str(err))}).", BAD, "⛔")
        return ir_all
    if source in ("saved", "backup"):
        note(f"The IR sheet couldn't be reached ({html.escape(str(err))}); showing the "
             f"{'last copy downloaded' if source == 'saved' else 'backup file nippon_lc_ir.csv'}.", AMBER, "⚠️")
    # Full history from the sheet, exactly like the sheet's own chart (the page's date filter is NOT applied here)
    v = ir_all["Information ratio"].dropna().sort_index()
    fig = go.Figure(go.Scatter(x=v.index, y=v, mode="lines", name="Info. ratio",
                               line=dict(color="#4285F4", width=1.6),
                               hovertemplate="%{x|%d-%m-%Y}<br><b>Info. ratio %{y:.8f}</b><extra></extra>"))
    fig.add_hline(y=0, line_color="#000000", line_width=1)
    fig.update_layout(**PLOT_LAYOUT)
    fig.update_layout(height=460, showlegend=False, hovermode="x unified",
                      title=f"{fund}: Info. ratio ({v.index[0]:%d %b %Y} – {v.index[-1]:%d %b %Y})",
                      plot_bgcolor="#FFFFFF",
                      yaxis=dict(title="Info. ratio", showgrid=True, gridcolor="#D9D9D9", zeroline=False,
                                 dtick=100),
                      xaxis=dict(showgrid=False, rangeslider=dict(visible=True, thickness=0.05)))
    with panel():
        chart(fig, key="mf_ir_sheet_line")
    st.caption("Full history of the sheet's “Info. ratio” column, same as the chart in the sheet. "
               "Drag the slider under the chart to zoom.")

    table = pd.DataFrame({"Date": v.index.date, "Info. ratio": v.to_numpy()})
    with panel():
        st.dataframe(table, hide_index=True, width="stretch", height=420,
                     column_config={"Date": st.column_config.DateColumn(format="DD-MM-YYYY"),
                                    "Info. ratio": st.column_config.NumberColumn(format="%.8f")})
    st.download_button("⬇️  Download Info. ratio (CSV)", table.to_csv(index=False).encode("utf-8-sig"),
                       file_name="nippon_lc_info_ratio.csv", mime="text/csv", key="mf_ir_dl")
    # the recovery section below uses the same full history (no date filter)
    ir = ir_all.sort_index()
    return ir


# ---------------------------------------------------------
# 2) Weekly Sharpe ratio of the fund only: SAME logic as the index Sharpe ratio on the Main Dashboard
#   Sharpe = (rolling 1-year return − risk-free) ÷ 52-week annualised log σ, shown every week
#   (src.everyday_portfolio_page.sharpe_at; full history is used for each 1-year look-back)
# ---------------------------------------------------------
CATEGORIES = ["Large Cap", "Mid Cap", "Small Cap"]          # still imported by investment / mf_recovery pages
CAT_COLORS = {"Large Cap": INDIGO, "Mid Cap": "#EA580C", "Small Cap": TEAL}


@st.cache_data(show_spinner="Calculating the weekly Sharpe ratio...", max_entries=16)
def fund_sharpe_weekly(nav: pd.Series, d_from, d_to, rf: float) -> pd.DataFrame:
    """Sharpe of the fund at: last date, 1 week before, 2 weeks before … back to d_from."""
    nav = clean_nav(nav)
    weeks = week_dates_back(min(nav.index[-1], pd.Timestamp(d_to)), max(pd.Timestamp(d_from), nav.index[0]))
    return sharpe_at(nav, weeks, rf).dropna(how="all").sort_index()


def render_sharpe(nav_all: pd.DataFrame, fund: str, d_from, d_to):
    section(f"Sharpe ratio · {fund}",
            "(Rolling 1-year return − risk-free) ÷ 52-week annualised log σ, shown every week", "⚖️", GOOD)
    c1, c2 = st.columns([1, 2], vertical_alignment="bottom")
    plan = c1.segmented_control("Plan", ["Regular", "Direct"], default="Regular", key="mf_plan") or "Regular"
    rf = c2.number_input("Risk-free rate (% a year)", min_value=0.0, max_value=20.0, value=0.0, step=0.25,
                         format="%.2f", key="mf_rf")
    nav = nav_all.set_index("Date")["NAV_Regular" if plan == "Regular" else "NAV_Direct"].dropna()
    if len(nav) < 300:
        note(f"The {plan} plan doesn't have enough NAV history.", AMBER, "⏳")
        return
    m = fund_sharpe_weekly(nav, d_from, d_to, rf)
    sh = m["Sharpe"].dropna() if len(m) else pd.Series(dtype=float)
    if sh.empty:
        note("Not enough history yet: the Sharpe ratio needs 1 year of returns and 52 weeks of prices "
             "before each date.", AMBER, "⏳")
        return
    kpi_row([
        dict(label="Sharpe now", value=f"{sh.iloc[-1]:.2f}", delta=f"week of {sh.index[-1]:%d %b %Y}",
             tone="good" if sh.iloc[-1] > 0 else "bad", icon="⚖️", accent=EMERALD),
        dict(label="Average Sharpe", value=f"{sh.mean():.2f}", tone="good" if sh.mean() > 0 else "bad",
             icon="📊", accent=INDIGO),
        dict(label="Weeks above 0", value=f"{(sh > 0).mean() * 100:.0f}%", delta=f"{len(sh)} weeks",
             icon="🟩", accent=TEAL),
        dict(label="Highest / lowest", value=f"{sh.max():.2f} / {sh.min():.2f}", icon="↕️", accent=VIOLET),
    ])
    _line_chart(fund, m, "Sharpe", f"{fund}: Sharpe ratio every week ({plan} plan, risk-free {rf:.2f}%)",
                "#0F1B3D", "mf_sh_line", ("Rolling 1Y Return (%)", "Annualised σ (%)"), ("Rp", "σ"))
    st.caption("Green = Sharpe above 0, red = below 0. Drag the slider under the chart to zoom.")

    show = m.dropna(how="all").iloc[::-1].copy()
    show.insert(0, "Date", show.index.strftime("%d-%m-%Y"))
    fmt = {"Rolling 1Y Return (%)": "{:+.2f}%", "Annualised σ (%)": "{:.2f}%", "Sharpe": "{:.2f}"}
    with st.expander("📋 Weekly Sharpe table", expanded=False):
        st.dataframe(show.style.format(fmt, na_rep="—"), width="stretch", hide_index=True, height=400)
    export = m.round(4).copy()
    export.index = export.index.strftime("%Y-%m-%d")
    export.index.name = "Date"
    st.download_button("⬇️  Download weekly Sharpe table (CSV)", export.to_csv().encode("utf-8-sig"),
                       file_name=f"weekly_sharpe_{re.sub(r'[^A-Za-z0-9]+', '_', fund)}_{plan.lower()}.csv",
                       mime="text/csv", key="mf_sh_dl")


# ---------------------------------------------------------
# 3) Recovery phase of the Information ratio (from the sheet values):
#    IR drops below a level (0 by default) → its lowest point → the first day back at/above the level
# ---------------------------------------------------------
_FALL_C, _RISE_C = "#DC2626", "#16A34A"
_BUY_C, _SELL_C = "#059669", "#B91C1C"


def ir_dips(v: pd.Series, level: float = 0.0) -> pd.DataFrame:
    """One row per stretch of days with IR below `level`, oldest first. Durations in calendar days."""
    s = v.dropna().sort_index()
    cols = ["Below from", "Lowest on", "Lowest IR", "Back on", "Days below", "Days falling", "Days to recover",
            "Recovered"]
    below = (s < level).to_numpy()
    rows, i, n = [], 0, len(s)
    while i < n:
        if not below[i]:
            i += 1
            continue
        start = i
        while i < n and below[i]:
            i += 1
        bot = start + int(s.iloc[start:i].to_numpy().argmin())
        ok = i < n
        end = s.index[i] if ok else s.index[-1]
        rows.append({"Below from": s.index[start], "Lowest on": s.index[bot], "Lowest IR": s.iloc[bot],
                     "Back on": s.index[i] if ok else pd.NaT,
                     "Days below": int((end - s.index[start]).days),
                     "Days falling": int((s.index[bot] - s.index[start]).days),
                     "Days to recover": int((end - s.index[bot]).days),
                     "Recovered": ok})
    return pd.DataFrame(rows, columns=cols)


def _span(days, ok=True) -> str:
    return as_years_months(days) + ("" if ok else " (not back yet)")


def render_ir_recovery(ir: pd.DataFrame, fund: str):
    section("Recovery phase (Information ratio)",
            "Full history of the sheet’s Info. ratio: when it drops below a level, how long until it climbs back?", "⛰️", TEAL)
    if ir.empty:
        note("No Information ratio values in these dates.", AMBER, "⏳")
        return
    c1, c2 = st.columns([1, 1], vertical_alignment="bottom")
    level = c1.number_input("Recovery level (IR)", min_value=-200.0, max_value=200.0, value=0.0, step=5.0,
                            format="%.2f", key="mf_ir_rec_level",
                            help="0 = the fund did worse than Nifty 50 over the past year while below it.")
    min_days = c2.number_input("Ignore dips shorter than (days)", min_value=0, max_value=365, value=0, step=5,
                               key="mf_ir_rec_min",
                               help="Daily values flick across the level often; raise this to keep only real dips.")
    v = ir["Information ratio"].dropna().sort_index()
    d = ir_dips(v, level)
    d = d[d["Days below"] >= min_days].reset_index(drop=True)
    if d.empty:
        note(f"The Information ratio never stayed below {level:.2f} for {min_days}+ days in these dates.",
             GOOD, "✅")
        return
    worst = d.loc[d["Lowest IR"].idxmin()]
    longest = d.loc[d["Days below"].idxmax()]
    rec = d[d["Recovered"]]
    now_below = bool(v.iloc[-1] < level)
    kpi_row([
        dict(label="Times it fell below", value=f"{len(d)}", delta=f"level {level:.2f}", icon="🔁", accent=INDIGO),
        dict(label="Lowest IR", value=f"{worst['Lowest IR']:.2f}", delta=f"{worst['Lowest on']:%d %b %Y}",
             tone="bad", icon="📉", accent=BAD),
        dict(label="Longest time below", value=_span(longest["Days below"], longest["Recovered"]),
             delta=f"from {longest['Below from']:%d %b %Y}", tone="bad", icon="⏳", accent=AMBER),
        dict(label="Average recovery", value=_span(rec["Days to recover"].mean()) if len(rec) else "—",
             delta="lowest point → back above level", icon="⏱️", accent=TEAL),
        dict(label="Right now", value="below" if now_below else "above", tone="bad" if now_below else "good",
             delta=f"IR {v.iloc[-1]:.2f}", icon="📍", accent=EMERALD),
    ])

    # chart: IR line, red = falling to its lowest point, green = climbing back above the level
    fig = go.Figure(go.Scatter(x=v.index, y=v.round(3), mode="lines", line=dict(color="#0F1B3D", width=1.6),
                               name="IR", hovertemplate="%{x|%d %b %Y}<br>IR %{y:.2f}<extra></extra>"))
    for _, r in d.iterrows():
        end = r["Back on"] if r["Recovered"] else v.index[-1]
        fig.add_vrect(x0=r["Below from"], x1=r["Lowest on"], fillcolor=hex_rgba(_FALL_C, 0.15), line_width=0)
        fig.add_vrect(x0=r["Lowest on"], x1=end, fillcolor=hex_rgba(_RISE_C, 0.14), line_width=0)
    fig.add_trace(go.Scatter(x=d["Lowest on"], y=d["Lowest IR"], mode="markers", showlegend=False,
                             marker=dict(color=_FALL_C, size=7),
                             customdata=[_span(w, ok) for w, ok in zip(d["Days to recover"], d["Recovered"])],
                             hovertemplate="Lowest %{y:.2f}<br>recovered in %{customdata}<extra></extra>"))
    fig.add_hline(y=level, line_color=VIOLET, line_dash="dash", annotation_text=f"level {level:.2f}",
                  annotation_position="top left", annotation_font=dict(color=VIOLET, size=11))
    fig.update_layout(**PLOT_LAYOUT, height=420, showlegend=False, hovermode="x unified",
                      title=f"{fund}: Information ratio recovery", yaxis=dict(title="Information ratio"),
                      xaxis=dict(rangeslider=dict(visible=True, thickness=0.05)))
    with panel():
        chart(fig, key="mf_ir_rec_chart")
    st.caption(f"🟥 Red = IR falling below {level:.2f} down to its lowest point. "
               f"🟩 Green = climbing back to {level:.2f}. Red dot = lowest IR of each dip.")

    # bar chart: how long each dip lasted
    lab = [f"{r['Below from']:%d %b %Y}" for _, r in d.iterrows()]
    bars = go.Figure()
    bars.add_trace(go.Bar(x=lab, y=d["Days falling"], name="Falling (days)", marker_color=hex_rgba(_FALL_C, 0.75)))
    bars.add_trace(go.Bar(x=lab, y=d["Days to recover"], name="Recovering (days)",
                          marker_color=[hex_rgba(_RISE_C, 0.8) if ok else hex_rgba(AMBER, 0.8)
                                        for ok in d["Recovered"]],
                          text=[_span(w, ok) for w, ok in zip(d["Days below"], d["Recovered"])],
                          textposition="outside", cliponaxis=False))
    bars.update_layout(**PLOT_LAYOUT, barmode="stack", height=320, yaxis=dict(title="Days below the level"),
                       xaxis=dict(type="category"), legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                       margin=dict(l=12, r=12, t=40, b=12))
    with panel():
        chart(bars, key="mf_ir_rec_bars")
    st.caption("Each bar = one dip, named by the day it started. Total height = days below the level; "
               "green part = days from the lowest point back to the level (amber = not back yet).")

    view = pd.DataFrame({
        "Below from": d["Below from"].dt.date, "Lowest on": d["Lowest on"].dt.date, "Lowest IR": d["Lowest IR"],
        "Back above on": [x.date() if ok else None for x, ok in zip(d["Back on"], d["Recovered"])],
        "Time below": [_span(w, ok) for w, ok in zip(d["Days below"], d["Recovered"])],
        "Falling (below → lowest)": [_span(w) for w in d["Days falling"]],
        "Recovery (lowest → back)": [_span(w, ok) for w, ok in zip(d["Days to recover"], d["Recovered"])],
    }).iloc[::-1]
    with panel():
        st.dataframe(view.style.format({"Lowest IR": "{:.2f}"}, na_rep="not yet"), hide_index=True,
                     width="stretch",
                     column_config={c: st.column_config.DateColumn(format="DD-MM-YYYY")
                                    for c in ("Below from", "Lowest on", "Back above on")})
    st.download_button("⬇️  Download (CSV)", view.to_csv(index=False).encode("utf-8-sig"),
                       file_name="nippon_lc_ir_recovery.csv", key="mf_ir_rec_dl")


# ---------------------------------------------------------
# 4) BUY / SELL signals at the mean ± σ limits, and a PROOF test: were they right?
#
#    The signal (can be followed live, nothing from the future is used):
#      BUY  = the day the IR drops BELOW the lower limit   mean − 1.3σ  (SIGNAL_SD)
#      SELL = the day the IR rises ABOVE the upper limit   mean + 1.3σ
#      One signal per dip / peak: after a BUY, the next BUY needs the IR to get back above the mean first
#      (and the same for SELL, below the mean). "Confirmed" mode waits for the IR to come back inside the limit.
#    Limits "Only data known on that day" (walk-forward) = mean / σ of the IR from the start up to that day
#      (needs 2 years first), so each signal uses exactly what you would have known then.
#      "Full history (as in the sheet)" = the sheet's one mean / σ for every day (uses future data in the past).
#
#    The proof:
#      a BUY is RIGHT if, N months later, the fund's NAV is higher (or: the fund beat Nifty 50);
#      a SELL is RIGHT if, N months later, the NAV is lower (or: the fund did worse than Nifty 50).
#      Compared with ALL days: if the signals were no better than picking days at random, the system has no edge.
#      Random-days test: pick the same number of random days 5,000 times; how often do they do as well?
# ---------------------------------------------------------
LIMIT_MODES = ["Only data known on that day", "Full history (as in the sheet)"]
SIGNAL_SD = 1.3                                            # BUY below mean − 1.3σ, SELL above mean + 1.3σ
SIGNAL_DAYS = ["Crosses the limit", "Confirmed (back inside)"]
HORIZONS = {"3 months": 3, "6 months": 6, "1 year": 12, "2 years": 24}
RIGHT_MODES = ["NAV moved the right way", "Fund vs Nifty 50 moved the right way"]
WALK_MIN_DAYS = 504                                        # 2 years of IR before the first walk-forward limit


def ir_limits(v: pd.Series, mode: str) -> tuple:
    """(mean, σ) series for every day."""
    if mode == LIMIT_MODES[0]:
        return v.expanding(WALK_MIN_DAYS).mean(), v.expanding(WALK_MIN_DAYS).std()
    return pd.Series(v.mean(), index=v.index), pd.Series(v.std(), index=v.index)


def limit_signals(v: pd.Series, lo: pd.Series, hi: pd.Series, mid: pd.Series, confirmed: bool = False) -> list:
    """[(kind, position)] oldest first. One BUY per dip below lo, one SELL per peak above hi;
    re-armed when the IR gets back to the mean."""
    x, L, H, M = (np.asarray(a, dtype=float) for a in (v, lo, hi, mid))
    out, buy_ok, sell_ok, in_lo, in_hi = [], True, True, False, False
    for i in range(len(x)):
        if np.isnan(L[i]) or np.isnan(x[i]):
            continue
        if x[i] >= M[i]:
            buy_ok = True
        if x[i] <= M[i]:
            sell_ok = True
        if not confirmed:
            if buy_ok and x[i] < L[i]:
                out.append(("BUY", i))
                buy_ok = False
            if sell_ok and x[i] > H[i]:
                out.append(("SELL", i))
                sell_ok = False
        else:
            if x[i] < L[i]:
                in_lo = True
            elif in_lo:
                in_lo = False
                if buy_ok:
                    out.append(("BUY", i))
                    buy_ok = False
            if x[i] > H[i]:
                in_hi = True
            elif in_hi:
                in_hi = False
                if sell_ok:
                    out.append(("SELL", i))
                    sell_ok = False
    return out


def forward_return(s: pd.Series, dates, months: int) -> np.ndarray:
    """% change of s from each date to `months` later (last value on or before). NaN if not that far yet."""
    s = s.dropna().sort_index()
    dates = pd.DatetimeIndex(dates)
    ends = dates + pd.DateOffset(months=months)
    vals = s.to_numpy(dtype=float)
    pa = s.index.searchsorted(dates, side="right") - 1          # last value on or before each date
    pb = s.index.searchsorted(ends, side="right") - 1
    a = np.where(pa >= 0, vals[np.clip(pa, 0, None)], np.nan)
    b = np.where(pb >= 0, vals[np.clip(pb, 0, None)], np.nan)
    r = (b / a - 1) * 100
    r[ends > s.index[-1]] = np.nan
    return r


def random_days_test(pool: np.ndarray, value: float, n: int, higher_is_better: bool, tries: int = 5000) -> float:
    """% of `tries` random picks of n days from `pool` whose average is at least as good as `value`."""
    pool = pool[~np.isnan(pool)]
    if n == 0 or len(pool) < n or np.isnan(value):
        return np.nan
    means = np.random.default_rng(7).choice(pool, size=(tries, n), replace=True).mean(axis=1)
    return float(((means >= value) if higher_is_better else (means <= value)).mean() * 100)


def render_band_signals(ir: pd.DataFrame, fund: str):
    section("Buy / sell signals & proof",
            f"BUY when the IR drops below mean − {SIGNAL_SD:g}σ, SELL when it rises above mean + {SIGNAL_SD:g}σ; "
            "then check: was it right?", "🚦", INDIGO)
    v = ir["Information ratio"].dropna().sort_index()
    nav = (ir["NAV"] if "NAV" in ir else pd.Series(np.nan, index=v.index)).dropna()
    nifty = (ir["Nifty"] if "Nifty" in ir else pd.Series(np.nan, index=v.index)).dropna()
    if nav.empty:
        note("No NAV in the IR sheet (column B), so the signals can't be checked.", AMBER, "⚠️")
        return

    levels = [SIGNAL_SD]                                     # only the ±1.3σ limit is shown
    c3, c4 = st.columns(2, vertical_alignment="bottom")
    lim_mode = c3.selectbox("Mean & σ from", LIMIT_MODES, index=1, key="mf_sig_lim",
                            help="Only data known on that day = an honest test (walk-forward). "
                                 "Full history = the sheet's single mean / σ, which already knows the future.")
    sig_day = c4.selectbox("Signal on", SIGNAL_DAYS, index=0, key="mf_sig_day",
                           help="Crosses the limit = the first day past it. Confirmed = the first day the IR "
                                "comes back inside the limit (later, but the turn has started).")
    c5, c6, _ = st.columns([1, 1.4, 1.6], vertical_alignment="bottom")
    horizon = c5.selectbox("Check the result after", list(HORIZONS), index=2, key="mf_sig_h")
    right_mode = c6.selectbox("“Right” means", RIGHT_MODES, index=0, key="mf_sig_right",
                              help="NAV: BUY right if the NAV is higher N months later, SELL right if lower. "
                                   "Fund vs Nifty: BUY right if the fund beat Nifty 50 over those months, "
                                   "SELL right if it did worse.")
    months = HORIZONS[horizon]
    vs_nifty = right_mode == RIGHT_MODES[1]
    if vs_nifty and nifty.empty:
        note("No Nifty 50 prices in the IR sheet (column C); using the NAV instead.", AMBER, "⚠️")
        vs_nifty = False

    mu, sd = ir_limits(v, lim_mode)
    parts = []
    for lv in levels:
        lo_l, hi_l = mu - lv * sd, mu + lv * sd
        raw = limit_signals(v, lo_l, hi_l, mu, sig_day == SIGNAL_DAYS[1])
        parts.append(pd.DataFrame({"Side": [k for k, _ in raw], "Level": lv,
                                   "Date": v.index[[i for _, i in raw]],
                                   "Limit": [lo_l.iloc[i] if k == "BUY" else hi_l.iloc[i] for k, i in raw]}))
    sig = pd.concat(parts, ignore_index=True).sort_values(["Date", "Level"]).reset_index(drop=True)
    sig["Date"] = pd.to_datetime(sig["Date"])
    sig["Signal"] = [f"{k} {lv:g}σ" for k, lv in zip(sig["Side"], sig["Level"])]
    sig["IR"] = v.reindex(sig["Date"]).to_numpy()
    sig["NAV"] = nav.reindex(sig["Date"], method="ffill").to_numpy()
    for h, m in HORIZONS.items():
        sig[f"NAV after {h} (%)"] = forward_return(nav, sig["Date"], m)
    fwd = forward_return(nav, sig["Date"], months)
    if vs_nifty:
        fwd = fwd - forward_return(nifty, sig["Date"], months)
    sig["Checked (%)"] = fwd
    is_buy = (sig["Side"] == "BUY").to_numpy()
    sig["Right"] = np.where(np.isnan(fwd), np.nan, np.where(is_buy, fwd > 0, fwd < 0))

    # all days from the first possible signal: the "random" comparison
    first = mu.first_valid_index()
    days = v.index[v.index >= first]
    pool = forward_return(nav, days, months)
    if vs_nifty:
        pool = pool - forward_return(nifty, days, months)

    # ---------------- chart: middle mean line + a limit line for every level, IR on top ----------------
    fig = go.Figure()
    top = max(levels)
    shade = lambda i: 0.05 + 0.07 * i                       # deeper zone = darker shade
    for side, col, sign in (("SELL", _SELL_C, 1), ("BUY", _BUY_C, -1)):
        lines = [mu] + [mu + sign * lv * sd for lv in levels]
        for i, (y, lv) in enumerate(zip(lines, [0.0] + levels)):
            fig.add_trace(go.Scatter(
                x=v.index, y=y.round(3), mode="lines", hoverinfo="skip",
                fill="tonexty" if i else None, fillcolor=hex_rgba(col, shade(i - 1)) if i else None,
                line=dict(color=col if i else VIOLET, width=(1.2 + 0.6 * i) if i else 0.1,
                          dash="dash" if i else "solid")))
            if i:
                yy = y.dropna()
                fig.add_annotation(x=yy.index[-1], y=yy.iloc[-1], xanchor="left", showarrow=False,
                                   text=f"<b>{'+' if sign > 0 else '−'}{lv:g}σ {yy.iloc[-1]:.1f} → {side} {lv:g}σ</b>",
                                   font=dict(color=col, size=11))
    fig.add_trace(go.Scatter(x=v.index, y=mu.round(3), mode="lines", hoverinfo="skip",
                             line=dict(color=VIOLET, width=2.6)))
    fig.add_annotation(x=mu.dropna().index[-1], y=mu.dropna().iloc[-1], xanchor="left", showarrow=False,
                       text=f"<b>Mean {mu.dropna().iloc[-1]:.1f}</b>", font=dict(color=VIOLET, size=12))
    fig.add_trace(go.Scatter(x=v.index, y=v.round(3), mode="lines", name="Info. ratio",
                             line=dict(color="#1F2937", width=1.3),
                             customdata=np.stack([mu.round(2), sd.round(2)], axis=1),
                             hovertemplate="%{x|%d %b %Y}<br><b>IR %{y:.2f}</b><br>mean %{customdata[0]} · "
                                           "σ %{customdata[1]}<extra></extra>"))
    fig.add_hline(y=0, line_color="#000000", line_width=0.6, opacity=0.5)
    for side, col, sym, pos in (("BUY", _BUY_C, "triangle-up", "bottom center"),
                                ("SELL", _SELL_C, "triangle-down", "top center")):
        t = sig[sig["Side"] == side]
        if t.empty:
            continue
        mark = ["✓" if r == 1 else "✗" if r == 0 else "…" for r in t["Right"]]
        fig.add_trace(go.Scatter(
            x=t["Date"], y=t["IR"], mode="markers+text", textposition=pos,
            text=[f"{side} {m}" for m in mark],
            textfont=dict(color=col, size=11, family="Arial Black"), showlegend=False,
            marker=dict(symbol=sym, size=[17 + 6 * levels.index(lv) for lv in t["Level"]],
                        line=dict(color=col, width=2), color=[col if r == 1 else "#FFFFFF" for r in t["Right"]]),
            customdata=np.stack([t["Signal"], t["NAV"].round(2),
                                 [f"{x:+.1f}%" if pd.notna(x) else "not known yet" for x in t["Checked (%)"]], mark],
                                axis=1),
            hovertemplate="<b>%{customdata[0]} %{customdata[3]}</b> %{x|%d %b %Y}<br>IR %{y:.2f} · NAV ₹%{customdata[1]}"
                          f"<br>{'fund − Nifty' if vs_nifty else 'NAV'} after {horizon}: %{{customdata[2]}}"
                          "<extra></extra>"))
    fig.update_layout(**PLOT_LAYOUT)
    fig.update_layout(height=580, hovermode="closest", plot_bgcolor="#FFFFFF", showlegend=False,
                      title=f"{fund}: Info. ratio · mean with ± {', '.join(f'{x:g}' for x in levels)}σ limits",
                      yaxis=dict(title="Info. ratio", gridcolor="#EEEEEE",
                                 range=[min(v.min(), (mu - top * sd).min()) - 15, max(v.max(), (mu + top * sd).max()) + 20]),
                      xaxis=dict(showgrid=False, rangeslider=dict(visible=True, thickness=0.05)),
                      margin=dict(l=12, r=170, t=50, b=12))
    with panel():
        chart(fig, key="mf_sig_chart")
    st.caption(f"▲ BUY when the IR crosses below mean − {SIGNAL_SD:g}σ, ▼ SELL when it crosses above "
               f"mean + {SIGNAL_SD:g}σ (one signal per dip / peak). "
               f"Filled marker = ✓ right, hollow = ✗ wrong, “…” = less than {horizon} ago, not known yet. "
               + ("The limit lines move: each day they use only the IR up to that day."
                  if lim_mode == LIMIT_MODES[0] else
                  "⚠️ One mean / σ from the whole history: early signals used numbers nobody knew then."))

    # ---------------- scorecard ----------------
    what = "fund − Nifty" if vs_nifty else "NAV"
    rows = []
    for side, lv in [(sd_, lv) for sd_ in ("BUY", "SELL") for lv in levels]:
        good_up = side == "BUY"
        kind = f"{side} {lv:g}σ"
        t = sig[(sig["Signal"] == kind) & sig["Checked (%)"].notna()]
        avg = t["Checked (%)"].mean() if len(t) else np.nan
        base_hit = np.nanmean(pool > 0 if good_up else pool < 0) * 100
        rows.append({
            "Signal": f"{'▲' if good_up else '▼'} {kind}",
            "Signals": int((sig["Signal"] == kind).sum()), "Checked": len(t),
            "Right": int(t["Right"].sum()) if len(t) else 0,
            "Hit rate": t["Right"].mean() * 100 if len(t) else np.nan,
            "Hit rate, any day": base_hit,
            f"Avg {what} after signal": avg,
            f"Avg {what}, any day": np.nanmean(pool),
            "Random days as good": random_days_test(pool, avg, len(t), good_up),
        })
    card = pd.DataFrame(rows)
    with panel():
        st.markdown(f"**Scorecard: {what} change {horizon} after each signal**")
        st.dataframe(card.style.format({"Hit rate": "{:.0f}%", "Hit rate, any day": "{:.0f}%",
                                        f"Avg {what} after signal": "{:+.1f}%", f"Avg {what}, any day": "{:+.1f}%",
                                        "Random days as good": "{:.0f}%"}, na_rep="—"),
                     hide_index=True, width="stretch")
    verdicts = []
    for _, r in card.iterrows():
        k = r["Signal"]
        if r["Checked"] == 0:
            verdicts.append(f"{k}: no signal is {horizon} old yet.")
            continue
        p = r["Random days as good"]
        edge = "an edge" if pd.notna(p) and p <= 10 else "maybe a small edge" if pd.notna(p) and p <= 25 else "no clear edge"
        verdicts.append(f"<b>{k}</b>: right {r['Right']} of {r['Checked']} ({r['Hit rate']:.0f}%) vs "
                        f"{r['Hit rate, any day']:.0f}% on any day; {p:.0f}% of random picks did as well → <b>{edge}</b>.")
    few = card["Checked"].max() < 20
    note("<br>".join(verdicts) + ("<br>Only a few signals: one or two trades change these numbers a lot. "
                                   "Treat it as a hint, not proof, until there are 20 or more." if few else ""),
         EMERALD if all("an edge" in x for x in verdicts) else AMBER, "🧪")

    # ---------------- today ----------------
    now = v.iloc[-1]
    mu_now, sd_now = mu.dropna().iloc[-1], sd.dropna().iloc[-1]
    last = sig.iloc[-1] if len(sig) else None
    pos = (now - mu_now) / sd_now
    cards = [dict(label="IR now", value=f"{now:.2f}", delta=f"{pos:+.2f}σ from the mean ({mu_now:.1f})",
                  icon="📍", accent=VIOLET)]
    for lv in levels:
        cards.append(dict(label=f"BUY {lv:g}σ below", value=f"{mu_now - lv * sd_now:.1f}",
                          delta="hit" if now < mu_now - lv * sd_now else f"{now - (mu_now - lv * sd_now):.1f} away",
                          tone="good", icon="▲", accent=GOOD))
    for lv in levels:
        cards.append(dict(label=f"SELL {lv:g}σ above", value=f"{mu_now + lv * sd_now:.1f}",
                          delta="hit" if now > mu_now + lv * sd_now else f"{mu_now + lv * sd_now - now:.1f} away",
                          tone="bad", icon="▼", accent=BAD))
    cards.append(dict(label="Last signal", value=last["Signal"] if last is not None else "—",
                      delta=f"{last['Date']:%d %b %Y}" if last is not None else None,
                      tone="good" if last is not None and last["Side"] == "BUY" else "bad", icon="🚦", accent=EMERALD))
    for i in range(0, len(cards), 4):
        kpi_row(cards[i:i + 4])

    # ---------------- every signal ----------------
    view = pd.DataFrame({
        "Signal": [("▲ " if k == "BUY" else "▼ ") + x for k, x in zip(sig["Side"], sig["Signal"])],
        "Date": sig["Date"].dt.date,
        "IR": sig["IR"], "Limit": sig["Limit"], "NAV": sig["NAV"],
        **{f"NAV after {h}": sig[f"NAV after {h} (%)"] for h in HORIZONS},
        f"Checked: {what} after {horizon}": sig["Checked (%)"],
        "Result": ["✓ right" if r == 1 else "✗ wrong" if r == 0 else "… not yet" for r in sig["Right"]],
    }).iloc[::-1]
    pct = {c: "{:+.1f}%" for c in view.columns if "after" in c}
    with panel():
        st.dataframe(view.style.format({"IR": "{:.2f}", "Limit": "{:.2f}", "NAV": "₹{:.2f}", **pct}, na_rep="—")
                     .map(lambda s: f"color:{_BUY_C};font-weight:700" if "BUY" in str(s) or "✓" in str(s)
                          else f"color:{_SELL_C};font-weight:700" if "SELL" in str(s) or "✗" in str(s) else "",
                          subset=["Signal", "Result"]),
                     hide_index=True, width="stretch",
                     column_config={"Date": st.column_config.DateColumn(format="DD-MM-YYYY")})
    st.download_button("⬇️  Download signals & results (CSV)", view.to_csv(index=False).encode("utf-8-sig"),
                       file_name="nippon_lc_ir_signal_proof.csv", key="mf_sig_dl")
    st.caption("Tip: changing the limits until the scorecard looks good only fits the past. Decide the rule first, "
               "then judge it with “Only data known on that day”.")


# ---------------------------------------------------------
# Page:  1) Information ratio (sheet)  →  2) Sharpe ratio (Nippon LC)  →  3) IR recovery phase  →  4) signals
# ---------------------------------------------------------
def render_mf_page(asset_dfs, fetch_errors):
    sidebar_nav("mf")
    st.markdown("<style>[data-testid='stSidebar'],[data-testid='stSidebarCollapsedControl'],"
                "[data-testid='stExpandSidebarButton']{display:none !important}</style>", unsafe_allow_html=True)

    full, source, err = load_mf_history()
    ir_all, ir_source, ir_err = load_ir_sheet()
    if full.empty and ir_all.empty:
        hero("Mutual Fund", "No data loaded.", page="mf", eyebrow="NAV data")
        note(f"Couldn't load the <a href='{MF_SHEET_LINK}' target='_blank'>MF_NAV_History sheet</a> "
             f"({html.escape(str(err))}) or the <a href='{IR_SHEET_LINK}' target='_blank'>IR sheet</a> "
             f"({html.escape(str(ir_err))}). Share them as <b>Anyone with the link → Viewer</b>.", BAD, "⛔")
        st.stop()
    if not full.empty:
        fund = full["Fund"].iloc[0]
        full = full[full["Fund"] == fund].sort_values("Date")    # one fund only (also guards an old saved copy)
        group = full["Group"].iloc[0]
        first_day, max_day = full["Date"].min().date(), full["Date"].max().date()
    else:
        fund, group = "Nippon India Large Cap Fund", "Large Cap"
        first_day, max_day = ir_all.index.min().date(), ir_all.index.max().date()
    hero(fund, f"{group} · Information ratio, Sharpe ratio and IR recovery.", page="mf", eyebrow="Mutual Fund")
    if source == "saved":
        note(f"Google Sheets couldn't be reached ({html.escape(str(err))}); showing the last NAV copy downloaded.",
             AMBER, "⚠️")

    # ---------------- date filter ----------------
    last_day = min(LAST_DATE, max_day)
    if "mf_from" not in st.session_state:
        st.session_state["mf_from"] = min(max(DEFAULT_START, first_day), last_day)
        st.session_state["mf_to"] = last_day
    with panel():
        c1, c2, c3 = st.columns([1, 1, 2], vertical_alignment="bottom")
        d_from = c1.date_input("📍 From date", min_value=first_day, max_value=last_day, format="DD-MM-YYYY",
                               key="mf_from")
        d_to = c2.date_input("🏁 To date", min_value=first_day, max_value=last_day, format="DD-MM-YYYY",
                             key="mf_to")
        c3.caption(f"Starts on **{max(DEFAULT_START, first_day):%d %b %Y}** by default. You can go back to "
                   f"**{first_day:%d %b %Y}** (first NAV of {fund}). The 1-year look-back before the From date "
                   "uses the full history, same as the index charts.")
    if d_from > d_to:
        d_from, d_to = d_to, d_from

    # 1) Information ratio from the Google Sheet
    ir = render_ir_sheet(ir_all, ir_source, ir_err, fund, d_from, d_to)

    # 2) Sharpe ratio of the fund only
    if full.empty:
        section(f"Sharpe ratio · {fund}", "", "⚖️", GOOD)
        note(f"Couldn't load the <a href='{MF_SHEET_LINK}' target='_blank'>MF_NAV_History sheet</a> "
             f"({html.escape(str(err))}).", BAD, "⛔")
    else:
        render_sharpe(full[full["Date"] <= pd.Timestamp(d_to)], fund, d_from, d_to)

    # 3) Recovery phase of the Information ratio
    render_ir_recovery(ir, fund)

    # 4) BUY / SELL signals at the mean ± σ limits
    if not ir.empty:
        render_band_signals(ir, fund)