"""📊 Mutual Funds page: pick a category (Large / Mid / Small Cap) and a scheme, then top to bottom:
  1. Information ratio: read straight from the category's IR Google Sheet (src/ir_sheets.py, column K)
  2. Sharpe ratio of the fund only (NAV from MF_NAV_History if the fund has a tab there,
     otherwise the Regular-plan NAV in column B of the IR sheet)
  3. Recovery phase of the Information ratio: IR drops below a level → lowest point → back above
  4. BUY / SELL signals at the IR's mean ± σ limits, and a proof test

Where the data comes from:
  IR sheets (Drive folder "Mahek Work"): "Large Cap – All Schemes IR", "Mid Cap – All Schemes IR",
      "Small Cap – All Schemes IR"; one tab per scheme, 1-year rolling IR vs NIFTY 50 (see src/ir_sheets.py)
  Google Sheet "MF_NAV_History" (Drive folder BackTesting): one tab per fund
      Date | NAV - Regular Growth | NAV - Direct Growth
  plus an "Index" tab with each fund's name, category and AMFI scheme codes.
  History = AMFI's daily NAV files (from 3-Apr-2006); the sheet's Apps Script adds each new day at ~6 AM IST
  from api.mfapi.in. The sheet must be shared as "Anyone with the link → Viewer".
  The last good download is kept on disk and used if Google Sheets can't be reached.

Speed: by default the page reads a SAVED COPY of all the sheets from data/mf/ in this repo (loads in under a
second). The copy is rebuilt every morning by .github/workflows/refresh-mf-data.yml, which runs
scripts/build_mf_snapshot.py. The "Load latest from Google Sheets" button on the page switches to the slow live
download for that session. If the saved copy is missing, the page downloads live as before.
"""
import json
import csv
import html
import io
import os
import re
import tempfile
import time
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
from src.ir_sheets import (IR_WORKBOOKS, IR_CATEGORIES, DEFAULT_IR_CATEGORY, DEFAULT_IR_TAB,
                           ir_sheet_link)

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
# Default fund for load_mf_history() (also used by the investment page). Any tab name from FUND_TABS above.
ONLY_FUND = "LC - Nippon India"
GROUP_OF_PREFIX = {"LC": "Large Cap", "MC": "Mid Cap", "SC": "Small Cap"}
PREFIX_OF_GROUP = {v: k for k, v in GROUP_OF_PREFIX.items()}
SHEET_CACHE_DIR = os.path.join(tempfile.gettempdir(), "multi_asset_lab_sheets")


def _cache_file(tab: str) -> str:
    return os.path.join(SHEET_CACHE_DIR, f"mf_nav_{tab.replace(' ', '')}.pkl")


CACHE_FILE = _cache_file(ONLY_FUND)

# ---------------------------------------------------------
# Saved copy of the sheets (fast): data/mf/*.csv, built by scripts/build_mf_snapshot.py
# ---------------------------------------------------------
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SNAPSHOT_DIR = os.path.join(PROJECT_DIR, "data", "mf")
MF_NAV_SNAPSHOT = "mf_nav.csv"                     # Tab, Date, Fund, Group, Code, NAV_Regular, NAV_Direct
SNAPSHOT_META = "meta.json"                         # {"built_at": ..., "errors": {category: {tab: error}}}
IR_SNAPSHOT_COLS = ["NAV", "Nifty", "Information ratio"]


def ir_snapshot_name(category: str) -> str:
    """Tab, Date, NAV, Nifty, Information ratio for every scheme of the category."""
    return f"ir_{re.sub(r'[^A-Za-z0-9]+', '_', category).strip('_').lower()}.csv"


@st.cache_data(show_spinner=False, max_entries=8)
def _read_snapshot(name: str, mtime: float) -> pd.DataFrame:
    """mtime is only part of the cache key: a new copy on disk is read again."""
    return pd.read_csv(os.path.join(SNAPSHOT_DIR, name), dtype={"Tab": str}, parse_dates=["Date"])


def read_snapshot(name: str):
    """The saved copy as a DataFrame, or None if it isn't there / can't be read."""
    path = os.path.join(SNAPSHOT_DIR, name)
    try:
        return _read_snapshot(name, os.path.getmtime(path))
    except Exception:                                        # noqa: BLE001
        return None


def snapshot_meta() -> dict:
    try:
        with open(os.path.join(SNAPSHOT_DIR, SNAPSHOT_META), encoding="utf-8") as f:
            return json.load(f)
    except Exception:                                        # noqa: BLE001
        return {}


def use_live() -> bool:
    """True after the user pressed "Load latest from Google Sheets" (this session only)."""
    try:
        return bool(st.session_state.get("mf_live"))
    except Exception:                                        # noqa: BLE001
        return False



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


def load_mf_history(fund_tab: str = ONLY_FUND):
    """One fund of MF_NAV_History (tab name from FUND_TABS), both plans. Returns (df, source, error).
    df columns: Date, Fund, Group, Code, NAV_Regular, NAV_Direct. Saved copy first (fast), else live."""
    if not use_live():
        snap = read_snapshot(MF_NAV_SNAPSHOT)
        if snap is not None:
            df = snap[snap["Tab"] == fund_tab].drop(columns="Tab").sort_values("Date").reset_index(drop=True)
            if len(df):
                return df, "snapshot", None
    return load_mf_history_live(fund_tab)


@st.cache_data(show_spinner="Loading mutual fund NAVs from Google Sheets...", ttl=3600)
def load_mf_history_live(fund_tab: str = ONLY_FUND):
    """Live download of one MF_NAV_History tab (slow). Same return as load_mf_history()."""
    cache_file = _cache_file(fund_tab)
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            idx_f = pool.submit(_csv, INDEX_GID)
            tab_f = {fund_tab: pool.submit(_csv, FUND_TABS[fund_tab])}
            info = _index_info(idx_f.result())
            frames = [_fund_frame(tab, f.result(), info) for tab, f in tab_f.items()]
        df = pd.concat(frames, ignore_index=True)
        if df.empty:
            raise ValueError("the fund tabs are empty")
        try:
            os.makedirs(os.path.dirname(cache_file), exist_ok=True)
            df.to_pickle(cache_file)
        except OSError:
            pass
        return df, "live", None
    except Exception as e:                                   # noqa: BLE001  (shown to the user)
        err = str(e)[:160]
    try:
        return pd.read_pickle(cache_file), "saved", err
    except Exception:                                        # noqa: BLE001
        return pd.DataFrame(columns=["Date", "Fund", "Group", "Code", "NAV_Regular", "NAV_Direct"]), "none", err



# ---------------------------------------------------------
# 1) Information ratio, read straight from the category's IR Google Sheet (one tab per scheme,
#    see src/ir_sheets.py). The numbers are NOT recalculated here: the app shows exactly what the sheet's
#    formulas give (1-year rolling window, benchmark NIFTY 50).
#      A Date | B NAV - Regular Growth | C NIFTY 50 Close | D, E daily log growth | F D − E
#      G Tracking error | H fund 1Y return | I Nifty 1Y return | J (H − I) × 100 | K Info. ratio = J ÷ G × 100
# ---------------------------------------------------------
IR_COLS = ["NAV", "Nifty", "Fund 1Y Return (%)", "Nifty 1Y Return (%)", "Excess 1Y Return (%)", "Tracking error",
           "Information ratio"]


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower()


def scheme_name(tab: str) -> str:
    """'Nippon India (106235)' → 'Nippon India'."""
    return re.sub(r"\s*\(\d+\)\s*$", "", tab).strip()


def ir_files(category: str, tab: str) -> tuple:
    """(saved-copy pickle, optional backup CSV in the project folder) for one IR tab."""
    slug = f"{_slug(category)}_{_slug(tab)}"
    return (os.path.join(SHEET_CACHE_DIR, f"ir_{slug}.pkl"), os.path.join(PROJECT_DIR, f"ir_{slug}.csv"))


def _ir_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Sheet columns by position (row 1 is a header; the IR columns are empty for the first year)."""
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
    # keep the first year too (NAV only, IR still blank): the Sharpe fallback and the signal proof use the NAV
    df = df.dropna(subset=["Date"]).dropna(subset=["NAV", "Information ratio"], how="all")
    df = df.drop_duplicates("Date", keep="last").set_index("Date").sort_index()
    if df["Information ratio"].dropna().empty:
        raise ValueError("no Information ratio values in column K (the scheme may have under 1 year of NAVs)")
    return df


# ---------------------------------------------------------
# Which schemes exist: read from each workbook's "IR Summary" tab (its "Tab" column), NOT from the fixed list
# in src/ir_sheets.py. Delete a scheme's tab (and its row in IR Summary) and it disappears from the page;
# add a tab + summary row and it appears. A deleted tab can't be detected by downloading it: Google then
# returns the FIRST sheet of the workbook instead of an error.
# ---------------------------------------------------------
TAB_LIST_MINUTES = 10                    # how long the scheme list is remembered


@st.cache_data(show_spinner=False, ttl=TAB_LIST_MINUTES * 60)
def _tabs_from_summary(sheet_id: str, summary_gid: int) -> list:
    """Tab names, in order, from the "Tab" column of the IR Summary tab."""
    raw = _ragged_csv(_csv_text(summary_gid, sheet_id))
    for r in range(min(len(raw), 15)):
        cols = np.flatnonzero(raw.iloc[r].astype(str).str.strip().str.lower().eq("tab").to_numpy())
        if len(cols):
            names = [str(x).strip() for x in raw.iloc[r + 1:, cols[0]]]
            names = [n for n in names if re.search(r"\(\d+\)$", n)]          # "<AMC> (<AMFI code>)"
            if names:
                return list(dict.fromkeys(names))
    raise ValueError("no 'Tab' column with scheme names in the IR Summary tab")


def current_tabs(category: str) -> dict:
    """{tab name: gid or None} of the schemes that exist NOW, in the summary's order. gid comes from
    src/ir_sheets.py; a new tab that isn't there yet (None) is downloaded by its name. If the summary can't
    be read, the fixed list in src/ir_sheets.py is used."""
    wb = IR_WORKBOOKS[category]
    try:
        names = _tabs_from_summary(wb["sheet_id"], wb["summary_gid"])
    except Exception:                                        # noqa: BLE001
        return dict(wb["tabs"])
    return {n: wb["tabs"].get(n) for n in names}


@st.cache_data(show_spinner="Loading the Information ratio from Google Sheets...", ttl=3600, max_entries=64)
def _ir_live(sheet_id: str, gid, name: str = None) -> pd.DataFrame:
    """Live download of one IR tab. Only a SUCCESS is cached (an exception is never cached, so a failed try
    is retried on the next page load instead of being remembered for an hour)."""
    try:
        return _ir_fast(sheet_id, gid, name)
    except Exception:                                        # noqa: BLE001
        if gid is None:
            raise
    return _ir_frame(_ragged_csv(_csv_text(gid, sheet_id)))


def load_ir_sheet(category: str = DEFAULT_IR_CATEGORY, tab: str = DEFAULT_IR_TAB):
    """One scheme's IR tab. Returns (df indexed by Date with IR_COLS, source, error).
    source = snapshot / live / saved / backup / none."""
    if not use_live():
        snap = read_snapshot(ir_snapshot_name(category))
        if snap is not None:
            rows = snap[snap["Tab"] == tab]
            if rows["Information ratio"].notna().any():
                df = rows.set_index("Date")[IR_SNAPSHOT_COLS].sort_index().reindex(columns=IR_COLS)
                return df, "snapshot", None
    wb = IR_WORKBOOKS[category]
    cache_file, backup_csv = ir_files(category, tab)
    try:
        df = _ir_live(wb["sheet_id"], current_tabs(category).get(tab, wb["tabs"].get(tab)), tab)
        try:
            os.makedirs(os.path.dirname(cache_file), exist_ok=True)
            df.to_pickle(cache_file)
        except OSError:
            pass
        return df, "live", None
    except Exception as e:                                   # noqa: BLE001  (shown to the user)
        err = str(e)[:160]
    try:
        return pd.read_pickle(cache_file), "saved", err
    except Exception:                                        # noqa: BLE001
        pass
    try:
        with open(backup_csv, encoding="utf-8-sig") as f:
            return _ir_frame(_ragged_csv(f.read())), "backup", err
    except Exception:                                        # noqa: BLE001
        return pd.DataFrame(columns=IR_COLS), "none", err


def ir_tab_nav(ir_all: pd.DataFrame, fund: str, group: str) -> pd.DataFrame:
    """Fallback NAV table (Regular plan only) from column B of the IR sheet, for funds that have no tab in
    MF_NAV_History. Same columns as load_mf_history()."""
    nav = ir_all["NAV"].dropna() if "NAV" in ir_all else pd.Series(dtype=float)
    return pd.DataFrame({"Date": nav.index, "Fund": fund, "Group": group, "Code": 0,
                         "NAV_Regular": nav.to_numpy(), "NAV_Direct": np.nan})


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


def render_ir_sheet(ir_all: pd.DataFrame, source: str, err, fund: str,
                    category: str = DEFAULT_IR_CATEGORY, tab: str = DEFAULT_IR_TAB):
    """Information ratio section (first on the page): ONLY the "Info. ratio" column (K) of the scheme's tab,
    exactly as the sheet shows it (table + CSV). Returns the full IR history."""
    link = ir_sheet_link(category, tab)
    section("Information ratio",
            f"The “IR” column of the {category} IR Google Sheet, tab “{tab}” (1-year rolling, vs NIFTY 50)",
            "🎯", VIOLET)
    if ir_all.empty:
        note(f"Couldn't load the <a href='{link}' target='_blank'>{category} Information ratio sheet</a> "
             f"({html.escape(str(err))}).", BAD, "⛔")
        return ir_all
    if source in ("saved", "backup"):
        backup = os.path.basename(ir_files(category, tab)[1])
        note(f"The <a href='{link}' target='_blank'>IR sheet</a> couldn't be reached ({html.escape(str(err))}); "
             f"showing the {'last copy downloaded' if source == 'saved' else f'backup file {backup}'}.",
             AMBER, "⚠️")
    # Full history from the sheet
    v = ir_all["Information ratio"].dropna().sort_index()
    table = pd.DataFrame({"Date": v.index.date, "Info. ratio": v.to_numpy()})
    with panel():
        st.dataframe(table, hide_index=True, width="stretch", height=420,
                     column_config={"Date": st.column_config.DateColumn(format="DD-MM-YYYY"),
                                    "Info. ratio": st.column_config.NumberColumn(format="%.8f")})
    st.download_button("⬇️  Download Info. ratio (CSV)", table.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"{_slug(fund)}_info_ratio.csv", mime="text/csv", key="mf_ir_dl")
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
                       file_name=f"{_slug(fund)}_ir_recovery.csv", key="mf_ir_rec_dl")


# ---------------------------------------------------------
# Signal helpers used by the multi-scheme BUY / SELL section at the top of the page:
#   BUY = the IR crosses below the lower limit, SELL = crosses above the upper limit
#   (one signal per dip / peak, re-armed when the IR gets back to the mean).
#   Proof: a BUY is right if, N months later, the NAV is higher (or the fund beat Nifty 50);
#   a SELL is right if it is lower. Random-days test: how often do random days do as well?
# ---------------------------------------------------------
SIGNAL_DAYS = ["Crosses the limit", "Confirmed (back inside)"]
HORIZONS = {"3 months": 3, "6 months": 6, "1 year": 12, "2 years": 24}
RIGHT_MODES = ["NAV moved the right way", "Fund vs Nifty 50 moved the right way"]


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


# ---------------------------------------------------------
# 0) TOP OF THE PAGE: category BUY / SELL signals for several schemes on ONE chart, and a proof test
#    Filters: category (LC / MC / SC) → any number of schemes → any of 1, 1.5, 2, 2.5, 3σ.
#    x̄ and σ = mean and standard deviation of EVERY IR value of EVERY scheme in the category
#    (all tabs, all days) → one fixed set of limits shared by every scheme in that category.
#    BUY  = a scheme's IR crosses below x̄ − kσ,  SELL = crosses above x̄ + kσ (limit_signals: one signal
#    per dip / peak, re-armed when the IR gets back to x̄). Right / wrong = the proof described above:
#    BUY right if the NAV (or fund − Nifty) is up N months later, SELL right if it is down.
# ---------------------------------------------------------
CAT_SD_LEVELS = [1.0, 1.5, 2.0, 2.5, 3.0]
CAT_DEFAULT_LEVELS = [1.5]
SCHEME_COLORS = ["#1F2937", "#2563EB", "#EA580C", "#7C3AED", "#0D9488", "#DB2777", "#CA8A04", "#0891B2",
                 "#65A30D", "#B45309", "#4B5563", "#1E3A8A"]


def _category_file(category: str) -> str:
    return os.path.join(SHEET_CACHE_DIR, f"ir_category_{_slug(category)}.pkl")


GVIZ_QUERY = "select A,B,C,K"           # Date, NAV, NIFTY 50, Info. ratio: the only columns the signals need
LIVE_WORKERS = 16                        # tabs downloaded at the same time
DISK_FRESH_HOURS = 6                     # a download kept on disk is reused (no Google call) for this long


def _fast_dates(col: pd.Series) -> pd.Series:
    """dd-mm-yyyy / yyyy-mm-dd / dd/mm/yyyy / dd-Mon-yyyy in one vectorised step; anything else (or a column that
    doesn't fit one format almost everywhere) goes to the careful row-by-row parse_dates()."""
    txt = col.astype(str).str.strip()
    filled = txt[txt.ne("") & txt.ne("nan")]
    for fmt in ("%d-%m-%Y", "%Y-%m-%d", "%d/%m/%Y", "%d-%b-%Y", "%d %b %Y"):
        d = pd.to_datetime(txt, format=fmt, errors="coerce")
        if len(filled) and d.notna().sum() >= 0.995 * len(filled):
            return d
    return parse_dates(col)


def _ir_fast(sheet_id: str, gid, name: str = None) -> pd.DataFrame:
    """Only columns A, B, C, K of one IR tab (Google's query endpoint): a fraction of the full CSV export.
    By gid if known, else by tab name."""
    which = f"gid={gid}" if gid is not None else f"sheet={requests.utils.quote(str(name))}"
    url = (f"https://docs.google.com/spreadsheets/d/{sheet_id}/gviz/tq?tqx=out:csv&{which}"
           f"&tq={requests.utils.quote(GVIZ_QUERY)}")
    r = requests.get(url, timeout=(6, 40), headers={"User-Agent": "Mozilla/5.0"})
    if r.status_code != 200 or "text/html" in r.headers.get("Content-Type", ""):
        raise ValueError(f"query endpoint HTTP {r.status_code}")
    raw = _ragged_csv(r.text)
    if raw.shape[1] < 4:
        raise ValueError("query endpoint returned fewer than 4 columns")
    df = pd.DataFrame({"Date": _fast_dates(raw.iloc[:, 0]), "NAV": _num(raw.iloc[:, 1]),
                       "Nifty": _num(raw.iloc[:, 2]), "Information ratio": _num(raw.iloc[:, 3])})
    df = df.dropna(subset=["Date"]).dropna(subset=["NAV", "Information ratio"], how="all")
    df = df.drop_duplicates("Date", keep="last").set_index("Date").sort_index()
    if len(df) < 50 or df["Information ratio"].dropna().empty:
        raise ValueError("query endpoint gave no IR values")
    return df


def _download_ir(sheet_id: str, gid, name: str = None):
    """One tab → DataFrame (NAV, Nifty, Information ratio), or the error text.
    Fast 4-column download first; the full CSV export only if that fails. Runs in a worker thread."""
    try:
        return _ir_fast(sheet_id, gid, name)
    except Exception as e:                                   # noqa: BLE001
        if gid is None:
            return f"couldn't download the tab by its name ({str(e)[:80]})"
    try:
        return _ir_frame(_ragged_csv(_csv_text(gid, sheet_id)))[["NAV", "Nifty", "Information ratio"]]
    except Exception as e:                                   # noqa: BLE001
        return str(e)[:120]


@st.cache_data(show_spinner=False, ttl=DISK_FRESH_HOURS * 3600)
def _many_ir_live(jobs: tuple) -> dict:
    """jobs = ((category, tab, sheet_id, gid), ...) → {category: ({tab: DataFrame}, {tab: error})}.
    Every tab of every category in ONE pool, LIVE_WORKERS at a time."""
    with ThreadPoolExecutor(max_workers=LIVE_WORKERS) as pool:
        got = list(pool.map(lambda j: _download_ir(j[2], j[3], j[1]), jobs))
    out = {}
    for (cat, tab, _, _), res in zip(jobs, got):
        frames, errors = out.setdefault(cat, ({}, {}))
        if isinstance(res, pd.DataFrame):
            frames[tab] = res
        else:
            errors[tab] = res
    return out


def _read_category_file(category: str, max_age_hours=None):
    """(frames, errors, age in hours) of the last download kept on disk, or None."""
    path = _category_file(category)
    try:
        age = (time.time() - os.path.getmtime(path)) / 3600
        if max_age_hours is not None and age > max_age_hours:
            return None
        obj = pd.read_pickle(path)
        frames, errors = obj if isinstance(obj, tuple) else (obj, {})      # older copies were frames only
        return (frames, errors, age) if frames else None
    except Exception:                                        # noqa: BLE001
        return None


def load_categories_ir(categories) -> dict:
    """{category: (frames, errors, source)} for several categories at once.
    Order: saved copy in data/mf → download from the last few hours on disk → live (all tabs in parallel)
    → older download on disk."""
    live = use_live()
    out, need = {}, []
    tabs_now = {cat: current_tabs(cat) for cat in categories}          # deleted schemes are not in here
    for cat in categories:
        now = tabs_now[cat]
        if not live:
            snap = read_snapshot(ir_snapshot_name(cat))
            if snap is not None and len(snap):
                frames = {t: g.set_index("Date")[IR_SNAPSHOT_COLS].sort_index()
                          for t, g in snap.groupby("Tab", sort=False) if t in now}
                errors = {t: e for t, e in snapshot_meta().get("errors", {}).get(cat, {}).items()
                          if t in now and t not in frames}
                errors.update({t: "new tab: not in the saved copy yet (press “Load latest”)"
                               for t in now if t not in frames and t not in errors})
                out[cat] = (frames, errors, "snapshot")
                continue
            recent = _read_category_file(cat, DISK_FRESH_HOURS)
            if recent and all(t in recent[0] or t in recent[1] for t in now):   # no new tab since then
                out[cat] = ({t: f for t, f in recent[0].items() if t in now},
                            {t: e for t, e in recent[1].items() if t in now}, "recent")
                continue
        need.append(cat)
    if need:
        jobs = tuple((cat, tab, IR_WORKBOOKS[cat]["sheet_id"], gid)
                     for cat in need for tab, gid in tabs_now[cat].items())
        with st.spinner(f"Downloading {len(jobs)} schemes from Google Sheets "
                        f"({', '.join(PREFIX_OF_GROUP.get(c, c) for c in need)}, only the 4 columns needed)..."):
            try:
                got = _many_ir_live(jobs)
            except Exception as e:                           # noqa: BLE001
                got = {c: ({}, {"(all tabs)": str(e)[:160]}) for c in need}
        for cat in need:
            frames, errors = got.get(cat, ({}, {"(all tabs)": "not downloaded"}))
            if frames:
                try:
                    os.makedirs(SHEET_CACHE_DIR, exist_ok=True)
                    pd.to_pickle((frames, errors), _category_file(cat))
                except OSError:
                    pass
                out[cat] = (frames, errors, "live")
                continue
            old = _read_category_file(cat)
            out[cat] = (({t: f for t, f in old[0].items() if t in tabs_now[cat]}, errors, "saved") if old
                        else ({}, errors, "none"))
    return out


def load_category_ir(category: str) -> tuple:
    """({tab: DataFrame NAV / Nifty / Information ratio}, {tab: error}, source) for one category."""
    return load_categories_ir([category])[category]


# ---------------------------------------------------------
# Regular-Growth NAVs for the 1-year return of every signal:
# "MF NAV History - LargeMidSmall Cap Regular Growth.xlsx" on Google Drive, tabs "Large Cap", "Mid Cap",
# "Small Cap": one row per date, one column per fund, header = scheme name + "(AMFI code)".
# Matched to the IR tabs by the AMFI code in brackets ("Axis (112277)").
# ---------------------------------------------------------
REG_NAV_FILE_ID = "1_sgV74wpC2U92WAdcMlYxadFEs2_BtZn"
REG_NAV_LINK = f"https://docs.google.com/spreadsheets/d/{REG_NAV_FILE_ID}/edit"
REG_NAV_URLS = [f"https://drive.usercontent.google.com/download?id={REG_NAV_FILE_ID}&export=download&confirm=t",
                f"https://drive.google.com/uc?export=download&id={REG_NAV_FILE_ID}",
                f"https://docs.google.com/spreadsheets/d/{REG_NAV_FILE_ID}/export?format=xlsx"]
REG_NAV_SHEETS = ["Large Cap", "Mid Cap", "Small Cap"]
REG_NAV_SNAPSHOT = "regular_nav.csv"                # wide: Date + one column per AMFI code
REG_NAV_CACHE = os.path.join(SHEET_CACHE_DIR, "regular_nav.pkl")
RETURN_YEARS = 1


def amfi_code(name) -> int | None:
    """'Axis (112277)' → 112277."""
    m_ = re.search(r"\((\d{5,7})\)\s*$", str(name))
    return int(m_.group(1)) if m_ else None


def parse_regular_nav_xlsx(content: bytes) -> pd.DataFrame:
    """The workbook → one wide frame: index = Date, columns = AMFI code (int), values = NAV."""
    book = pd.read_excel(io.BytesIO(content), sheet_name=None, header=None, engine="openpyxl")
    parts = []
    for name, raw in book.items():
        if name.strip() not in REG_NAV_SHEETS or raw.empty:
            continue
        hdr = next((r for r in range(min(len(raw), 10)) if str(raw.iat[r, 0]).strip().lower() == "date"), None)
        if hdr is None:
            continue
        codes = [amfi_code(c) for c in raw.iloc[hdr]]
        body = raw.iloc[hdr + 1:]
        first = body.iloc[:, 0]
        dates = pd.to_datetime(first, errors="coerce") if pd.api.types.is_datetime64_any_dtype(first) \
            else _fast_dates(first.astype(str))
        keep = [i for i, c in enumerate(codes) if i > 0 and c is not None]
        df = body.iloc[:, keep].apply(_num)
        df.columns = [codes[i] for i in keep]
        df.index = dates
        parts.append(df[df.index.notna()])
    if not parts:
        raise ValueError(f"no {', '.join(REG_NAV_SHEETS)} tab with a 'Date' header in the NAV workbook")
    wide = pd.concat(parts, axis=1)
    wide = wide.loc[:, ~wide.columns.duplicated()]
    return wide[~wide.index.duplicated(keep="last")].sort_index()


@st.cache_data(show_spinner="Downloading the Regular-Growth NAV workbook (about 2 MB)...", ttl=DISK_FRESH_HOURS * 3600)
def _regular_nav_live() -> pd.DataFrame:
    errs = []
    for url in REG_NAV_URLS:
        try:
            r = requests.get(url, timeout=(8, 90), headers={"User-Agent": "Mozilla/5.0"})
            if r.status_code == 200 and r.content[:2] == b"PK":            # an .xlsx is a zip file
                return parse_regular_nav_xlsx(r.content)
            errs.append(f"HTTP {r.status_code}" + (" (sign-in page: share the file 'Anyone with the link')"
                                                   if b"<html" in r.content[:500].lower() else ""))
        except Exception as e:                               # noqa: BLE001
            errs.append(str(e)[:80])
    raise ValueError("; ".join(dict.fromkeys(errs)))


def load_regular_nav():
    """(wide NAV frame, source, error). Saved copy in data/mf → download from the last few hours on disk →
    live download → older download on disk."""
    if not use_live():
        snap = read_snapshot(REG_NAV_SNAPSHOT)
        if snap is not None and len(snap):
            wide = snap.set_index("Date")
            wide.columns = [int(c) for c in wide.columns]
            return wide, "snapshot", None
        try:
            if (time.time() - os.path.getmtime(REG_NAV_CACHE)) / 3600 <= DISK_FRESH_HOURS:
                return pd.read_pickle(REG_NAV_CACHE), "recent", None
        except Exception:                                    # noqa: BLE001
            pass
    try:
        wide = _regular_nav_live()
        try:
            os.makedirs(SHEET_CACHE_DIR, exist_ok=True)
            wide.to_pickle(REG_NAV_CACHE)
        except OSError:
            pass
        return wide, "live", None
    except Exception as e:                                   # noqa: BLE001
        err = str(e)[:200]
        try:
            return pd.read_pickle(REG_NAV_CACHE), "saved", err
        except Exception:                                    # noqa: BLE001
            return pd.DataFrame(), "none", err


def one_year_return(nav: pd.Series, start, years: int = RETURN_YEARS) -> dict:
    """Return from the NAV on the signal day (last NAV on or before it) to the last NAV on or before the same
    day `years` later. If that day hasn't come yet: return up to the latest NAV, marked "so far"."""
    out = {"NAV on signal": np.nan, "End date": None, "NAV at end": np.nan, "1-yr return": np.nan, "Period": "no NAV"}
    s = nav.dropna()
    start = pd.Timestamp(start)
    before = s[s.index <= start]
    if before.empty or (start - before.index[-1]).days > 7:
        return out
    n0 = float(before.iloc[-1])
    target = start + pd.DateOffset(years=years)
    full = s.index[-1] >= target
    end = s[s.index <= target] if full else s
    d1, n1 = end.index[-1], float(end.iloc[-1])
    months = (d1.year - start.year) * 12 + d1.month - start.month
    out.update({"NAV on signal": n0, "End date": d1.date(), "NAV at end": n1, "1-yr return": n1 / n0 - 1,
                "Period": f"{years} year" if full else f"so far ({months} mo)"})
    return out


# ---------------------------------------------------------
# FIND SIGNAL: pick a date → every LC / MC / SC scheme that has a BUY / SELL signal on that date, and at which σ.
#   Same rule as the multi-scheme section: x̄ and σ = mean / std dev of every IR value of every scheme in the
#   category; BUY = IR crosses below x̄ − kσ, SELL = crosses above x̄ + kσ (limit_signals).
#   A signal is ACTIVE on the date if it fired on or before it and the IR has not come back to x̄ since
#   (that is also when limit_signals re-arms). For each scheme the deepest active level is shown.
# ---------------------------------------------------------
FIND_LIMITS = ["Whole history (same as the chart below)", "Only data up to that date"]
FIND_SHOW = ["Active on that date", "Generated on that date only"]
FIND_STALE_DAYS = 10                    # a scheme whose last IR is older than this before the date is skipped
FIND_LEVELS = [0.0] + CAT_SD_LEVELS      # 0 = x̄ itself: BUY x̄ = IR crossed below the mean, SELL x̄ = above it


def _lvl(k: float) -> str:
    """0 → 'x̄', 1.5 → '1.5σ'."""
    return "x̄" if k == 0 else f"{k:g}σ"


@st.cache_data(show_spinner="Finding the signals...", max_entries=32)
def _find_in_category(category: str, live: bool, day, levels: tuple, known_then: bool, confirmed: bool,
                      _frames: dict, tabs: tuple = ()) -> tuple:
    """(rows, x̄, σ) for one category. `live` and `tabs` (the schemes in _frames) are only part of the cache
    key, so deleting / adding a scheme gives a fresh answer."""
    day = pd.Timestamp(day)
    ir_of = {t: f["Information ratio"].dropna().sort_index() for t, f in _frames.items()}
    ir_of = {t: v for t, v in ir_of.items() if len(v)}
    pooled = pd.concat([v[v.index <= day] if known_then else v for v in ir_of.values()], ignore_index=True)
    if len(pooled) < 2:
        return [], np.nan, np.nan
    xbar, sd = float(pooled.mean()), float(pooled.std())
    rows = []
    for tab, v in ir_of.items():
        vv = v[v.index <= day]
        if vv.empty or (day - vv.index[-1]).days > FIND_STALE_DAYS:
            continue
        x = vv.to_numpy(dtype=float)
        mid = pd.Series(xbar, index=vv.index)
        active = {"BUY": [], "SELL": []}
        cross_levels = levels if not confirmed else [k for k in levels if k == 0]   # x̄ is always "crosses"
        if cross_levels:
            # same result as limit_signals, without the day-by-day loop: after the LAST day the IR was at /
            # beyond x̄, the first day past x̄ ∓ kσ is the signal, and it is still active (never back to x̄)
            for side, at_mean, beyond in (("BUY", x >= xbar, lambda k: x < xbar - k * sd),
                                          ("SELL", x <= xbar, lambda k: x > xbar + k * sd)):
                back = np.flatnonzero(at_mean)
                start = back[-1] + 1 if len(back) else 0
                for k in cross_levels:
                    hit = np.flatnonzero(beyond(k)[start:])
                    if len(hit):
                        i = start + hit[0]
                        active[side].append((k, vv.index[i], x[i]))
        if confirmed:
            for k in [k for k in levels if k > 0]:
                raw = limit_signals(vv, mid - k * sd, mid + k * sd, mid, True)
                for side in ("BUY", "SELL"):
                    pos = [i for s_, i in raw if s_ == side]
                    if not pos:
                        continue
                    i = pos[-1]
                    after = x[i + 1:]
                    back = (after >= xbar).any() if side == "BUY" else (after <= xbar).any()
                    if not back:
                        active[side].append((k, vv.index[i], x[i]))
        for side, hits in active.items():
            if not hits:
                continue
            k, fired, ir_fired = max(hits, key=lambda h: h[0])            # deepest level still active
            ir_now = x[-1]
            rows.append({
                "Category": category, "Scheme": tab, "Side": side, "σ level": k,
                "Signal": f"{side} {_lvl(k)}",
                "All active levels": ", ".join(_lvl(h[0]) for h in sorted(hits)),
                "Generated on": fired.date(), "New that day": fired == vv.index[-1],
                "Days since": int((vv.index[-1] - fired).days),
                "IR on date": ir_now, "IR date": vv.index[-1].date(),
                "z (σ from x̄)": (ir_now - xbar) / sd if sd else np.nan,
                "Limit": xbar - k * sd if side == "BUY" else xbar + k * sd,
                "IR when generated": ir_fired,
            })
    return rows, xbar, sd


def render_find_signal():
    section("Find signal", "Pick a date: which Large / Mid / Small Cap schemes had a BUY or SELL signal from the "
            "IR then, and at which std dev (σ)?", "🔎", EMERALD)
    with st.form("mf_find_form", border=True):
        c1, c2, c3 = st.columns([1.1, 2, 2.2], vertical_alignment="bottom")
        day = c1.date_input("📅 Date", value=LAST_DATE, max_value=max(LAST_DATE, pd.Timestamp.today().date()),
                            format="DD-MM-YYYY", key="mf_find_day")
        cats = c2.multiselect("Categories", IR_CATEGORIES, default=IR_CATEGORIES, key="mf_find_cats",
                              format_func=lambda c: f"{PREFIX_OF_GROUP.get(c, c)} · {c}")
        levels = c3.multiselect("x̄ / std dev (σ) levels", FIND_LEVELS, default=CAT_SD_LEVELS, key="mf_find_levels",
                                format_func=lambda k: "x̄ (mean)" if k == 0 else f"± {k:g}σ",
                                help="x̄ = the IR crossed the mean (BUY below, SELL above) and hasn't come back; with x̄ picked "
                                     "every scheme shows up (each is either below or above its mean). "
                                     "± kσ = it crossed x̄ − kσ (BUY) or x̄ + kσ (SELL). Each scheme shows its "
                                     "deepest level.")
        c4, c5, c6, c7 = st.columns([1.5, 1.6, 1.4, 1.1], vertical_alignment="bottom")
        show = c4.selectbox("Show signals", FIND_SHOW, key="mf_find_show",
                            help="Active = generated on or before the date and the IR hasn't come back to x̄ since. "
                                 "Generated on that date only = fired exactly that day.")
        lim = c5.selectbox("x̄ and σ from", FIND_LIMITS, key="mf_find_lim",
                           help="Whole history = same limits as the chart below (they already know the future). "
                                "Only data up to that date = what you would have known on that day.")
        sig_day = c6.selectbox("Signal on", SIGNAL_DAYS, key="mf_find_sigday",
                               help="Crosses the limit = the first day past it. Confirmed = the first day the IR "
                                    "comes back inside the limit.")
        go_ = c7.form_submit_button("🔎 Find signal", type="primary", width="stretch")
    if go_:
        st.session_state["mf_find_run"] = True
    if not st.session_state.get("mf_find_run"):
        st.caption("Pick a date and press **Find signal**.")
        return
    if not cats or not levels:
        note("Pick at least one category and one σ level.", AMBER, "👆")
        return

    rows, limits, problems = [], [], []
    loaded = load_categories_ir(cats)
    for cat in cats:
        frames, errors, source = loaded[cat]
        if not frames:
            problems.append(f"{cat}: couldn't load ({html.escape(str(next(iter(errors.values()), '')))})")
            continue
        r, xbar, sd = _find_in_category(cat, use_live(), day, tuple(sorted(levels)), lim == FIND_LIMITS[1],
                                        sig_day == SIGNAL_DAYS[1], frames, tuple(sorted(frames)))
        rows += r
        limits.append((cat, xbar, sd))
    for p_ in problems:
        note(p_, BAD, "⛔")
    res = pd.DataFrame(rows)
    if len(res) and show == FIND_SHOW[1]:
        res = res[res["New that day"]]
    if res.empty:
        note(f"No scheme had {'a new' if show == FIND_SHOW[1] else 'an active'} BUY / SELL signal on "
             f"{day:%d %b %Y} at {', '.join(_lvl(k) for k in sorted(levels))}.", INDIGO, "🔎")
    else:
        res = res.sort_values(["Side", "Category", "σ level", "z (σ from x̄)"],
                              ascending=[True, True, False, True]).reset_index(drop=True)
        # 1-year return of every signal, from the Regular-Growth NAV workbook (matched by AMFI code)
        nav_wide, nav_source, nav_err = load_regular_nav()
        rets = []
        for tab, fired in zip(res["Scheme"], res["Generated on"]):
            code = amfi_code(tab)
            rets.append(one_year_return(nav_wide[code], fired) if code in nav_wide.columns
                        else {"Period": "NAV file not loaded" if nav_wide.empty else "not in NAV file"})
        ret_cols = ["NAV on signal", "End date", "NAV at end", "1-yr return", "Period"]
        rets = pd.DataFrame(rets, index=res.index).reindex(columns=ret_cols)    # columns exist even if all blank
        rets["Period"] = rets["Period"].fillna("no NAV")
        res = pd.concat([res, rets], axis=1)
        full = res["Period"].eq(f"{RETURN_YEARS} year")
        res["Signal right?"] = np.where(~full, "", np.where((res["Side"] == "BUY") == (res["1-yr return"] > 0),
                                                            "✅", "❌"))
        if nav_wide.empty:
            note(f"Couldn't load the <a href='{REG_NAV_LINK}' target='_blank'>Regular-Growth NAV workbook</a> "
                 f"({html.escape(str(nav_err))}), so the 1-year returns are blank.", BAD, "⛔")
        elif nav_source == "saved":
            note(f"The NAV workbook couldn't be reached ({html.escape(str(nav_err))}); the returns use the last "
                 "copy downloaded.", AMBER, "⚠️")
        n_buy, n_sell = int((res["Side"] == "BUY").sum()), int((res["Side"] == "SELL").sum())
        kpi_row([dict(label="Date", value=f"{day:%d %b %Y}", icon="📅", accent=VIOLET),
                 dict(label="BUY signals", value=f"{n_buy}", tone="good", icon="▲", accent=GOOD,
                      delta=" · ".join(f"{PREFIX_OF_GROUP.get(c, c)} {int(((res['Side'] == 'BUY') & (res['Category'] == c)).sum())}"
                                       for c in cats)),
                 dict(label="SELL signals", value=f"{n_sell}", tone="bad", icon="▼", accent=BAD,
                      delta=" · ".join(f"{PREFIX_OF_GROUP.get(c, c)} {int(((res['Side'] == 'SELL') & (res['Category'] == c)).sum())}"
                                       for c in cats)),
                 dict(label="New that day", value=f"{int(res['New that day'].sum())}", icon="🆕", accent=EMERALD)])

        def _avg(side):
            r_ = res.loc[full & res["Side"].eq(side), "1-yr return"].dropna()
            right = res.loc[full & res["Side"].eq(side), "Signal right?"].eq("✅")
            return (f"{r_.mean():+.1%}" if len(r_) else "—",
                    f"{len(r_)} with a full year · {right.mean():.0%} right" if len(r_) else "no full year yet")
        b_val, b_sub = _avg("BUY")
        s_val, s_sub = _avg("SELL")
        kpi_row([dict(label="Avg 1-yr return after BUY", value=b_val, icon="▲", accent=GOOD, delta=b_sub,
                      tone="good" if b_val.startswith("+") else "bad" if b_val.startswith("-") else "neutral"),
                 dict(label="Avg 1-yr return after SELL", value=s_val, icon="▼", accent=BAD, delta=s_sub,
                      tone="good" if s_val.startswith("-") else "bad" if s_val.startswith("+") else "neutral")])
        view = res.drop(columns=["Side", "σ level", "Signal"]).copy()
        view.insert(0, "Signal", [("▲ " if s_ == "BUY" else "▼ ") + x for s_, x in zip(res["Side"], res["Signal"])])
        view["Scheme"] = [scheme_name(t) for t in res["Scheme"]]
        view["New that day"] = ["🆕 yes" if x else "" for x in res["New that day"]]
        with panel():
            first = ["Signal", "Category", "Scheme", "Generated on", "1-yr return", "Period", "Signal right?",
                     "NAV on signal", "End date", "NAV at end"]
            view = view[first + [c for c in view.columns if c not in first]]
            st.dataframe(
                view.style.format({"IR on date": "{:.2f}", "z (σ from x̄)": "{:+.2f}", "Limit": "{:.2f}",
                                   "IR when generated": "{:.2f}", "1-yr return": "{:+.2%}",
                                   "NAV on signal": "{:.4f}", "NAV at end": "{:.4f}"}, na_rep="—")
                .map(lambda s_: f"color:{_BUY_C};font-weight:700" if "BUY" in str(s_)
                     else f"color:{_SELL_C};font-weight:700" if "SELL" in str(s_) else "", subset=["Signal"])
                .map(lambda r_: "" if pd.isna(r_) else f"color:{GOOD if r_ > 0 else BAD};font-weight:700",
                     subset=["1-yr return"]),
                hide_index=True, width="stretch",
                column_config={"Generated on": st.column_config.DateColumn(format="DD-MM-YYYY"),
                               "End date": st.column_config.DateColumn(format="DD-MM-YYYY"),
                               "IR date": st.column_config.DateColumn(format="DD-MM-YYYY")})
            st.caption(f"1-yr return = Regular-Growth NAV on the day the signal was generated → NAV {RETURN_YEARS} "
                       f"year later (last NAV on or before each day), from the <{REG_NAV_LINK}> workbook. "
                       "“so far” = the year isn't over yet: return up to the latest NAV. ✅ = BUY followed by a "
                       "rise / SELL followed by a fall over the full year.")
        st.download_button("⬇️  Download (CSV)", view.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"mf_signals_{day:%Y%m%d}.csv", mime="text/csv", key="mf_find_dl")
    if limits:
        st.caption("Limits used: " + " · ".join(
            f"{PREFIX_OF_GROUP.get(c, c)} x̄ {xb:.1f}, σ {sd_:.1f}" for c, xb, sd_ in limits if pd.notna(xb))
            + f". “IR on date” is the last value on or before {day:%d %b %Y}; schemes with no IR in the "
            f"{FIND_STALE_DAYS} days before are skipped.")


def render_category_signals():
    section("BUY / SELL signals · several schemes",
            "Pick a category, the schemes and the σ limits. x̄ and σ come from every IR value of every scheme "
            "in the category; then check: was each signal right?", "🚦", INDIGO)

    # ---------------- filters ----------------
    with panel():
        c1, c2, c3 = st.columns([1.3, 3, 1.7], vertical_alignment="bottom")
        if st.session_state.get("mf_top_cat") not in IR_WORKBOOKS:
            st.session_state["mf_top_cat"] = DEFAULT_IR_CATEGORY
        category = c1.segmented_control("Category", IR_CATEGORIES, key="mf_top_cat",
                                        format_func=lambda c: PREFIX_OF_GROUP.get(c, c)) or DEFAULT_IR_CATEGORY
        frames, errors, source = load_category_ir(category)
        ir_of = {t: f["Information ratio"].dropna().sort_index() for t, f in frames.items()}
        ir_of = {t: v for t, v in ir_of.items() if len(v)}
        tabs = [t for t in current_tabs(category) if t in ir_of]
        key = f"mf_top_tabs_{PREFIX_OF_GROUP.get(category, category)}"
        if key not in st.session_state or not set(st.session_state[key]) <= set(tabs):
            same = [t for t in tabs if scheme_name(t) == scheme_name(DEFAULT_IR_TAB)]
            st.session_state[key] = same[:1] or tabs[:1]
        picked = c2.multiselect(f"{category} schemes", tabs, key=key, max_selections=len(SCHEME_COLORS),
                                placeholder="Pick one or more schemes",
                                help=f"Up to {len(SCHEME_COLORS)} schemes on one chart.")
        if "mf_top_levels" not in st.session_state:
            st.session_state["mf_top_levels"] = CAT_DEFAULT_LEVELS
        levels = sorted(c3.multiselect("Std dev (σ) limits", CAT_SD_LEVELS, key="mf_top_levels",
                                       format_func=lambda k: f"± {k:g}σ"))
        c4, c5, c6 = st.columns([1.3, 1.5, 2.2], vertical_alignment="bottom")
        sig_day = c4.selectbox("Signal on", SIGNAL_DAYS, index=0, key="mf_top_day",
                               help="Crosses the limit = the first day past it. Confirmed = the first day the IR "
                                    "comes back inside the limit.")
        horizon = c5.selectbox("Check the result after", list(HORIZONS), index=2, key="mf_top_h")
        right_mode = c6.selectbox("“Right” means", RIGHT_MODES, index=0, key="mf_top_right",
                                  help="NAV: BUY right if the NAV is higher N months later, SELL right if lower. "
                                       "Fund vs Nifty: BUY right if the fund beat Nifty 50 over those months, "
                                       "SELL right if it did worse.")
    link = ir_sheet_link(category)
    if not ir_of:
        note(f"Couldn't load the <a href='{link}' target='_blank'>{category} IR sheet</a> "
             f"({html.escape(str(next(iter(errors.values()), '')))}). Share it as "
             "<b>Anyone with the link → Viewer</b>.", BAD, "⛔")
        return
    if source == "saved":
        note(f"The <a href='{link}' target='_blank'>{category} IR sheet</a> couldn't be reached; showing the last "
             "copy downloaded.", AMBER, "⚠️")
    left_out = [t for t in current_tabs(category) if t not in ir_of]
    if left_out:
        st.caption("Not in the list (under 1 year of NAVs, or couldn't be loaded): " + ", ".join(left_out) + ".")

    # the category's limits: one mean and one σ from all schemes and all days
    pooled = pd.concat(list(ir_of.values()), ignore_index=True)
    xbar, sd = float(pooled.mean()), float(pooled.std())
    if not picked or not levels:
        note("Pick at least one scheme and one σ limit.", AMBER, "👆")
        return
    months = HORIZONS[horizon]
    vs_nifty = right_mode == RIGHT_MODES[1]

    # ---------------- signals for every scheme × level, and the proof ----------------
    parts, pools = [], []
    for tab in picked:
        v = ir_of[tab]
        f = frames[tab]
        nav, nifty = f["NAV"].dropna(), f["Nifty"].dropna()
        mid = pd.Series(xbar, index=v.index)
        for k in levels:
            raw = limit_signals(v, mid - k * sd, mid + k * sd, mid, sig_day == SIGNAL_DAYS[1])
            if raw:
                parts.append(pd.DataFrame({"Scheme": tab, "Side": [s for s, _ in raw], "k": k,
                                           "Date": v.index[[i for _, i in raw]],
                                           "IR": [v.iloc[i] for _, i in raw],
                                           "Limit": [xbar - k * sd if s == "BUY" else xbar + k * sd
                                                     for s, _ in raw]}))
        days = v.index
        p = forward_return(nav, days, months)
        if vs_nifty and len(nifty):
            p = p - forward_return(nifty, days, months)
        pools.append(p)
    sig = (pd.concat(parts, ignore_index=True) if parts else
           pd.DataFrame(columns=["Scheme", "Side", "k", "Date", "IR", "Limit"]))
    sig["Date"] = pd.to_datetime(sig["Date"])
    sig = sig.sort_values(["Date", "Scheme", "k"]).reset_index(drop=True)
    sig["Signal"] = [f"{s} {k:g}σ" for s, k in zip(sig["Side"], sig["k"])]
    sig["NAV"] = np.nan
    sig["Checked (%)"] = np.nan
    for tab in sig["Scheme"].unique():
        m_ = sig["Scheme"] == tab
        nav, nifty = frames[tab]["NAV"].dropna(), frames[tab]["Nifty"].dropna()
        sig.loc[m_, "NAV"] = nav.reindex(sig.loc[m_, "Date"], method="ffill").to_numpy()
        fwd = forward_return(nav, sig.loc[m_, "Date"], months)
        if vs_nifty and len(nifty):
            fwd = fwd - forward_return(nifty, sig.loc[m_, "Date"], months)
        sig.loc[m_, "Checked (%)"] = fwd
    fwd = sig["Checked (%)"].to_numpy(dtype=float)
    is_buy = (sig["Side"] == "BUY").to_numpy()
    sig["Right"] = np.where(np.isnan(fwd), np.nan, np.where(is_buy, fwd > 0, fwd < 0))
    pool = np.concatenate(pools) if pools else np.array([])

    # ---------------- chart (same look as the single-scheme signal chart) ----------------
    x0 = min(ir_of[t].index.min() for t in picked)
    x1 = max(ir_of[t].index.max() for t in picked)
    xs = [x0, x1]
    fig = go.Figure()
    shade = lambda i: 0.05 + 0.07 * i                       # deeper zone = darker shade
    for side, col, sign in (("SELL", _SELL_C, 1), ("BUY", _BUY_C, -1)):
        lines = [xbar] + [xbar + sign * k * sd for k in levels]
        for i, (y, k) in enumerate(zip(lines, [0.0] + levels)):
            fig.add_trace(go.Scatter(
                x=xs, y=[y, y], mode="lines", hoverinfo="skip", showlegend=False,
                fill="tonexty" if i else None, fillcolor=hex_rgba(col, shade(i - 1)) if i else None,
                line=dict(color=col if i else VIOLET, width=(1.2 + 0.6 * (i - 1)) if i else 0.1,
                          dash="dash" if i else "solid")))
            if i:
                fig.add_annotation(x=x1, y=y, xanchor="left", showarrow=False,
                                   text=f"<b>{'+' if sign > 0 else '−'}{k:g}σ {y:.1f} → {side} {k:g}σ</b>",
                                   font=dict(color=col, size=11))
    fig.add_trace(go.Scatter(x=xs, y=[xbar, xbar], mode="lines", hoverinfo="skip", showlegend=False,
                             line=dict(color=VIOLET, width=2.6)))
    fig.add_annotation(x=x1, y=xbar, xanchor="left", showarrow=False, text=f"<b>Mean {xbar:.1f}</b>",
                       font=dict(color=VIOLET, size=12))
    fig.add_hline(y=0, line_color="#000000", line_width=0.6, opacity=0.5)
    one = len(picked) == 1
    for n, tab in enumerate(picked):
        col = SCHEME_COLORS[n % len(SCHEME_COLORS)]
        v = ir_of[tab]
        fig.add_trace(go.Scatter(x=v.index, y=v.round(3), mode="lines", name=tab, legendgroup=tab,
                                 showlegend=not one, line=dict(color=col, width=1.3),
                                 hovertemplate="%{x|%d %b %Y} · <b>IR %{y:.2f}</b><extra>" + tab + "</extra>"))
        for side, sc, sym, pos in (("BUY", _BUY_C, "triangle-up", "bottom center"),
                                   ("SELL", _SELL_C, "triangle-down", "top center")):
            t = sig[(sig["Scheme"] == tab) & (sig["Side"] == side)]
            if t.empty:
                continue
            mark = ["✓" if r == 1 else "✗" if r == 0 else "…" for r in t["Right"]]
            fig.add_trace(go.Scatter(
                x=t["Date"], y=t["IR"], mode="markers+text", textposition=pos, legendgroup=tab, showlegend=False,
                text=[f"{side} {m}" for m in mark],
                textfont=dict(color=sc, size=11, family="Arial Black"),
                marker=dict(symbol=sym, size=[17 + 6 * levels.index(k) for k in t["k"]],
                            line=dict(color=sc, width=2), color=[sc if r == 1 else "#FFFFFF" for r in t["Right"]]),
                customdata=np.stack([t["Signal"], t["NAV"].round(2),
                                     [f"{x:+.1f}%" if pd.notna(x) else "not known yet" for x in t["Checked (%)"]],
                                     mark], axis=1),
                hovertemplate="<b>%{customdata[0]} %{customdata[3]}</b> %{x|%d %b %Y}<br>IR %{y:.2f} · "
                              "NAV ₹%{customdata[1]}"
                              f"<br>{'fund − Nifty' if vs_nifty else 'NAV'} after {horizon}: %{{customdata[2]}}"
                              f"<extra>{tab}</extra>"))
    top = max(levels)
    lo_y = min(min(ir_of[t].min() for t in picked), xbar - top * sd)
    hi_y = max(max(ir_of[t].max() for t in picked), xbar + top * sd)
    fig.update_layout(**PLOT_LAYOUT)
    fig.update_layout(height=600, hovermode="closest", plot_bgcolor="#FFFFFF", showlegend=not one,
                      title=(f"{picked[0] if one else f'{len(picked)} {category} schemes'}: Info. ratio · "
                             f"{category} mean with ± {', '.join(f'{k:g}' for k in levels)}σ limits"),
                      yaxis=dict(title="Info. ratio", gridcolor="#EEEEEE", range=[lo_y - 15, hi_y + 20]),
                      xaxis=dict(showgrid=False, rangeslider=dict(visible=True, thickness=0.05)),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                      margin=dict(l=12, r=190, t=90 if not one else 50, b=12))
    with panel():
        chart(fig, key="mf_top_chart")
    st.caption(f"Mean and σ = all {len(pooled):,} daily IR values of the {len(ir_of)} {category} schemes "
               f"(x̄ {xbar:.2f}, σ {sd:.2f}), the same limits for every scheme. ▲ BUY when a scheme's IR crosses "
               "below x̄ − kσ, ▼ SELL when it crosses above x̄ + kσ (one signal per dip / peak). "
               f"Filled marker = ✓ right, hollow = ✗ wrong, “…” = less than {horizon} ago. "
               "Bigger marker = wider σ limit. ⚠️ x̄ and σ use the whole history, so early signals use numbers "
               "nobody knew then.")

    # ---------------- scorecard (all picked schemes together) ----------------
    what = "fund − Nifty" if vs_nifty else "NAV"
    rows = []
    for side in ("BUY", "SELL"):
        good_up = side == "BUY"
        for k in levels:
            kind = f"{side} {k:g}σ"
            t = sig[(sig["Signal"] == kind) & sig["Checked (%)"].notna()]
            avg = t["Checked (%)"].mean() if len(t) else np.nan
            rows.append({
                "Signal": f"{'▲' if good_up else '▼'} {kind}",
                "Signals": int((sig["Signal"] == kind).sum()), "Checked": len(t),
                "Right": int(t["Right"].sum()) if len(t) else 0,
                "Hit rate": t["Right"].mean() * 100 if len(t) else np.nan,
                "Hit rate, any day": np.nanmean(pool > 0 if good_up else pool < 0) * 100 if len(pool) else np.nan,
                f"Avg {what} after signal": avg,
                f"Avg {what}, any day": np.nanmean(pool) if len(pool) else np.nan,
                "Random days as good": random_days_test(pool, avg, len(t), good_up),
            })
    card = pd.DataFrame(rows)
    with panel():
        st.markdown(f"**Scorecard: {what} change {horizon} after each signal "
                    f"({len(picked)} scheme{'s' if len(picked) > 1 else ''} together)**")
        st.dataframe(card.style.format({"Hit rate": "{:.0f}%", "Hit rate, any day": "{:.0f}%",
                                        f"Avg {what} after signal": "{:+.1f}%", f"Avg {what}, any day": "{:+.1f}%",
                                        "Random days as good": "{:.0f}%"}, na_rep="—"),
                     hide_index=True, width="stretch")

    # ---------------- where each scheme is now ----------------
    now_rows = []
    for tab in picked:
        v = ir_of[tab]
        s = sig[sig["Scheme"] == tab]
        last = s.iloc[-1] if len(s) else None
        now_rows.append({"Scheme": tab, "Date": v.index[-1].date(), "IR now": v.iloc[-1],
                         "σ from x̄": (v.iloc[-1] - xbar) / sd,
                         "Zone": next((f"below −{k:g}σ (BUY zone)" for k in reversed(levels)
                                       if v.iloc[-1] < xbar - k * sd),
                                      next((f"above +{k:g}σ (SELL zone)" for k in reversed(levels)
                                            if v.iloc[-1] > xbar + k * sd), "inside the limits")),
                         "Last signal": f"{last['Signal']} on {last['Date']:%d-%m-%Y}" if last is not None else "—"})
    with panel():
        st.markdown("**Where each scheme is now**")
        st.dataframe(pd.DataFrame(now_rows).style.format({"IR now": "{:.2f}", "σ from x̄": "{:+.2f}"}),
                     hide_index=True, width="stretch",
                     column_config={"Date": st.column_config.DateColumn(format="DD-MM-YYYY")})

    # ---------------- every signal ----------------
    view = pd.DataFrame({
        "Scheme": sig["Scheme"],
        "Signal": [("▲ " if s == "BUY" else "▼ ") + x for s, x in zip(sig["Side"], sig["Signal"])],
        "Date": sig["Date"].dt.date, "IR": sig["IR"], "Limit": sig["Limit"], "NAV": sig["NAV"],
        f"Checked: {what} after {horizon}": sig["Checked (%)"],
        "Result": ["✓ right" if r == 1 else "✗ wrong" if r == 0 else "… not yet" for r in sig["Right"]],
    }).iloc[::-1]
    with st.expander(f"📋 All {len(view)} signals", expanded=False):
        st.dataframe(view.style.format({"IR": "{:.2f}", "Limit": "{:.2f}", "NAV": "₹{:.2f}",
                                        f"Checked: {what} after {horizon}": "{:+.1f}%"}, na_rep="—")
                     .map(lambda s: f"color:{_BUY_C};font-weight:700" if "BUY" in str(s) or "✓" in str(s)
                          else f"color:{_SELL_C};font-weight:700" if "SELL" in str(s) or "✗" in str(s) else "",
                          subset=["Signal", "Result"]),
                     hide_index=True, width="stretch",
                     column_config={"Date": st.column_config.DateColumn(format="DD-MM-YYYY")})
    st.download_button("⬇️  Download signals & results (CSV)", view.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"{_slug(category)}_ir_signals.csv", mime="text/csv", key="mf_top_dl")


# ---------------------------------------------------------
# Page:  0) multi-scheme BUY / SELL signals (own LC / MC / SC filter)  →  pick ONE scheme  →
#        1) Information ratio (sheet)  →  2) Sharpe ratio  →  3) IR recovery
# ---------------------------------------------------------
def _pick_scheme() -> tuple:
    """Category + scheme pickers. Returns (category, IR tab name)."""
    if st.session_state.get("mf_ir_cat") not in IR_WORKBOOKS:
        st.session_state["mf_ir_cat"] = DEFAULT_IR_CATEGORY
    with panel():
        c1, c2 = st.columns([1.4, 2], vertical_alignment="bottom")
        category = c1.segmented_control("Category", IR_CATEGORIES, key="mf_ir_cat") or DEFAULT_IR_CATEGORY
        tabs = list(current_tabs(category))
        key = f"mf_ir_tab_{PREFIX_OF_GROUP.get(category, category)}"
        if st.session_state.get(key) not in tabs:                 # first visit, or a tab was removed
            same = [t for t in tabs if scheme_name(t) == scheme_name(DEFAULT_IR_TAB)]   # Nippon India in each
            st.session_state[key] = same[0] if same else tabs[0]
        tab = c2.selectbox("Scheme (Regular Growth)", tabs, key=key,
                           help="One tab per scheme in the category's IR Google Sheet (AMFI code in brackets).")
        st.caption(f"Source: <{ir_sheet_link(category, tab)}> · IR vs NIFTY 50, 1-year rolling window.")
    return category, tab


def render_data_source():
    """Saved copy (fast, default) or live Google Sheets (slow), with a button to switch."""
    have_copy = read_snapshot(ir_snapshot_name(DEFAULT_IR_CATEGORY)) is not None
    built = snapshot_meta().get("built_at", "")
    with panel():
        c1, c2 = st.columns([3, 1.2], vertical_alignment="center")
        if use_live():
            c1.markdown("🌐 **Live from Google Sheets** (slow: every scheme's tab is downloaded).")
            if c2.button("⚡ Back to the fast saved copy", key="mf_live_off", width="stretch", disabled=not have_copy):
                st.session_state["mf_live"] = False
                st.rerun()
        else:
            if have_copy:
                c1.markdown("⚡ **Fast mode**: saved copy of the Google Sheets"
                            + (f", updated **{html.escape(built)}**" if built else "")
                            + ". It refreshes automatically every morning.")
            else:
                c1.markdown("⏳ No saved copy in <code>data/mf</code> yet, so the data is downloaded live from Google "
                            "Sheets (slow). Run the <b>Refresh MF data</b> GitHub Action once to make it fast.",
                            unsafe_allow_html=True)
            if c2.button("🔄 Load latest from Google Sheets", key="mf_live_on", width="stretch",
                         help="Downloads every tab live (slow). Use it if you changed the sheets today."):
                st.session_state["mf_live"] = True
                _ir_live.clear()
                _many_ir_live.clear()
                _tabs_from_summary.clear()
                _regular_nav_live.clear()
                try:
                    os.remove(REG_NAV_CACHE)
                except OSError:
                    pass
                for c in IR_CATEGORIES:
                    try:
                        os.remove(_category_file(c))
                    except OSError:
                        pass
                load_mf_history_live.clear()
                st.rerun()


def render_mf_page(asset_dfs, fetch_errors):
    sidebar_nav("mf")
    st.markdown("<style>[data-testid='stSidebar'],[data-testid='stSidebarCollapsedControl'],"
                "[data-testid='stExpandSidebarButton']{display:none !important}</style>", unsafe_allow_html=True)

    hero("Mutual Funds", "BUY / SELL signals from the Information ratio, then one scheme in detail: IR, Sharpe "
         "ratio and IR recovery.", page="mf", eyebrow="Mutual Fund")

    render_data_source()

    # FIND SIGNAL: one date → schemes with a BUY / SELL signal in LC, MC and SC
    render_find_signal()

    # 0) TOP: BUY / SELL signals of several schemes on one chart, limits from the whole category
    render_category_signals()

    # ---------------- one scheme in detail ----------------
    section("One scheme in detail", "Pick the category and the scheme for the sections below", "🔎", VIOLET)
    category, tab = _pick_scheme()
    ir_all, ir_source, ir_err = load_ir_sheet(category, tab)
    name = scheme_name(tab)

    # Sharpe NAV: MF_NAV_History has both plans for a few funds; otherwise use the IR sheet's Regular NAV
    nav_tab = f"{PREFIX_OF_GROUP.get(category, '')} - {name}"
    if nav_tab in FUND_TABS:
        full, source, err = load_mf_history(nav_tab)
    else:
        full, source, err = pd.DataFrame(), "ir", None
    if full.empty and not ir_all.empty:
        full, source = ir_tab_nav(ir_all, f"{name} {category} Fund", category), (source if source != "none" else "ir")
    if full.empty and ir_all.empty:
        note(f"Couldn't load the <a href='{ir_sheet_link(category, tab)}' target='_blank'>{category} IR sheet</a> "
             f"({html.escape(str(ir_err))})"
             + (f" or the <a href='{MF_SHEET_LINK}' target='_blank'>MF_NAV_History sheet</a> "
                f"({html.escape(str(err))})" if err else "")
             + ". Share them as <b>Anyone with the link → Viewer</b>.", BAD, "⛔")
        st.stop()
    fund = full["Fund"].iloc[0]
    full = full[full["Fund"] == fund].sort_values("Date")        # one fund only (also guards an old saved copy)
    group = full["Group"].iloc[0]
    first_day, max_day = full["Date"].min().date(), full["Date"].max().date()
    st.markdown(f"#### {html.escape(fund)} · {html.escape(group)}")
    if source == "saved":
        note(f"Google Sheets couldn't be reached ({html.escape(str(err))}); showing the last NAV copy downloaded.",
             AMBER, "⚠️")

    # fixed period (no date picker): DEFAULT_START → last date available
    d_to = max(min(LAST_DATE, max_day), first_day)
    d_from = min(max(DEFAULT_START, first_day), d_to)

    # 1) Information ratio from the category's IR Google Sheet
    ir = render_ir_sheet(ir_all, ir_source, ir_err, fund, category, tab)

    # 2) Sharpe ratio of the fund only
    if full.empty:
        section(f"Sharpe ratio · {fund}", "", "⚖️", GOOD)
        note(f"Couldn't load the <a href='{MF_SHEET_LINK}' target='_blank'>MF_NAV_History sheet</a> "
             f"({html.escape(str(err))}).", BAD, "⛔")
    else:
        if source == "ir":
            note("This fund has no tab in MF_NAV_History, so the Sharpe ratio uses the Regular-plan NAV from the "
                 "IR sheet (column B). The Direct plan isn't available for it.", INDIGO, "ℹ️")
        render_sharpe(full[full["Date"] <= pd.Timestamp(d_to)], fund, d_from, d_to)

    # 3) Recovery phase of the Information ratio
    render_ir_recovery(ir, fund)