"""Build the fast saved copy of the Mutual Funds page's Google Sheets: data/mf/*.csv

Run by .github/workflows/refresh-mf-data.yml every morning (or by hand: python scripts/build_mf_snapshot.py).
It downloads every tab ONCE here, so the app itself never has to wait for Google Sheets.

  data/mf/ir_large_cap.csv, ir_mid_cap.csv, ir_small_cap.csv   Tab, Date, NAV, Nifty, Information ratio
  data/mf/mf_nav.csv                                           Tab, Date, Fund, Group, Code, NAV_Regular, NAV_Direct
  data/mf/meta.json                                            when it was built + tabs that couldn't be loaded

A tab that fails to download keeps its rows from the previous copy, so one bad download never wipes data.
Exit code 1 only if a whole file could not be built at all.
"""
import datetime as dt
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pandas as pd                                          # noqa: E402

from src import mf_page as m                                 # noqa: E402
from src.ir_sheets import IR_WORKBOOKS                       # noqa: E402

OUT = m.SNAPSHOT_DIR
WORKERS = 6


def _retry(fn, *args, tries: int = 3):
    """fn(*args) or the error text. Doesn't retry errors that a retry can't fix."""
    err = ""
    for k in range(tries):
        try:
            return fn(*args)
        except Exception as e:                               # noqa: BLE001
            err = str(e)[:160]
            if "1 year" in err or "fewer than 11" in err or "sign-in page" in err:
                break
            time.sleep(4 * (k + 1))
    return err


def _ir_tab(sheet_id: str, gid, name: str) -> pd.DataFrame:
    res = m._download_ir(sheet_id, gid, name)            # 4-column download, full export as a fallback
    if isinstance(res, str):
        raise ValueError(res)
    return res[m.IR_SNAPSHOT_COLS]


def _old(name: str):
    try:
        return pd.read_csv(os.path.join(OUT, name), dtype={"Tab": str}, parse_dates=["Date"])
    except Exception:                                        # noqa: BLE001
        return None


def _write(df: pd.DataFrame, name: str):
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")
    df.to_csv(os.path.join(OUT, name), index=False, float_format="%.12g", lineterminator="\n")


def build_ir(category: str) -> dict:
    """Returns {tab: error} for tabs not downloaded. Raises if nothing at all could be written."""
    wb = IR_WORKBOOKS[category]
    tabs = list(m.current_tabs(category).items())         # only the schemes listed in the IR Summary tab now
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        got = dict(zip([t for t, _ in tabs],
                       pool.map(lambda tg: _retry(_ir_tab, wb["sheet_id"], tg[1], tg[0]), tabs)))
    name = m.ir_snapshot_name(category)
    old = _old(name)
    parts, errors = [], {}
    for tab, _ in tabs:
        res = got[tab]
        if isinstance(res, pd.DataFrame):
            parts.append(res.reset_index().assign(Tab=tab))
            continue
        errors[tab] = res
        if old is not None and "1 year" not in res and (old["Tab"] == tab).any():
            parts.append(old[old["Tab"] == tab])            # keep yesterday's rows for this tab
            errors[tab] = f"kept the previous copy ({res})"
    if not parts:
        raise RuntimeError(f"{category}: no tab could be downloaded ({next(iter(errors.values()), '')})")
    df = pd.concat(parts, ignore_index=True)[["Tab", "Date"] + m.IR_SNAPSHOT_COLS]
    df = df.round({"NAV": 4, "Nifty": 2})                     # smaller files; IR keeps full precision
    _write(df, name)
    print(f"{category}: {df['Tab'].nunique()} tabs, {len(df):,} rows, {len(errors)} not downloaded")
    return errors


def build_nav() -> dict:
    info = m._index_info(m._csv(m.INDEX_GID))
    tabs = list(m.FUND_TABS.items())
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        got = dict(zip([t for t, _ in tabs],
                       pool.map(lambda tg: _retry(lambda: m._fund_frame(tg[0], m._csv(tg[1]), info)), tabs)))
    old = _old(m.MF_NAV_SNAPSHOT)
    parts, errors = [], {}
    for tab, _ in tabs:
        res = got[tab]
        if isinstance(res, pd.DataFrame) and len(res):
            parts.append(res.assign(Tab=tab))
            continue
        errors[tab] = res if isinstance(res, str) else "empty tab"
        if old is not None and (old["Tab"] == tab).any():
            parts.append(old[old["Tab"] == tab])
            errors[tab] = f"kept the previous copy ({errors[tab]})"
    if not parts:
        raise RuntimeError(f"MF_NAV_History: no tab could be downloaded ({next(iter(errors.values()), '')})")
    df = pd.concat(parts, ignore_index=True)[["Tab", "Date", "Fund", "Group", "Code", "NAV_Regular", "NAV_Direct"]]
    df = df.round({"NAV_Regular": 4, "NAV_Direct": 4})
    _write(df, m.MF_NAV_SNAPSHOT)
    print(f"MF_NAV_History: {df['Tab'].nunique()} tabs, {len(df):,} rows, {len(errors)} not downloaded")
    return errors


def build_regular_nav() -> dict:
    """The Regular-Growth NAV workbook (for the 1-year returns of the signals) → data/mf/regular_nav.csv."""
    wide = _retry(m._regular_nav_live)
    if isinstance(wide, str):
        raise RuntimeError(f"Regular-Growth NAV workbook: {wide}")
    out = wide.round(4).reset_index().rename(columns={"index": "Date"})
    out.columns = ["Date"] + [str(c) for c in out.columns[1:]]
    _write(out, m.REG_NAV_SNAPSHOT)
    print(f"Regular-Growth NAV workbook: {wide.shape[1]} funds, {len(wide):,} dates")
    return {}


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    errors, failed = {}, []
    try:
        build_regular_nav()
    except Exception as e:                                   # noqa: BLE001
        failed.append(str(e))
    for category in IR_WORKBOOKS:
        try:
            errors[category] = build_ir(category)
        except Exception as e:                               # noqa: BLE001
            failed.append(str(e))
    try:
        errors["MF_NAV_History"] = build_nav()
    except Exception as e:                                   # noqa: BLE001
        failed.append(str(e))
    if len(failed) < len(IR_WORKBOOKS) + 2:                  # something was written: update the date
        ist = dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30)))
        with open(os.path.join(OUT, m.SNAPSHOT_META), "w", encoding="utf-8") as f:
            json.dump({"built_at": ist.strftime("%d %b %Y, %I:%M %p IST"), "errors": errors}, f, indent=1)
    for msg in failed:
        print("FAILED:", msg, file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())