"""Excel export in the SmartSwitch LEDGER format (no Streamlit code here).

One sheet, one row per trade, the same columns as the SmartSwitch ledger:

  NSE CODE | Google Code | Strategy Type | Strategy Name | Date | Trade Type | Price | Qty | WTG | Value | Ledger

  * First row   : CASH  SELL  (price = amount invested, Qty −1)  → the money comes in.
  * First buy   : one BUY row per asset (Qty = units bought, Value = −money spent).
  * Rebalance   : every holding is SOLD in full (Qty negative, Value positive), then BOUGHT back
                  with the new weights, exactly like the yearly blocks of the ledger.
  * Last day    : every holding is SOLD at the last price, so the final Ledger = the end value.
  * Value  = −Price × Qty   (live formula)
  * Ledger = previous Ledger + Value (live formula): the cash left after each row.

Different Weights only: every BUY row also shows how its weight was decided:

  Compare From | Price on Compare Date | Price on Buy Date | Growth | Growth Rank | Your Weight | How WTG was decided

  * Growth = Price on Buy Date ÷ Price on Compare Date − 1        (live formula)
  * Rank   = rank of that Growth among the BUY rows of the same date, 1 = highest  (live formula)
  * Highest growth gets the SMALLEST of your weights, lowest growth the BIGGEST  (that is the WTG column)
"""
import io
import re

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

# ---------------------------------------------------------
# Codes shown in the NSE CODE / Google Code columns.
# Edit here to change them. Anything not listed gets a code made from its name.
# ---------------------------------------------------------
INDEX_CODES = {                       # dashboard asset key -> (NSE CODE, Google Code)
    'Gold': ('GOLDBEES', 'NSE:GOLDBEES'),
    'LargeCap': ('NIFTY_50', 'INDEXNSE:NIFTY_50'),
    'MidCap': ('MIDCAP', ''),         # fill in the Google Finance code of your MidCap index
    'SmallCap': ('SMALLCAP', ''),     # fill in the Google Finance code of your SmallCap index
}

# Mutual-fund codes copied from the SmartSwitch ledger (Regular plan, Growth).
# Matched on the first 3 words of the fund name, 4 letters each (e.g. "Mirae Asset Large Cap" -> MIRA_ASSE_LARG).
KNOWN_MF_CODES = {c.rsplit('_', 1)[0]: c for c in [
    'DSP_LARG_CAP_1V223RW', 'ADIT_BSL_MID_1X0YEKR', 'FRAN_INDI_SMAL_1CWU4HJ', 'UTI_MID_CAP_VL58HE',
    'SUND_SMAL_CAP_C7JTYE', 'NIPP_INDI_LARG_YH7XW3', 'SBI_MIDC_REG_CVBKAB', 'NIPP_INDI_SMAL_A3DVE4',
    'NIPP_INDI_GROW_K4FUUQ', 'SUND_MID_CAP_KKAEM1', 'TATA_LARG_CAP_YKTC0Q', 'TATA_MID_CAP_1QZ0IG2',
    'MIRA_ASSE_LARG_T5U3FL', 'KOTA_MID_CAP_1K193DR', 'DSP_SMAL_CAP_CLPSYQ', 'EDEL_LARG_CAP_3RXHSA',
    'BAND_SMAL_CAP_PJKNIU',
]}

HEADERS = ["NSE CODE", "Google Code", "Strategy Type", "Strategy Name", "Date", "Trade Type",
           "Price", "Qty", "WTG", "Value", "Ledger"]
WIDTHS = [26, 32, 13, 16, 11, 11, 13, 16, 8, 16, 14]

F_BASE = Font(name="Arial", size=10)
F_HEAD = Font(name="Arial", size=10, bold=True)
FILL_SELL = PatternFill("solid", fgColor="FFF2CC")      # light yellow: SELL dates (like the ledger sheet)
FILL_BUY = PatternFill("solid", fgColor="E2EFDA")       # light green : BUY dates


def _abbrev(name):
    """'Mirae Asset Large Cap Fund' -> 'MIRA_ASSE_LARG' (ledger style)."""
    words = re.findall(r"[A-Za-z0-9]+", str(name))
    return "_".join(w[:4].upper() for w in words[:3]) or "ASSET"


def asset_codes(key, name, plan="Regular"):
    """(NSE CODE, Google Code) for a dashboard asset key and its display name."""
    if key in INDEX_CODES:
        return INDEX_CODES[key]
    if str(key).startswith("MF:"):
        short = _abbrev(name)
        code = KNOWN_MF_CODES.get(short, short) if plan == "Regular" else short
        return code, f"MUTF_IN:{code}"
    code = re.sub(r"[^A-Z0-9]+", "_", str(name).upper()).strip("_") or "ASSET"
    return code, ""


def ledger_rows(trade_log, prices, amount):
    """Turn the dashboard's trade log into ledger rows (list of dicts, oldest first).

    trade_log : DataFrame from simulate_portfolio / simulate_buy_hold
                (columns 'Rebalance #', 'Date', 'Asset', 'Price (₹)', 'Units After', 'Target Weight (%)')
    prices    : the price table used for the run (Date index, one column per asset)
    """
    log = trade_log.sort_values(['Rebalance #', 'Date'], kind='stable')
    rows = [dict(asset=None, date=log['Date'].iloc[0], kind="SELL", price=float(amount), qty=-1.0, wtg=1.0, k=0)]
    held = {}                                                   # asset -> (units, weight) currently held
    for k, block in log.groupby('Rebalance #', sort=True):
        if k > 1:                                               # rebalance: sell everything first
            d = block['Date'].iloc[0]
            px = block.set_index('Asset')['Price (₹)']
            for a, (u, w) in held.items():
                rows.append(dict(asset=a, date=d, kind="SELL", price=float(px[a]), qty=-u, wtg=w, k=k))
            held = {}
        for _, r in block.iterrows():                           # then buy with this step's weights
            u = float(r['Units After'])
            if u > 1e-12:
                w = float(r['Target Weight (%)']) / 100
                rows.append(dict(asset=r['Asset'], date=r['Date'], kind="BUY", price=float(r['Price (₹)']),
                                 qty=u, wtg=w, k=int(k)))
                held[r['Asset']] = (u, w)
    last = prices.index[-1]
    for a, (u, w) in held.items():                              # close everything on the last day
        rows.append(dict(asset=a, date=last, kind="SELL", price=float(prices[a].iloc[-1]), qty=-u, wtg=w, k=None))
    return rows


def _write_decision(ws, r, d, block, k, n_ranked):
    """Columns L:R of one BUY row: the comparison that decided its weight (Different Weights)."""
    has = pd.notna(d['Price Then (₹)']) and pd.notna(d['Compare From'])
    first, last = min(block), max(block)
    if k == 1:
        how = "First buy: your own weight (no switching yet)"
    elif not has:
        how = "No price that far back: keeps your own weight"
    else:
        rk = int(d['Growth Rank'])
        tag = " (highest growth)" if rk == 1 else " (lowest growth)" if rk == n_ranked else ""
        how = (f"Rank {rk} of {n_ranked}{tag} → gets {d['New Weight (%)']:g}%. "
               "Highest growth = smallest weight, lowest growth = biggest")
    values = [pd.Timestamp(d['Compare From']).to_pydatetime() if has else None,
              float(d['Price Then (₹)']) if has else None,
              float(d['Price Now (₹)']) if pd.notna(d['Price Now (₹)']) else None,
              f'=IF(M{r}="","",N{r}/M{r}-1)',                                   # Growth
              f'=IF(O{r}="","",RANK(O{r},O${first}:O${last},0))',               # Rank, 1 = highest
              float(d['Your Weight (%)']) / 100,
              how]
    fmts = ["d-mmm-yy", "General", "General", "0.00%", "0", "0%", None]
    for c, (v, f) in enumerate(zip(values, fmts), start=12):
        cell = ws.cell(row=r, column=c, value=v)
        cell.font = F_BASE
        if f:
            cell.number_format = f


def build_ledger_workbook(trade_log, prices, amount, names, strategy_type="MF", strategy_name="SmartSwitch",
                          plan="Regular", decisions=None, lookback_label=None):
    """Excel bytes in the SmartSwitch ledger format.

    names          : {asset key: display name} (e.g. 'Gold' -> 'GoldBEES', 'MF:<fund>' -> '<fund>')
    decisions      : Different Weights only: the DataFrame from build_diff_schedule (how each weight was decided).
                     Adds the comparison columns L:R on every BUY row. None = ledger columns only.
    lookback_label : e.g. "1 Year", shown in the Compare From header.
    """
    wb = Workbook()
    ws = wb.active
    ws.title = "Ledger"
    headers, widths = list(HEADERS), list(WIDTHS)
    if decisions is not None:
        back = f" ({lookback_label} back)" if lookback_label else ""
        headers += [f"Compare From{back}", "Price on Compare Date", "Price on Buy Date", "Growth",
                    "Growth Rank (1 = highest)", "Your Weight", "How WTG was decided"]
        widths += [22, 20, 18, 10, 22, 12, 58]
    for c, (h, w) in enumerate(zip(headers, widths), start=1):
        cell = ws.cell(row=1, column=c, value=h)
        cell.font = F_HEAD
        ws.column_dimensions[cell.column_letter].width = w

    rows = ledger_rows(trade_log, prices, amount)
    dec = {}
    if decisions is not None:
        dec = {(int(d['Rebalance #']), d['Asset']): d for _, d in decisions.iterrows()}
    n_ranked = {}                                                   # rebalance # -> how many assets got a rank
    if decisions is not None:
        n_ranked = decisions.dropna(subset=['Growth Rank']).groupby('Rebalance #').size().to_dict()
    buy_rows = {}                                                   # rebalance # -> Excel rows of its BUYs
    for i, row in enumerate(rows):
        if row['kind'] == "BUY":
            buy_rows.setdefault(row['k'], []).append(i + 2)
    for i, row in enumerate(rows):
        r = i + 2
        a = row['asset']
        nse, google = ("CASH", "NSE:CASH") if a is None else asset_codes(a, names.get(a, a), plan)
        values = [nse, google, strategy_type, strategy_name, pd.Timestamp(row['date']).to_pydatetime(),
                  row['kind'], row['price'], row['qty'], row['wtg'],
                  f"=-G{r}*H{r}",                                   # Value  = −Price × Qty
                  f"=J{r}" if r == 2 else f"=K{r - 1}+J{r}"]        # Ledger = previous Ledger + Value
        fmts = [None, None, None, None, "d-mmm-yy", None, "General", "General", "0%", "General", "#,##0"]
        for c, (v, f) in enumerate(zip(values, fmts), start=1):
            cell = ws.cell(row=r, column=c, value=v)
            cell.font = F_BASE
            if f:
                cell.number_format = f
        if r > 2:                                                   # colour the Date: SELL yellow, BUY green
            ws.cell(row=r, column=5).fill = FILL_SELL if row['kind'] == "SELL" else FILL_BUY
        ws.cell(row=r, column=5).alignment = Alignment(horizontal="right")
        d = dec.get((row['k'], a)) if row['kind'] == "BUY" else None
        if d is not None:
            _write_decision(ws, r, d, buy_rows[row['k']], row['k'], n_ranked.get(row['k'], 0))

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:{ws.cell(row=1, column=len(headers)).column_letter}{ws.max_row}"
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()