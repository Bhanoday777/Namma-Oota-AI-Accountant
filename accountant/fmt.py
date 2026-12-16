"""Number and table formatting shared by the tools, the bot and the reports."""
from __future__ import annotations

import math

import pandas as pd


def _indian_group(int_part: str) -> str:
    if len(int_part) <= 3:
        return int_part
    head, tail = int_part[:-3], int_part[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    return ",".join(groups) + "," + tail


def inr(x, dp: int | None = None, sign: bool = False) -> str:
    """₹ with Indian digit grouping. Paise are shown only when the value has them."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    x = float(x)
    if dp is None:
        dp = 0 if abs(x - round(x)) < 0.005 else 2
    neg = x < 0
    s = f"{abs(x):.{dp}f}"
    ip, _, fp = s.partition(".")
    out = "₹" + _indian_group(ip) + (("." + fp) if fp else "")
    if neg:
        return "-" + out
    return ("+" + out) if sign and x > 0 else out


def num(x, dp: int = 0) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    s = f"{abs(float(x)):.{dp}f}"
    ip, _, fp = s.partition(".")
    return ("-" if float(x) < 0 else "") + _indian_group(ip) + (("." + fp) if fp else "")


def pct(x, dp: int = 1) -> str:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "–"
    return f"{x * 100:.{dp}f}%"


def d(ts) -> str:
    if ts is None or pd.isna(ts):
        return "–"
    return pd.Timestamp(ts).strftime("%d %b %Y").lstrip("0")


def dshort(ts) -> str:
    return pd.Timestamp(ts).strftime("%d %b").lstrip("0")


def text_table(df: pd.DataFrame, max_rows: int = 15, max_col: int = 22) -> str:
    """Plain monospace table (for Telegram <pre> blocks)."""
    if df is None or df.empty:
        return "(no rows)"
    show = df.head(max_rows).astype(str)
    cols = [str(c)[:max_col] for c in show.columns]
    cells = [[str(v)[:max_col] for v in row] for row in show.values.tolist()]
    widths = [max(len(c), *(len(r[i]) for r in cells)) for i, c in enumerate(cols)]

    def is_num(v: str) -> bool:
        t = v.replace("₹", "").replace(",", "").replace("%", "").replace("-", "").replace("+", "").replace(".", "")
        return t.isdigit()

    def line(vals):
        out = []
        for i, v in enumerate(vals):
            out.append(v.rjust(widths[i]) if is_num(v) else v.ljust(widths[i]))
        return "  ".join(out).rstrip()

    lines = [line(cols), "  ".join("-" * w for w in widths)]
    lines += [line(r) for r in cells]
    if len(df) > max_rows:
        lines.append(f"... {len(df) - max_rows} more rows (ask for the PDF for all)")
    return "\n".join(lines)
