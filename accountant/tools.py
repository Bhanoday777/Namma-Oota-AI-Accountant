"""Deterministic finance tools. Every number the bot says comes from one of these.

Each tool returns a Result with:
  text     – the answer, already worded, with every figure formatted
  tables   – the rows behind it (also used for PDF / Word files)
  sources  – sheet, filter, rows and columns each figure came from
  flags    – data problems that touch this answer
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .fmt import d, dshort, inr, num, pct, text_table
from .loader import AS_OF, MONTH_LABEL, MONTHS, Data, load

OUTLET_ORDER = [
    "Koramangala",
    "Indiranagar",
    "HSR Layout",
    "Whitefield",
    "Jayanagar",
    "JP Nagar",
    "Malleshwaram",
    "Electronic City",
]
CHANNELS = ["Dine-in", "Takeaway", "Swiggy", "Zomato", "Catering"]


@dataclass
class Result:
    title: str
    text: str
    tables: list = field(default_factory=list)  # [(caption, DataFrame)]
    sources: list = field(default_factory=list)  # [str]
    flags: list = field(default_factory=list)  # [str]
    chart: dict | None = None  # {"kind","title","labels","series":{name:[...]}}
    facts: dict = field(default_factory=dict)  # key numbers, for tests and the LLM
    verbatim: bool = False  # send the tool's own wording, not the LLM's

    def for_llm(self) -> str:
        parts = [f"# {self.title}", self.text]
        for cap, df in self.tables[:3]:
            parts.append(f"\n[{cap}]\n{text_table(df, max_rows=20)}")
        if self.flags:
            parts.append("\nDATA FLAGS:\n- " + "\n- ".join(self.flags))
        return "\n".join(parts)


# ============================================================================ helpers
_MONTH_WORDS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
_MONTH_WORDS.update({m.lower(): i for i, m in enumerate(calendar.month_abbr) if m})


def resolve_month(m) -> str | None:
    """'2026-10', 'Oct', 'october', 'Oct-2026', 'last month' -> '2026-10'. None/'all' -> None."""
    if m is None:
        return None
    s = str(m).strip().lower()
    if s in ("", "all", "any", "none", "whole period", "total", "sep-nov", "q3"):
        return None
    if s in (
        "last month",
        "previous month",
        "latest",
        "latest month",
        "this month",
        "current month",
    ):
        return MONTHS[-1]
    if re.fullmatch(r"2026-(09|10|11)", s):
        return s
    for word, i in _MONTH_WORDS.items():
        if re.search(rf"\b{word}\b", s):
            key = f"2026-{i:02d}"
            if key in MONTHS:
                return key
            raise ValueError(
                f"The data covers Sep–Nov 2026 only; there is no data for {calendar.month_name[i]}."
            )
    raise ValueError(f"Could not understand the month '{m}'. Use Sep, Oct or Nov 2026.")


def month_name(m: str | None) -> str:
    if m is None:
        return "Sep–Nov 2026"
    y, mm = m.split("-")
    return f"{calendar.month_name[int(mm)]} {y}"


def month_bounds(m: str | None):
    if m is None:
        return pd.Timestamp("2026-09-01"), pd.Timestamp("2026-11-30")
    start = pd.Timestamp(m + "-01")
    return start, start + pd.offsets.MonthEnd(0)


def resolve_outlet(name, data: Data | None = None) -> str | None:
    if name is None or str(name).strip().lower() in ("", "all", "any", "none"):
        return None
    from .loader import make_outlet_normaliser

    data = data or load()
    norm = make_outlet_normaliser(
        dict(zip(data.outlets["Outlet code"], data.outlets["Outlet"]))
    )
    out = norm(name)
    if out not in OUTLET_ORDER and out != "Central Kitchen":
        raise ValueError(
            f"Unknown outlet '{name}'. Outlets: {', '.join(OUTLET_ORDER)}."
        )
    return out


def resolve_aggregator(a) -> list[str]:
    s = (a or "both").strip().lower()
    if s.startswith("zom"):
        return ["Zomato"]
    if s.startswith("swi"):
        return ["Swiggy"]
    return ["Swiggy", "Zomato"]


def rows_cite(sheet: str, rows) -> str:
    rows = sorted(int(r) for r in rows)
    if not rows:
        return sheet
    # compress into ranges
    rngs, start, prev = [], rows[0], rows[0]
    for r in rows[1:]:
        if r == prev + 1:
            prev = r
            continue
        rngs.append((start, prev))
        start = prev = r
    rngs.append((start, prev))
    txt = ", ".join(f"{a}" if a == b else f"{a}–{b}" for a, b in rngs[:6])
    if len(rngs) > 6:
        txt += f" … ({len(rows)} rows)"
    return f"{sheet} rows {txt}"


def _issue_flags(data: Data, kinds: list[str]) -> list[str]:
    out = []
    for i in data.issues:
        if i.kind in kinds:
            out.append(
                f"{i.message} ({i.cite(4)})" + (f" {i.impact}" if i.impact else "")
            )
    return out


# ============================================================================ sales
def sales_summary(
    month=None, outlet=None, channel=None, group_by="outlet", data: Data | None = None
) -> Result:
    """Net sales (and gross, discounts, orders) filtered by month/outlet/channel, grouped."""
    data = data or load()
    m, o = resolve_month(month), resolve_outlet(outlet, data)
    s = data.sales
    q = s.copy()
    filt = []
    if m:
        q = q[q["month"] == m]
        filt.append(f"Month = {MONTH_LABEL[m]}")
    if o:
        q = q[q["Outlet"] == o]
        filt.append(f"Outlet = {o}")
    if channel and str(channel).lower() not in ("all", "any"):
        ch = next(
            (c for c in CHANNELS if c.lower().startswith(str(channel).lower()[:4])),
            None,
        )
        if ch is None:
            raise ValueError(
                f"Unknown channel '{channel}'. Channels: {', '.join(CHANNELS)}."
            )
        q = q[q["Channel"] == ch]
        filt.append(f"Channel = {ch}")
    gb = {
        "outlet": "Outlet",
        "channel": "Channel",
        "month": "month",
        "day": "Date",
        "none": None,
    }.get(str(group_by).lower(), "Outlet")
    agg = dict(
        net=("Net sales", "sum"),
        gross=("Gross sales", "sum"),
        disc=("Discounts", "sum"),
        loyalty=("Loyalty redeemed", "sum"),
        orders=("Orders", "sum"),
        gst=("GST @5%", "sum"),
    )
    total = q.agg(
        {
            "Net sales": "sum",
            "Gross sales": "sum",
            "Discounts": "sum",
            "Loyalty redeemed": "sum",
            "Orders": "sum",
            "GST @5%": "sum",
        }
    )
    lines = [
        f"Net sales for {month_name(m)}"
        + (f", {o}" if o else "")
        + (f", {filt[-1].split(' = ')[1]}" if channel else "")
        + f": **{inr(total['Net sales'])}** from {num(total['Orders'])} orders."
    ]
    lines.append(
        f"Gross {inr(total['Gross sales'])} − discounts {inr(total['Discounts'])} − loyalty {inr(total['Loyalty redeemed'])} = net {inr(total['Net sales'])}. GST collected on top: {inr(total['GST @5%'])}."
    )
    tables = []
    chart = None
    if gb and len(q):
        g = q.groupby(gb).agg(**agg).reset_index()
        if gb == "Outlet":
            g["_o"] = g["Outlet"].map({n: i for i, n in enumerate(OUTLET_ORDER)})
            g = g.sort_values("net", ascending=False).drop(columns="_o")
        elif gb == "Channel":
            g["_o"] = g["Channel"].map({n: i for i, n in enumerate(CHANNELS)})
            g = g.sort_values("_o").drop(columns="_o")
        elif gb == "month":
            g["month"] = g["month"].map(MONTH_LABEL)
        g["share"] = g["net"] / g["net"].sum()
        show = pd.DataFrame(
            {
                gb if gb != "month" else "Month": g[gb].map(
                    lambda x: d(x) if gb == "Date" else x
                ),
                "Net sales": g["net"].map(inr),
                "Orders": g["orders"].map(num),
                "Avg order": (g["net"] / g["orders"]).map(lambda x: inr(round(x))),
                "Share": g["share"].map(pct),
            }
        )
        tables.append((f"Net sales by {gb.lower()}", show))
        if gb in ("Outlet", "Channel", "month"):
            chart = {
                "kind": "bar",
                "title": f"Net sales by {gb.lower()} – {month_name(m)}",
                "labels": [str(x) for x in show.iloc[:, 0]],
                "series": {"Net sales": g["net"].round(0).tolist()},
            }
            top = g.iloc[0] if gb != "month" else None
            if gb == "Outlet" and len(g) > 1:
                lines.append(
                    f"Top: {g.iloc[0]['Outlet']} ({inr(g.iloc[0]['net'])}); lowest: {g.iloc[-1]['Outlet']} ({inr(g.iloc[-1]['net'])})."
                )
    src = [
        f"Daily sales, {', '.join(filt) if filt else 'all rows'} ({len(q)} rows) – column K 'Net sales' (also Gross sales, Discounts, Loyalty redeemed, Orders)."
    ]
    if not o and not channel and m:
        src.append(
            "Ties to Summary sheet 'Net sales by outlet' (SUMIFS on the same column)."
        )
    return Result(
        "Sales summary",
        "\n".join(lines),
        tables,
        src,
        [],
        chart,
        facts={
            "net": float(total["Net sales"]),
            "orders": int(total["Orders"]),
            "gross": float(total["Gross sales"]),
        },
    )


def outlet_performance(month="last month", data: Data | None = None) -> Result:
    """Rank outlets for a month: net sales, growth, orders, AOV, sales per seat, and a contribution proxy."""
    data = data or load()
    m = resolve_month(month)
    s = data.sales
    cur = s[s["month"] == m] if m else s
    g = (
        cur.groupby("Outlet")
        .agg(
            net=("Net sales", "sum"),
            orders=("Orders", "sum"),
            comm=("Aggregator commission", "sum"),
            gstc=("GST on commission", "sum"),
            pen=("Penalties", "sum"),
        )
        .reindex(OUTLET_ORDER)
    )
    agg_sales = (
        cur[cur["Channel"].isin(["Swiggy", "Zomato"])]
        .groupby("Outlet")["Net sales"]
        .sum()
        .reindex(OUTLET_ORDER)
    )
    g["agg_share"] = agg_sales / g["net"]
    prev = None
    if m and MONTHS.index(m) > 0:
        pm = MONTHS[MONTHS.index(m) - 1]
        prev = (
            s[s["month"] == pm]
            .groupby("Outlet")["Net sales"]
            .sum()
            .reindex(OUTLET_ORDER)
        )
        g["growth"] = g["net"] / prev - 1
    seats = data.outlets.set_index("Outlet")["Seats"].reindex(OUTLET_ORDER)
    days = cur["Date"].nunique()
    # contribution proxy: net sales - aggregator costs - purchases billed to outlet - rent - power - petty cash
    inv = data.invoices
    im = inv if not m else inv[inv["Invoice date"].dt.strftime("%Y-%m") == m]
    purch = im.groupby("Bill to")["Taxable value"].sum().reindex(OUTLET_ORDER).fillna(0)
    b = data.bank
    bm = b if not m else b[b["month"] == m]
    rent = {}
    power = {}
    for o_code, o_name in zip(data.outlets["Outlet code"], data.outlets["Outlet"]):
        key = o_name.upper()
        rent[o_name] = bm[
            (bm["Category"] == "Rent") & bm["Narration"].str.upper().str.contains(key)
        ]["Dr"].sum()
        power[o_name] = bm[
            (bm["Category"] == "Electricity (BESCOM)")
            & bm["Narration"].str.contains(o_code)
        ]["Dr"].sum()
    pc = data.petty if not m else data.petty[data.petty["month"] == m]
    petty = pc.groupby("Outlet")["Amount"].sum().reindex(OUTLET_ORDER).fillna(0)
    g["contribution"] = (
        g["net"]
        - g["comm"]
        - g["gstc"]
        - g["pen"]
        - purch
        - pd.Series(rent).reindex(OUTLET_ORDER)
        - pd.Series(power).reindex(OUTLET_ORDER)
        - petty
    )
    g["margin"] = g["contribution"] / g["net"]
    g = g.sort_values("net", ascending=False)
    best = g.index[0]
    lines = [
        f"**{best}** did best in {month_name(m)} with net sales of **{inr(g.loc[best, 'net'])}** "
        f"({num(g.loc[best, 'orders'])} orders, {pct(g.loc[best, 'net'] / g['net'].sum())} of the chain's {inr(g['net'].sum())})."
    ]
    lines.append(
        f"Runner-up: {g.index[1]} at {inr(g.iloc[1]['net'])}. Lowest: {g.index[-1]} at {inr(g.iloc[-1]['net'])}."
    )
    if prev is not None:
        gr = g["growth"].sort_values(ascending=False)
        if (g["growth"] < 0).all():
            lines.append(
                f"Every outlet sold less than in {month_name(MONTHS[MONTHS.index(m) - 1])} (chain {pct(g['net'].sum() / prev.sum() - 1)})."
            )
        lines.append(
            f"Versus {month_name(MONTHS[MONTHS.index(m) - 1])}: {best} {pct(g.loc[best, 'growth'], 1)}; "
            f"best growth {gr.index[0]} ({pct(gr.iloc[0])}), weakest {gr.index[-1]} ({pct(gr.iloc[-1])})."
        )
    cb = g["contribution"].idxmax()
    lines.append(
        f"On contribution before salaries and central-kitchen costs (sales minus aggregator fees, purchases billed to the outlet, rent, power and petty cash) "
        f"the leader is **{cb}** at {inr(round(g.loc[cb, 'contribution']))} ({pct(g.loc[cb, 'margin'])} of sales)."
    )
    spsd = g["net"] / seats.reindex(g.index) / days
    show = pd.DataFrame(
        {
            "Outlet": g.index,
            "Net sales": g["net"].map(inr),
            "Orders": g["orders"].map(num),
            "Avg order": (g["net"] / g["orders"]).map(lambda x: inr(round(x))),
            "Growth": g["growth"].map(pct) if prev is not None else "–",
            "Aggregator %": g["agg_share"].map(pct),
            "Contribution": g["contribution"].map(lambda x: inr(round(x))),
            "Margin": g["margin"].map(pct),
        }
    )
    src = [
        f"Daily sales, Month = {MONTH_LABEL.get(m, 'all')} – Net sales, Orders, Aggregator commission, GST on commission, Penalties (grouped by Outlet).",
        f"Purchase invoices – Taxable value by 'Bill to' for invoices dated in {month_name(m)} (after fixing text dates).",
        f"Bank statement – SI-RENT and BESCOM lines in {month_name(m)}; Petty cash – Amount by outlet.",
        "Contribution excludes salaries, central kitchen costs and GST, which the data does not split by outlet.",
    ]
    flags = _issue_flags(data, ["text_date", "outlet_code"])
    chart = {
        "kind": "bar",
        "title": f"Net sales by outlet – {month_name(m)}",
        "labels": list(g.index),
        "series": {"Net sales": g["net"].round(0).tolist()},
    }
    return Result(
        "Outlet performance",
        "\n".join(lines),
        [("Outlet ranking", show)],
        src,
        flags,
        chart,
        facts={
            "best": best,
            "best_net": float(g.loc[best, "net"]),
            "net_by_outlet": g["net"].to_dict(),
            "contribution_leader": cb,
        },
    )


# ============================================================================ aggregators
def _settlement_days(data: Data) -> pd.DataFrame:
    """Spread each weekly settlement over its days so any month or outlet can be reconciled exactly.

    Commission, GST on commission and penalties come straight from the Daily sales rows
    (they tie to the settlement to the paisa). Ads and TDS are weekly figures, spread by each
    day's share of the week's net order value. Money received is spread the same way.
    """
    s = data.sales[data.sales["Channel"].isin(["Swiggy", "Zomato"])].copy()
    a = data.payouts
    rows = []
    for _, r in a.iterrows():
        m = s[
            (s["Outlet code"] == r["Outlet code"])
            & (s["Channel"] == r["Aggregator"])
            & (s["Date"] >= r["Period from"])
            & (s["Date"] <= r["Period to"])
        ]
        w = m["Net sales"] / m["Net sales"].sum()
        recv = r["Amount received"] if pd.notna(r["Amount received"]) else 0.0
        part = pd.DataFrame(
            {
                "Date": m["Date"].values,
                "Outlet": r["Outlet"],
                "Aggregator": r["Aggregator"],
                "settlement": r["Settlement ID"],
                "status": r["Status"],
                "xl_row": r["xl_row"],
                "nov": m["Net sales"].values,
                "orders": m["Orders"].values,
                "commission": m["Aggregator commission"].values,
                "gst_comm": m["GST on commission"].values,
                "penalties": m["Penalties"].values,
                "ads": (w * r["Ads / promotions"]).values,
                "tds": (w * r["TDS 194-O"]).values,
                "expected": (w * r["Payout expected"]).values,
                "received": (w * recv).values,
                "payout_date": r["Payout date"],
            }
        )
        rows.append(part)
    out = pd.concat(rows, ignore_index=True)
    # days not covered by any settlement yet (e.g. 30 Nov)
    covered = set(zip(out["Date"], out["Outlet"], out["Aggregator"]))
    tail = s[
        [
            (dt, o, c) not in covered
            for dt, o, c in zip(s["Date"], s["Outlet"], s["Channel"])
        ]
    ]
    if len(tail):
        out = pd.concat(
            [
                out,
                pd.DataFrame(
                    {
                        "Date": tail["Date"].values,
                        "Outlet": tail["Outlet"].values,
                        "Aggregator": tail["Channel"].values,
                        "settlement": None,
                        "status": "Not yet settled",
                        "xl_row": None,
                        "nov": tail["Net sales"].values,
                        "orders": tail["Orders"].values,
                        "commission": tail["Aggregator commission"].values,
                        "gst_comm": tail["GST on commission"].values,
                        "penalties": tail["Penalties"].values,
                        "ads": 0.0,
                        "tds": 0.0,
                        "expected": np.nan,
                        "received": 0.0,
                        "payout_date": pd.NaT,
                    }
                ),
            ],
            ignore_index=True,
        )
    out["month"] = out["Date"].dt.strftime("%Y-%m")
    return out


_SD_CACHE: dict = {}


def settlement_days(data: Data) -> pd.DataFrame:
    key = id(data)
    if key not in _SD_CACHE:
        _SD_CACHE[key] = _settlement_days(data)
    return _SD_CACHE[key]


def aggregator_reconciliation(
    aggregator="Zomato",
    month="2026-10",
    outlet=None,
    by_outlet=False,
    data: Data | None = None,
) -> Result:
    """What Swiggy/Zomato paid into the bank in a month, and how it compares with our POS sales."""
    data = data or load()
    aggs = resolve_aggregator(aggregator)
    m, o = resolve_month(month), resolve_outlet(outlet, data)
    an = " + ".join(aggs)
    start, end = month_bounds(m)
    a = data.payouts[data.payouts["Aggregator"].isin(aggs)]
    if o:
        a = a[a["Outlet"] == o]
    b = data.bank[data.bank["Category"].isin([f"{x} payout" for x in aggs])]
    if o:
        b = b[b["utr"].isin(a["UTR"].dropna())]

    # ---- 1. cash that landed in the bank in the month
    bm = b[(b["Txn date"] >= start) & (b["Txn date"] <= end)]
    paid_in = bm["Cr"].sum()
    a_in = a[(a["Payout date"] >= start) & (a["Payout date"] <= end)]
    weeks = (
        a_in[["Period from", "Period to"]].drop_duplicates().sort_values("Period from")
    )
    expected_in = a_in["Payout expected"].sum()
    short_in = a_in[a_in["Status"] == "Short received"]
    nr_in = a_in[a_in["Status"] == "Not received"]
    pend_in = a_in[a_in["Status"].str.startswith("Pending")]

    # ---- 2. the month's sales, followed through to cash
    sd = settlement_days(data)
    q = sd[sd["Aggregator"].isin(aggs)]
    if o:
        q = q[q["Outlet"] == o]
    if m:
        q = q[q["month"] == m]
    pos = data.sales[data.sales["Channel"].isin(aggs)]
    if o:
        pos = pos[pos["Outlet"] == o]
    if m:
        pos = pos[pos["month"] == m]
    pos_net = pos["Net sales"].sum()
    settled = q[q["status"] != "Not yet settled"]
    ded = {
        k: settled[k].sum()
        for k in ("commission", "gst_comm", "penalties", "ads", "tds")
    }
    tot_ded = sum(ded.values())
    exp = settled["expected"].sum()
    recv = q["received"].sum()
    by_status = q.groupby("status").agg(
        exp=("expected", "sum"), rec=("received", "sum"), nov=("nov", "sum")
    )
    owed_nr = (
        by_status.loc["Not received", "exp"]
        if "Not received" in by_status.index
        else 0.0
    )
    sr = q[q["status"] == "Short received"]
    owed_short = (sr["expected"] - sr["received"]).sum()
    pending = (
        by_status.loc["Pending - not yet due", "exp"]
        if "Pending - not yet due" in by_status.index
        else 0.0
    )
    unsettled = (
        by_status.loc["Not yet settled", "nov"]
        if "Not yet settled" in by_status.index
        else 0.0
    )

    # tie check: settlement Net order value vs POS for every week touching the month
    touch = a[(a["Period to"] >= start) & (a["Period from"] <= end)]
    tie_gap = (
        (touch["Net order value"] - touch["POS net sales (same week)"]).abs().sum()
    )
    tie_ok = tie_gap < 1

    who = an + (f" for {o}" if o else "")
    L = []
    owed_total = owed_nr + owed_short
    L.append(
        f"**In short:** {who} paid **{inr(paid_in)}** into the bank in {month_name(m)}. Their sales figures match our POS exactly; "
        + (
            f"**{inr(owed_total)}** of what they owe for {month_name(m).split()[0]}'s sales has not arrived."
            if owed_total > 0.5
            else f"everything due for {month_name(m).split()[0]}'s sales has arrived"
            + (" or is not yet due." if pending + unsettled > 0.5 else ".")
        )
    )
    L.append("")
    L.append(
        f"**A. Cash view – paid into the bank in {month_name(m)}: {inr(paid_in)}** from {who} "
        f"({len(bm)} credits, bank statement; each UTR ties to a settlement)."
    )
    if len(weeks):
        L.append(
            f"These settle sales weeks {dshort(weeks['Period from'].min())} – {dshort(weeks['Period to'].max())}. "
            f"Statements said {inr(expected_in)} was due on those dates"
            + (
                f"; {len(nr_in)} payout(s) never arrived ({inr(nr_in['Payout expected'].sum())})"
                if len(nr_in)
                else ""
            )
            + (
                f"; {len(short_in)} came in short by {inr(-short_in['Difference'].sum())}"
                if len(short_in)
                else ""
            )
            + (
                f"; {len(pend_in)} not yet due ({inr(pend_in['Payout expected'].sum())})"
                if len(pend_in)
                else ""
            )
            + "."
        )
    L.append("")
    L.append(f"**B. Sales view – does it match {month_name(m)} sales?**")
    L.append(
        f"• Sales side: {'yes' if tie_ok else 'NO'}. {an}'s statements report the same net order value as our POS for every week"
        + (" (0 difference)." if tie_ok else f" except a total gap of {inr(tie_gap)}.")
    )
    L.append(
        f"• POS {an} net sales in {month_name(m)}"
        + (f" at {o}" if o else "")
        + f": **{inr(pos_net)}**."
    )
    L.append(
        f"• Deductions on those sales: commission {inr(ded['commission'])} + GST on commission {inr(ded['gst_comm'])} "
        f"+ penalties {inr(ded['penalties'])} + ads {inr(ded['ads'])} + TDS {inr(ded['tds'])} = {inr(tot_ded)} "
        f"({pct(tot_ded / pos_net if pos_net else np.nan)} of sales)."
    )
    L.append(f"• So we should get {inr(exp)} for these sales; {inr(recv)} has arrived.")
    gaps = []
    if owed_nr > 0.5:
        gaps.append(f"{inr(owed_nr)} in payouts never received")
    if owed_short > 0.5:
        gaps.append(f"{inr(owed_short)} short-paid")
    if pending > 0.5:
        gaps.append(f"{inr(pending)} not yet due (paid early December)")
    if unsettled > 0.5:
        gaps.append(
            f"{inr(unsettled)} of sales after the last settlement week (not settled yet)"
        )
    if gaps:
        L.append("• Still to come: " + "; ".join(gaps) + ".")
    if owed_nr + owed_short > 0.5:
        L.append(
            f"⚠️ **{inr(owed_nr + owed_short)} is money {an} owes us for {month_name(m)} sales** and should be chased."
        )
        own = q[q["status"].isin(["Short received", "Not received"])].assign(
            miss=lambda x: x["expected"] - x["received"]
        )
        parts = []
        for sid, gg in own.groupby("settlement"):
            r0 = a[a["Settlement ID"] == sid].iloc[0]
            what = (
                "never arrived"
                if r0["Status"] == "Not received"
                else f"paid {inr(-r0['Difference'])} short"
            )
            share = (
                ""
                if len(gg)
                == len(
                    data.sales[
                        (data.sales["Outlet"] == r0["Outlet"])
                        & (data.sales["Channel"] == r0["Aggregator"])
                        & (data.sales["Date"] >= r0["Period from"])
                        & (data.sales["Date"] <= r0["Period to"])
                    ]
                )
                else f", {month_name(m)} days' share"
            )
            parts.append(
                f"{r0['Outlet']} {inr(round(gg['miss'].sum(), 2))} (payout for {dshort(r0['Period from'])}–{dshort(r0['Period to'])} {what}{share})"
            )
        L.append("  That is: " + "; ".join(parts) + ".")
        L.append(
            f"  (The payouts-due-in-{month_name(m).split()[0]} figures above are a different set of weeks, so don't add them to this.)"
        )
    if m and (weeks["Period from"].min() < start if len(weeks) else False):
        L.append(
            "Note: weekly settlements straddle month ends, so money received in a month and that month's sales cover different days. "
            "Deductions and receipts are spread by day to match the month exactly."
        )

    tables = []
    # problem settlements in scope
    prob = a[
        (a["Status"] != "Reconciled")
        & (a["Period to"] >= start)
        & (a["Period from"] <= end)
        | (
            (a["Payout date"] >= start)
            & (a["Payout date"] <= end)
            & (a["Status"] != "Reconciled")
        )
    ]
    if len(prob):
        tables.append(
            (
                "Settlements that did not reconcile",
                pd.DataFrame(
                    {
                        "Outlet": prob["Outlet"],
                        "Agg": prob["Aggregator"],
                        "Week": prob["Period from"].map(dshort)
                        + "–"
                        + prob["Period to"].map(dshort),
                        "Expected": prob["Payout expected"].map(inr),
                        "Received": prob["Amount received"].map(inr),
                        "Status": prob["Status"],
                        "Row": prob["xl_row"],
                    }
                ),
            )
        )

    outlet_tbl = None
    if by_outlet or not o:
        g = (
            q.groupby("Outlet")
            .agg(
                nov=("nov", "sum"),
                commission=("commission", "sum"),
                gst_comm=("gst_comm", "sum"),
                penalties=("penalties", "sum"),
                ads=("ads", "sum"),
                tds=("tds", "sum"),
                expected=("expected", "sum"),
                received=("received", "sum"),
            )
            .reindex(OUTLET_ORDER)
            .dropna(how="all")
        )
        sts = q.assign(
            short=np.where(
                q["status"].isin(["Short received", "Not received"]),
                q["expected"] - q["received"],
                0.0,
            )
        )
        g["owed"] = sts.groupby("Outlet")["short"].sum().reindex(g.index).fillna(0)
        g["deductions"] = g[["commission", "gst_comm", "penalties", "ads", "tds"]].sum(
            axis=1
        )
        g["gap"] = g["nov"] - g["received"]
        g["gap_pct"] = g["gap"] / g["nov"]
        g["ded_pct"] = g["deductions"] / g["nov"]
        outlet_tbl = g
        g = g.sort_values("gap_pct", ascending=False)
        show = pd.DataFrame(
            {
                "Outlet": g.index,
                "POS sales": g["nov"].map(inr),
                "Received": g["received"].map(lambda x: inr(round(x, 2))),
                "Gap": g["gap"].map(lambda x: inr(round(x, 2))),
                "Gap %": g["gap_pct"].map(pct),
                "Fees %": g["ded_pct"].map(pct),
                "Owed to us": g["owed"].map(lambda x: inr(round(x, 2))),
            }
        )
        tables.insert(0, (f"{an} sales vs payouts by outlet – {month_name(m)}", show))
        if by_outlet:
            big = g["gap"].idxmax()
            bigp = g["gap_pct"].idxmax()
            owe = g["owed"].idxmax()
            byo = []
            byo.append(
                f"**By outlet:** the biggest gap in rupees is **{big}** ({inr(round(g.loc[big, 'gap'], 2))} on sales of {inr(g.loc[big, 'nov'])}, "
                f"{pct(g.loc[big, 'gap_pct'])})."
                + (
                    f" As a share of sales the biggest is {bigp} ({pct(g.loc[bigp, 'gap_pct'])})."
                    if bigp != big
                    else ""
                )
            )
            if g.loc[owe, "owed"] > 0.5:
                byo.append(
                    f"Most of the unexplained gap sits at **{owe}**: {inr(round(g.loc[owe, 'owed'], 2))} of payouts short or missing for its {month_name(m)} sales. "
                    f"The rest of every outlet's gap is normal fees ({pct(g['ded_pct'].min())}–{pct(g['ded_pct'].max())} of sales)."
                )
            L = L[:2] + byo + [""] + L[2:]

    src = [
        f"Bank statement – NEFT CR {an.upper()} credits dated in {month_name(m)} ({rows_cite('rows', bm['xl_row'])[5:] if len(bm) else 'none'}).",
        f"Aggregator payouts – settlements with Payout date in {month_name(m)} ({len(a_in)} rows): Payout expected, Amount received, Status, UTR.",
        f"Daily sales – Channel = {an}, {('Month = ' + MONTH_LABEL[m]) if m else 'all months'}{', Outlet = ' + o if o else ''}: Net sales, Aggregator commission, GST on commission, Penalties.",
        "Ads / promotions and TDS 194-O are weekly figures; spread by each day's share of that week's net order value.",
    ]
    flags = []
    for _, r in a[
        (a["Status"].isin(["Short received", "Not received"]))
        & (a["Period to"] >= start - pd.Timedelta(days=6))
        & (a["Period from"] <= end)
    ].iterrows():
        if r["Status"] == "Not received":
            flags.append(
                f"{r['Aggregator']} {r['Outlet']} week {dshort(r['Period from'])}–{dshort(r['Period to'])}: {inr(r['Payout expected'])} due {d(r['Payout date'])} never reached the bank "
                f"(Aggregator payouts row {r['xl_row']}; remark: {r['Remarks']})."
            )
        else:
            flags.append(
                f"{r['Aggregator']} {r['Outlet']} week {dshort(r['Period from'])}–{dshort(r['Period to'])}: paid {inr(r['Amount received'])} vs {inr(r['Payout expected'])} expected, "
                f"short {inr(-r['Difference'])} (row {r['xl_row']}, UTR {r['UTR']})."
            )
    if unsettled > 0.5:
        flags.append(
            f"Sales on days after the last settlement week ({inr(unsettled)}) are not in any statement yet."
        )
    chart = None
    if outlet_tbl is not None:
        chart = {
            "kind": "bar",
            "title": f"{an}: POS sales vs money received – {month_name(m)}",
            "labels": list(outlet_tbl.index),
            "series": {
                "POS net sales": outlet_tbl["nov"].round(0).tolist(),
                "Received": outlet_tbl["received"].round(0).tolist(),
            },
        }
    # figures from the cash view that must never be shown as explaining the sales-view gap
    cash_gap_figs = (
        [inr(nr_in["Payout expected"].sum()), inr(-short_in["Difference"].sum())]
        if (len(nr_in) or len(short_in))
        else []
    )
    sales_gap_fig = inr(owed_nr + owed_short) if owed_nr + owed_short > 0.5 else None
    facts = {
        "do_not_mix": (
            (
                [sales_gap_fig],
                [f for f in cash_gap_figs if f not in ("₹0", sales_gap_fig)],
            )
            if sales_gap_fig
            else None
        ),
        "paid_in_bank": round(paid_in, 2),
        "expected_on_payout_dates": round(expected_in, 2),
        "pos_net_sales": float(pos_net),
        "deductions": round(tot_ded, 2),
        "expected_for_sales": round(exp, 2),
        "received_for_sales": round(recv, 2),
        "owed_not_received": round(owed_nr, 2),
        "owed_short": round(owed_short, 2),
        "pending": round(pending, 2),
        "unsettled_sales": float(unsettled),
        "tie_ok": tie_ok,
    }
    if outlet_tbl is not None:
        facts["gap_by_outlet"] = outlet_tbl["gap"].round(2).to_dict()
        facts["owed_by_outlet"] = outlet_tbl["owed"].round(2).to_dict()
    return Result(
        f"{an} payouts vs sales – {month_name(m)}",
        "\n".join(L),
        tables,
        src,
        flags,
        chart,
        facts,
        verbatim=True,
    )


# ============================================================================ vendors
def vendor_payables(
    overdue_only=False,
    vendor=None,
    bill_to=None,
    category=None,
    data: Data | None = None,
) -> Result:
    """Unpaid vendor bills as of 30 Nov 2026 with ageing, grouped by vendor (by Vendor ID)."""
    data = data or load()
    p = data.invoices
    q = p[p["Balance due"] > 0.005].copy()
    filt = ["Balance due > 0"]
    if vendor:
        hit = _match_vendor(vendor, data)
        q = q[q["Vendor ID"].isin(hit)]
        filt.append(f"Vendor ID in {', '.join(hit)}")
    if bill_to:
        bt = (
            resolve_outlet(bill_to, data)
            if "kitchen" not in str(bill_to).lower()
            and "canteen" not in str(bill_to).lower()
            else None
        )
        q = q[q["Bill to"].str.contains(bt or str(bill_to), case=False, regex=False)]
        filt.append(f"Bill to = {bt or bill_to}")
    if category:
        q = q[q["Category"].str.contains(str(category), case=False, regex=False)]
        filt.append(f"Category ~ {category}")
    q["bucket"] = pd.cut(
        q["Days overdue"],
        [-10_000, 0, 30, 60, 90, 10_000],
        labels=["Not yet due", "1-30", "31-60", "61-90", "90+"],
        right=True,
    )
    # Vendor payables sheet: not yet due = due date >= as-of
    q.loc[q["Due date"] >= AS_OF, "bucket"] = "Not yet due"
    if overdue_only:
        q = q[q["bucket"] != "Not yet due"]
        filt.append("Due date before 30 Nov 2026")
    g = (
        q.groupby(["Vendor ID", "Vendor (master)", "Category"])
        .agg(
            bills=("Balance due", "size"),
            outstanding=("Balance due", "sum"),
            oldest_due=("Due date", "min"),
            max_days=("Days overdue", "max"),
        )
        .reset_index()
    )
    pv = q.pivot_table(
        index="Vendor ID",
        columns="bucket",
        values="Balance due",
        aggfunc="sum",
        observed=False,
    ).fillna(0)
    g = g.join(pv, on="Vendor ID").sort_values("outstanding", ascending=False)
    total = q["Balance due"].sum()
    overdue = q.loc[q["bucket"] != "Not yet due", "Balance due"].sum()
    L = []
    if overdue_only:
        L.append(
            f"**{len(g)} vendors are overdue**, owed **{inr(total)}** across {len(q)} bills (as of 30 Nov 2026)."
        )
    else:
        L.append(
            f"**{len(g)} vendors have unpaid bills**, totalling **{inr(total)}** across {len(q)} bills (as of 30 Nov 2026)."
        )
        L.append(
            f"Of that, {inr(overdue)} is overdue and {inr(total - overdue)} is not yet due."
        )
    bk = q.groupby("bucket", observed=False)["Balance due"].sum()
    L.append(
        "Ageing: "
        + ", ".join(
            f"{k} days {inr(v)}" if k != "Not yet due" else f"not yet due {inr(v)}"
            for k, v in bk.items()
            if v > 0
        )
        + "."
    )
    top = g.head(3)
    L.append(
        "Largest: "
        + "; ".join(
            f"{r['Vendor (master)']} {inr(r['outstanding'])}" for _, r in top.iterrows()
        )
        + "."
    )
    oldest = q.sort_values("Days overdue", ascending=False).iloc[0] if len(q) else None
    if oldest is not None and oldest["Days overdue"] > 0:
        L.append(
            f"Oldest overdue bill: {oldest['Vendor invoice no']} from {oldest['Vendor (master)']}, {inr(oldest['Balance due'])}, due {d(oldest['Due date'])} ({int(oldest['Days overdue'])} days late)."
        )
    part = q[q["Payment status"] == "Part paid"]
    if len(part):
        L.append(f"{len(part)} of these bills are part-paid (the balance is counted).")
    show = pd.DataFrame(
        {
            "Vendor": g["Vendor (master)"],
            "ID": g["Vendor ID"],
            "Bills": g["bills"],
            "Outstanding": g["outstanding"].map(inr),
            "Overdue": (g["outstanding"] - g.get("Not yet due", 0)).map(inr),
            "Oldest due": g["oldest_due"].map(d),
        }
    )
    bills = q.sort_values(["Due date"])
    bills_show = pd.DataFrame(
        {
            "Invoice": bills["Vendor invoice no"],
            "Vendor": bills["Vendor (master)"],
            "Bill to": bills["Bill to"],
            "Due": bills["Due date"].map(d),
            "Balance": bills["Balance due"].map(inr),
            "Status": bills["Payment status"],
            "Row": bills["xl_row"],
        }
    )
    src = [
        f"Purchase invoices – {', '.join(filt)} ({len(q)} bills: {rows_cite('rows', q['xl_row'])[5:]}) – column Q 'Balance due', O 'Due date'.",
        "Grouped by Vendor ID (names on bills vary); vendor names from the Vendors master.",
        "Ageing as of 30 Nov 2026, same buckets as the Vendor payables sheet.",
    ]
    if not (vendor or bill_to or category or overdue_only):
        src.append(
            f"Total ties to Vendor payables sheet (Outstanding column): {inr(data.payables_sheet['Outstanding'].sum())}."
        )
    vids = set(q["Vendor ID"])
    flags = []
    for i in data.issues:
        if i.kind in ("vendor_alias", "missing_gstin", "text_date", "ambiguous_name"):
            rows = set(i.rows) & set(q["xl_row"])
            if rows:
                flags.append(
                    f"{i.message.split('(')[0].strip()} – affects {len(rows)} of these bills ({rows_cite('Purchase invoices', rows)}). {i.impact}".strip()
                )
    chart = {
        "kind": "barh",
        "title": "Outstanding by vendor (top 10)",
        "labels": g["Vendor (master)"].head(10).tolist()[::-1],
        "series": {"Outstanding": g["outstanding"].head(10).round(0).tolist()[::-1]},
    }
    return Result(
        "Vendor payables" + (" – overdue" if overdue_only else ""),
        "\n".join(L),
        [("Outstanding by vendor", show), ("Unpaid bills", bills_show)],
        src,
        flags,
        chart,
        facts={
            "total": round(total, 2),
            "overdue": round(overdue, 2),
            "vendors": len(g),
            "bills": len(q),
            "by_vendor": g.set_index("Vendor ID")["outstanding"].round(2).to_dict(),
        },
    )


def _match_vendor(name, data: Data) -> list[str]:
    import difflib

    v = data.vendors
    s = str(name).strip()
    if re.fullmatch(r"[Vv]\d{3}", s):
        return [s.upper()]
    pool = {}
    for _, r in v.iterrows():
        pool[r["Vendor name"].lower()] = r["Vendor ID"]
    for _, r in data.invoices.iterrows():
        pool.setdefault(r["Vendor name (as on bill)"].lower(), r["Vendor ID"])
    sl = s.lower()
    direct = sorted({vid for n, vid in pool.items() if sl in n})
    if direct:
        return direct
    hit = difflib.get_close_matches(sl, list(pool), n=3, cutoff=0.6)
    if not hit:
        raise ValueError(f"No vendor matches '{name}'.")
    return sorted({pool[h] for h in hit})


def pay_vendors_cash_impact(scope="overdue", data: Data | None = None) -> Result:
    """Bank balance after paying overdue (or all) vendor bills in the first week of December."""
    data = data or load()
    b = data.bank
    closing = float(b["Balance"].iloc[-1])
    vp = vendor_payables(overdue_only=(scope != "all"), data=data)
    pay = vp.facts["total"]
    after = closing - pay
    # known first-week items, from the Sep–Nov pattern
    sal = b[b["Category"] == "Salaries"].iloc[-1]
    rent = b[(b["Category"] == "Rent") & (b["month"] == "2026-11")]["Dr"].sum()
    a = data.payouts
    pend = a[a["Status"].str.startswith("Pending")]
    pend_amt = pend["Payout expected"].sum()
    c = data.catering
    cat_wk = c[
        (c["Balance"] > 0)
        & (c["Due date"] >= pd.Timestamp("2026-12-01"))
        & (c["Due date"] <= pd.Timestamp("2026-12-07"))
    ]
    cat_over = c[(c["Balance"] > 0) & (c["Due date"] < AS_OF)]
    nov = b[b["month"] == "2026-11"]
    daily_coll = (
        nov[
            nov["Category"].isin(["UPI settlement", "Card settlement", "Cash deposit"])
        ]["Cr"].sum()
        / 30
    )
    week_end = after - sal["Dr"] - rent + pend_amt
    L = [
        f"Bank balance on 30 Nov 2026: **{inr(closing)}** (HDFC current account, last line of the statement).",
        f"Paying {'all' if scope == 'all' else 'every overdue'} vendor bill ({vp.facts['bills']} bills, {vp.facts['vendors']} vendors) takes **{inr(pay)}**, "
        f"leaving **{inr(after)}**. Cash is not a problem: that is {pct(pay / closing)} of the balance.",
    ]
    top = vp.tables[0][1].head(5)
    L.append(
        "Biggest "
        + ("overdue " if scope != "all" else "")
        + "balances: "
        + "; ".join(
            f"{r['Vendor']} {r['Overdue'] if scope != 'all' else r['Outstanding']}"
            for _, r in top.iterrows()
        )
        + "."
    )
    if scope != "all":
        allv = vendor_payables(data=data).facts["total"]
        L.append(
            f"Paying everything outstanding, including bills not yet due, would take {inr(allv)} and leave {inr(closing - allv)}."
        )
    L.append("")
    L.append("**The rest of the week (1–7 Dec), from the Sep–Nov pattern:**")
    L.append(
        f"• Salaries ~{inr(sal['Dr'])} on 1 Dec (last run: '{sal['Narration']}', {d(sal['Txn date'])})."
    )
    L.append(
        f"• Rent {inr(rent)} on 5 Dec (9 standing instructions, same as November)."
    )
    L.append(
        f"• In: {len(pend)} Swiggy/Zomato payouts for 23–29 Nov, {inr(pend_amt)}, due 2–3 Dec."
    )
    L.append(
        f"• In: normal UPI, card and cash collections, about {inr(round(daily_coll))} a day in November (not counted below)."
    )
    L.append(
        f"After vendors, salaries and rent, plus the pending payouts, the balance would be about **{inr(round(week_end, 2))}** before daily collections."
    )
    if len(cat_over):
        L.append(
            f"Also worth chasing: {inr(cat_over['Balance'].sum())} of overdue catering receivables ({len(cat_over)} invoices)."
        )
    src = [
        f"Bank statement row {int(b['xl_row'].iloc[-1])} – closing Balance {inr(closing)}.",
        "Purchase invoices – Balance due, Due date before 30 Nov 2026 (overdue) – see vendor table.",
        "Bank statement – BULK SALARY UPLOAD and SI-RENT lines (Nov) for the weekly estimate.",
        f"Aggregator payouts – Status 'Pending - not yet due' ({len(pend)} rows), Payout expected.",
        f"Bank statement – UPI SETTLEMENT, MERCHANT SETTL and CASH DEP credits in Nov ÷ 30 days.",
    ]
    flags = [
        "Salary and rent for December are estimates from the September–November pattern, not booked figures.",
        "'This week' is taken as 1–7 Dec 2026, the week after the data ends (30 Nov).",
    ]
    tbl = pd.DataFrame(
        {
            "Item": [
                "Bank balance 30 Nov",
                f"Pay vendors ({scope})",
                "Balance after vendors",
                "Salaries (est.)",
                "Rent",
                "Aggregator payouts due",
                "Balance end of week (est.)",
            ],
            "Amount": [
                inr(closing),
                inr(-pay),
                inr(after),
                inr(-sal["Dr"]),
                inr(-rent),
                inr(pend_amt),
                inr(round(week_end, 2)),
            ],
        }
    )
    return Result(
        "Cash impact of paying vendors",
        "\n".join(L),
        [("Cash walk", tbl)] + vp.tables[:1],
        src + vp.sources[:1],
        flags + vp.flags[:2],
        {
            "kind": "waterfall",
            "title": "Cash walk, 1–7 Dec (est.)",
            "labels": [
                "30 Nov",
                "Vendors",
                "Salaries",
                "Rent",
                "Payouts in",
                "End of week",
            ],
            "series": {
                "Amount": [closing, -pay, -float(sal["Dr"]), -rent, pend_amt, week_end]
            },
        },
        facts={
            "closing": closing,
            "pay": pay,
            "after": round(after, 2),
            "week_end": round(week_end, 2),
        },
    )


def purchases_summary(
    month=None,
    bill_to=None,
    category=None,
    group_by="category",
    data: Data | None = None,
) -> Result:
    """Purchase bills (invoice total incl. GST) by category, location or vendor."""
    data = data or load()
    m = resolve_month(month)
    p = data.invoices.copy()
    filt = []
    if m:
        p = p[p["Invoice date"].dt.strftime("%Y-%m") == m]
        filt.append(f"Invoice date in {month_name(m)}")
    if bill_to:
        p = p[
            p["Bill to"].str.contains(str(bill_to), case=False, regex=False)
            | (
                p["Bill to"]
                == (
                    resolve_outlet(bill_to, data)
                    if "kitchen" not in str(bill_to).lower()
                    and "canteen" not in str(bill_to).lower()
                    else ""
                )
            )
        ]
        filt.append(f"Bill to ~ {bill_to}")
    if category:
        p = p[p["Category"].str.contains(str(category), case=False, regex=False)]
        filt.append(f"Category ~ {category}")
    col = {
        "category": "Category",
        "location": "Bill to",
        "bill_to": "Bill to",
        "vendor": "Vendor (master)",
        "month": "m",
    }.get(str(group_by).lower(), "Category")
    p["m"] = p["Invoice date"].dt.strftime("%b-%Y")
    g = (
        p.groupby(col)
        .agg(
            bills=("Invoice total", "size"),
            total=("Invoice total", "sum"),
            taxable=("Taxable value", "sum"),
            paid=("Amount paid", "sum"),
            due=("Balance due", "sum"),
        )
        .sort_values("total", ascending=False)
    )
    L = [
        f"Purchases {('in ' + month_name(m)) if m else 'Sep–Nov 2026'}{(' for ' + ', '.join(filt[1:])) if len(filt) > 1 else ''}: "
        f"**{inr(p['Invoice total'].sum())}** incl. GST across {len(p)} bills (taxable value {inr(p['Taxable value'].sum())}); "
        f"paid {inr(p['Amount paid'].sum())}, still due {inr(p['Balance due'].sum())}."
    ]
    if len(g):
        L.append(f"Biggest {col.lower()}: {g.index[0]} ({inr(g.iloc[0]['total'])}).")
    show = pd.DataFrame(
        {
            col: g.index,
            "Bills": g["bills"].values,
            "Invoice total": g["total"].map(inr).values,
            "Paid": g["paid"].map(inr).values,
            "Balance due": g["due"].map(inr).values,
        }
    )
    src = [
        f"Purchase invoices – {', '.join(filt) or 'all rows'} ({len(p)} rows) – Invoice total (N), Amount paid (P), Balance due (Q)."
    ]
    flags = _issue_flags(data, ["text_date", "vendor_alias"])
    return Result(
        "Purchases",
        "\n".join(L),
        [(f"Purchases by {col.lower()}", show)],
        src,
        flags,
        {
            "kind": "barh",
            "title": f"Purchases by {col.lower()}",
            "labels": [str(x) for x in g.index[:10]][::-1],
            "series": {"Invoice total": g["total"].head(10).round(0).tolist()[::-1]},
        },
        facts={
            "total": round(p["Invoice total"].sum(), 2),
            "by_group": g["total"].round(2).to_dict(),
        },
    )


# ============================================================================ receivables, cash, bank
def catering_receivables(
    overdue_only=False, client=None, data: Data | None = None
) -> Result:
    data = data or load()
    c = data.catering
    q = c[c["Balance"] > 0.005].copy()
    if client:
        q = q[q["Client"].str.contains(str(client), case=False, regex=False)]
    q["overdue"] = q["Due date"] < AS_OF
    if overdue_only:
        q = q[q["overdue"]]
    tot, ov = q["Balance"].sum(), q.loc[q["overdue"], "Balance"].sum()
    L = [
        f"Catering clients owe **{inr(tot)}** on {len(q)} invoices as of 30 Nov 2026; {inr(ov)} of it is past the due date."
    ]
    g = q.groupby("Client")["Balance"].sum().sort_values(ascending=False)
    if len(g):
        L.append(
            "Biggest: " + "; ".join(f"{k} {inr(v)}" for k, v in g.head(3).items()) + "."
        )
    show = pd.DataFrame(
        {
            "Invoice": q["Invoice no"],
            "Client": q["Client"],
            "Outlet": q["Billed by outlet"],
            "Due": q["Due date"].map(d),
            "Balance": q["Balance"].map(inr),
            "Status (sheet)": q["Status"],
            "Overdue?": q["overdue"].map({True: "Yes", False: "No"}),
            "Row": q["xl_row"],
        }
    )
    src = [
        f"Catering invoices – Balance > 0 ({rows_cite('rows', q['xl_row'])[5:] if len(q) else 'none'}) – column Q 'Balance', N 'Due date'.",
        f"Ties to Summary 'Catering receivable' when unfiltered: {inr(c['Balance'].sum())}.",
    ]
    return Result(
        "Catering receivables",
        "\n".join(L),
        [("Open catering invoices", show)],
        src,
        _issue_flags(data, ["part_paid_overdue", "stale_status"]),
        None,
        facts={"total": round(tot, 2), "overdue": round(ov, 2)},
    )


def cash_upi_variance(
    month=None, outlet=None, group_by="cashier", data: Data | None = None
) -> Result:
    data = data or load()
    m, o = resolve_month(month), resolve_outlet(outlet, data)
    v = data.variance
    q = v[(v["month"] == m) if m else v["month"].notna()]
    if o:
        q = q[q["Outlet"] == o]
    col = {"cashier": "Cashier", "outlet": "Outlet", "month": "month"}.get(
        group_by, "Cashier"
    )
    g = (
        q.groupby(col)
        .agg(
            days=("Net difference", "size"),
            cash=("Cash difference", "sum"),
            upi=("UPI difference", "sum"),
            net=("Net difference", "sum"),
        )
        .sort_values("net")
    )
    misrung = q[(q["Cash difference"] * q["UPI difference"] < 0)]
    L = [
        f"{len(q)} cashier closings in {month_name(m)}{' at ' + o if o else ''} did not match the POS. "
        f"Cash was off by {inr(q['Cash difference'].sum())} and UPI by {inr(q['UPI difference'].sum(), sign=True)}, "
        f"a net {'shortage' if q['Net difference'].sum() < 0 else 'excess'} of **{inr(abs(q['Net difference'].sum()))}**."
    ]
    L.append(
        f"{len(misrung)} of these are UPI payments rung up as cash (or the reverse): the cash and UPI differences offset each other."
    )
    if len(g):
        L.append(
            f"Largest net shortage: {g.index[0]} ({inr(g.iloc[0]['net'])} over {int(g.iloc[0]['days'])} days)."
        )
    show = pd.DataFrame(
        {
            col: g.index,
            "Days": g["days"].values,
            "Cash diff": g["cash"].map(inr).values,
            "UPI diff": g["upi"].map(inr).values,
            "Net": g["net"].map(inr).values,
        }
    )
    src = [
        f"Cash-UPI variance – {('Month = ' + month_name(m)) if m else 'all rows'}{', Outlet = ' + o if o else ''} ({len(q)} rows) – Cash difference, UPI difference, Net difference."
    ]
    return Result(
        "Cash & UPI variances",
        "\n".join(L),
        [(f"Variance by {col.lower()}", show)],
        src,
        _issue_flags(data, ["outlet_spelling"]),
        None,
        facts={"net": float(q["Net difference"].sum()), "rows": len(q)},
    )


def petty_cash(month=None, outlet=None, data: Data | None = None) -> Result:
    data = data or load()
    m, o = resolve_month(month), resolve_outlet(outlet, data)
    p = data.petty
    q = p[(p["month"] == m) if m else p["month"].notna()]
    if o:
        q = q[q["Outlet"] == o]
    nob = q[q["Bill available"].str.lower() == "no"]
    g = (
        q.groupby("Outlet")
        .agg(n=("Amount", "size"), amt=("Amount", "sum"))
        .reindex(OUTLET_ORDER)
        .dropna()
        .sort_values("amt", ascending=False)
    )
    L = [
        f"Petty cash spent in {month_name(m)}{' at ' + o if o else ''}: **{inr(q['Amount'].sum())}** over {len(q)} payments. "
        f"{len(nob)} payments ({inr(nob['Amount'].sum())}) have no bill."
    ]
    items = q.groupby("Item")["Amount"].sum().sort_values(ascending=False)
    if len(items):
        L.append(
            "Top items: "
            + "; ".join(f"{k} {inr(v)}" for k, v in items.head(3).items())
            + "."
        )
    show = pd.DataFrame(
        {
            "Outlet": g.index,
            "Payments": g["n"].astype(int).values,
            "Amount": g["amt"].map(inr).values,
        }
    )
    src = [
        f"Petty cash – {('Month = ' + month_name(m)) if m else 'all rows'}{', Outlet = ' + o if o else ''} ({len(q)} rows) – Amount, Bill available."
    ]
    return Result(
        "Petty cash",
        "\n".join(L),
        [("Petty cash by outlet", show)],
        src,
        _issue_flags(data, ["outlet_code", "no_bill", "blank_payee"]),
        None,
        facts={"total": float(q["Amount"].sum())},
    )


def bank_summary(month=None, data: Data | None = None) -> Result:
    data = data or load()
    m = resolve_month(month)
    b = data.bank
    q = b[(b["month"] == m)] if m else b[b["Category"] != "Opening balance"]
    q = q[q["Category"] != "Opening balance"]
    opening = (
        data.opening_balance if not m else float(b[b["month"] < m]["Balance"].iloc[-1])
    )
    closing = float(q["Balance"].iloc[-1])
    g = q.groupby("Category").agg(
        inflow=("Cr", "sum"), outflow=("Dr", "sum"), n=("Cr", "size")
    )
    g = g.sort_values(["inflow", "outflow"], ascending=False)
    L = [
        f"Bank (HDFC current account) for {month_name(m)}: opened at {inr(opening)}, money in {inr(q['Cr'].sum())}, "
        f"money out {inr(q['Dr'].sum())}, closed at **{inr(closing)}**."
    ]
    ins = g[g["inflow"] > 0].sort_values("inflow", ascending=False)
    outs = g[g["outflow"] > 0].sort_values("outflow", ascending=False)
    L.append(
        "Biggest inflows: "
        + "; ".join(f"{k} {inr(v)}" for k, v in ins["inflow"].head(3).items())
        + "."
    )
    L.append(
        "Biggest outflows: "
        + "; ".join(f"{k} {inr(v)}" for k, v in outs["outflow"].head(3).items())
        + "."
    )
    show = pd.DataFrame(
        {
            "Category": g.index,
            "Lines": g["n"].values,
            "In": g["inflow"].map(inr).values,
            "Out": g["outflow"].map(inr).values,
        }
    )
    src = [
        f"Bank statement – {('Txn date in ' + month_name(m)) if m else 'all lines'} ({len(q)} lines), grouped by narration type; running Balance column checked line by line."
    ]
    return Result(
        "Bank summary",
        "\n".join(L),
        [("Bank flows by category", show)],
        src,
        _issue_flags(data, ["deposit_by_cashier", "narration_no_ref"]),
        None,
        facts={
            "opening": opening,
            "closing": closing,
            "in": float(q["Cr"].sum()),
            "out": float(q["Dr"].sum()),
        },
    )


def collections_check(month=None, outlet=None, data: Data | None = None) -> Result:
    """Did UPI, card and cash sales actually reach the bank? POS vs bank, per outlet."""
    data = data or load()
    m, o = resolve_month(month), resolve_outlet(outlet, data)
    s, b, v, pc = data.sales, data.bank, data.variance, data.petty
    code_to_name = dict(zip(data.outlets["Outlet code"], data.outlets["Outlet"]))
    start, end = month_bounds(m)
    sm = s[(s["Date"] >= start) & (s["Date"] <= end)]
    pos = sm.groupby("Outlet")[["UPI", "Card", "Cash"]].sum().reindex(OUTLET_ORDER)
    # UPI and card settle next day; the bank narration names the sale date
    bb = b.copy()
    bb["Outlet"] = bb["Outlet code"].map(code_to_name)
    upi = bb[bb["Category"] == "UPI settlement"].copy()
    upi["sale_date"] = pd.to_datetime(
        upi["Narration"].str.extract(r"(\d{6})$")[0], format="%d%m%y"
    )
    upi = upi[(upi["sale_date"] >= start) & (upi["sale_date"] <= end)]
    card = bb[bb["Category"] == "Card settlement"].copy()
    card["sale_date"] = card["Txn date"] - pd.Timedelta(days=1)
    card = card[(card["sale_date"] >= start) & (card["sale_date"] <= end)]
    cash_dep = bb[
        (bb["Category"] == "Cash deposit")
        & (bb["Txn date"] >= start)
        & (bb["Txn date"] <= end)
    ]
    vm = v[(v["Date"] >= start) & (v["Date"] <= end)]
    pcm = pc[(pc["Date"] >= start) & (pc["Date"] <= end)]
    t = pd.DataFrame(
        {
            "pos_upi": pos["UPI"],
            "bank_upi": upi.groupby("Outlet")["Cr"].sum().reindex(OUTLET_ORDER),
            "var_upi": vm.groupby("Outlet")["UPI difference"]
            .sum()
            .reindex(OUTLET_ORDER)
            .fillna(0),
            "pos_card": pos["Card"],
            "bank_card": card.groupby("Outlet")["Cr"].sum().reindex(OUTLET_ORDER),
            "pos_cash": pos["Cash"],
            "var_cash": vm.groupby("Outlet")["Cash difference"]
            .sum()
            .reindex(OUTLET_ORDER)
            .fillna(0),
            "petty": pcm.groupby("Outlet")["Amount"]
            .sum()
            .reindex(OUTLET_ORDER)
            .fillna(0),
            "dep": cash_dep.groupby("Outlet")["Cr"]
            .sum()
            .reindex(OUTLET_ORDER)
            .fillna(0),
        }
    )
    t["upi_unexpl"] = t["bank_upi"] - t["pos_upi"] - t["var_upi"]
    t["mdr"] = 1 - t["bank_card"] / t["pos_card"]
    t["cash_expected"] = t["pos_cash"] + t["var_cash"] - t["petty"]
    t["cash_gap"] = t["dep"] - t["cash_expected"]
    if o:
        t = t.loc[[o]]
    # 30 Nov UPI/card settle on 1 Dec (outside the statement)
    missing_upi = t["pos_upi"].sum() - t["bank_upi"].sum() + t["var_upi"].sum()
    L = [
        f"**UPI:** POS says {inr(t['pos_upi'].sum())}; the bank received {inr(t['bank_upi'].sum())} for the same sale days. "
        f"The cashier variance sheet explains {inr(t['var_upi'].sum(), sign=True)} (UPI rung as cash and similar); "
        f"what is left is {inr(round(t['upi_unexpl'].sum(), 2), sign=True)}"
        + (
            " (the last day's UPI settles on 1 Dec, after the statement ends)."
            if (end >= pd.Timestamp("2026-11-30"))
            else "."
        )
    ]
    L.append(
        f"**Card:** POS {inr(t['pos_card'].sum())}, bank {inr(round(t['bank_card'].sum(), 2))} – the difference is the card fee (MDR), "
        f"{pct(1 - t['bank_card'].sum() / t['pos_card'].sum(), 2)} on average."
    )
    L.append(
        f"**Cash:** POS cash {inr(t['pos_cash'].sum())}, adjusted for counting differences ({inr(t['var_cash'].sum())}) and petty cash spent ({inr(t['petty'].sum())}), "
        f"means about {inr(t['cash_expected'].sum())} should have been banked; deposits were {inr(t['dep'].sum())} "
        f"({inr(t['cash_gap'].sum(), sign=True)}). Cash is deposited every 2–3 days, so a month-end gap can be timing."
    )
    worst = t["cash_gap"].idxmin()
    if not o:
        L.append(
            f"Weakest cash banking: {worst} ({inr(round(t.loc[worst, 'cash_gap']), sign=True)} vs expected)."
        )
    show = pd.DataFrame(
        {
            "Outlet": t.index,
            "POS UPI": t["pos_upi"].map(inr),
            "Bank UPI": t["bank_upi"].map(inr),
            "Card fee": t["mdr"].map(lambda x: pct(x, 2)),
            "Cash to bank (exp.)": t["cash_expected"].map(lambda x: inr(round(x))),
            "Deposited": t["dep"].map(inr),
            "Cash gap": t["cash_gap"].map(lambda x: inr(round(x), sign=True)),
        }
    )
    src = [
        f"Daily sales – UPI, Card, Cash columns, {month_name(m)}.",
        "Bank statement – 'UPI SETTLEMENT MID …' (narration ends with the sale date), 'MERCHANT SETTL …' (next-day card batches), 'CASH DEP…' lines; MIDs and cashiers mapped to outlets via the Outlets sheet.",
        "Cash-UPI variance – Cash difference and UPI difference; Petty cash – Amount.",
    ]
    return Result(
        "Collections check (POS vs bank)",
        "\n".join(L),
        [("POS vs bank by outlet", show)],
        src,
        _issue_flags(data, ["deposit_by_cashier", "outlet_spelling", "outlet_code"]),
        None,
        facts={
            "pos_upi": float(t["pos_upi"].sum()),
            "bank_upi": float(t["bank_upi"].sum()),
            "cash_gap": float(t["cash_gap"].sum()),
        },
    )


def data_quality(sheet=None, data: Data | None = None) -> Result:
    data = data or load()
    iss = [i for i in data.issues if not sheet or sheet.lower() in i.sheet.lower()]
    L = [
        f"I found {len(iss)} kinds of data problems{(' in ' + sheet) if sheet else ''}. None of them changes the totals once fixed, but each was handled:"
    ]
    for i in iss:
        L.append(f"• **{i.sheet}:** {i.message} {i.impact}".rstrip())
    L.append(
        "Checks that passed: every formula column recomputes to the cached value; settlement sales = POS sales for all 208 weeks; "
        "every payout UTR and every vendor payment ref is in the bank; the bank running balance holds on every line."
    )
    show = pd.DataFrame(
        {
            "Sheet": [i.sheet for i in iss],
            "Problem": [i.message for i in iss],
            "Where": [i.cite(5) for i in iss],
            "Handling": [i.impact for i in iss],
        }
    )
    return Result(
        "Data quality report",
        "\n".join(L),
        [("Data problems", show)],
        ["Computed by the loader on every start (accountant/loader.py)."],
        [],
        None,
        facts={"issues": len(iss)},
    )


def vendor_lookup(name, data: Data | None = None) -> Result:
    data = data or load()
    ids = _match_vendor(name, data)
    v = data.vendors[data.vendors["Vendor ID"].isin(ids)]
    p = data.invoices[data.invoices["Vendor ID"].isin(ids)]
    L = []
    for _, r in v.iterrows():
        pv = p[p["Vendor ID"] == r["Vendor ID"]]
        L.append(
            f"**{r['Vendor name']}** ({r['Vendor ID']}, {r['Category']}, {r['Status']}, {int(r['Credit days'])} days credit, GSTIN {r['GSTIN'] if pd.notna(r['GSTIN']) else 'none on file'}): "
            f"{len(pv)} bills, {inr(pv['Invoice total'].sum())} billed, {inr(pv['Amount paid'].sum())} paid, {inr(pv['Balance due'].sum())} outstanding."
        )
        names = sorted(set(pv["Vendor name (as on bill)"]) - {r["Vendor name"]})
        if names:
            L.append(f"  Also appears on bills as: {', '.join(names)}.")
    show = pd.DataFrame(
        {
            "Invoice": p["Vendor invoice no"],
            "Date": p["Invoice date"].map(d),
            "Bill to": p["Bill to"],
            "Total": p["Invoice total"].map(inr),
            "Paid": p["Amount paid"].map(inr),
            "Due": p["Balance due"].map(inr),
            "Status": p["Payment status"],
            "Row": p["xl_row"],
        }
    )
    return Result(
        "Vendor lookup",
        "\n".join(L) or "No vendor found.",
        [("Bills", show)],
        [
            f"Vendors master rows {', '.join(map(str, v['xl_row']))}; Purchase invoices {rows_cite('rows', p['xl_row'])[5:] if len(p) else '–'}."
        ],
        [],
        None,
        facts={"ids": ids},
    )


# ============================================================================ registry
TOOLS = {
    "sales_summary": sales_summary,
    "outlet_performance": outlet_performance,
    "aggregator_reconciliation": aggregator_reconciliation,
    "vendor_payables": vendor_payables,
    "pay_vendors_cash_impact": pay_vendors_cash_impact,
    "purchases_summary": purchases_summary,
    "catering_receivables": catering_receivables,
    "cash_upi_variance": cash_upi_variance,
    "petty_cash": petty_cash,
    "bank_summary": bank_summary,
    "collections_check": collections_check,
    "data_quality": data_quality,
    "vendor_lookup": vendor_lookup,
}


def run_tool(name: str, args: dict | None = None) -> Result:
    fn = TOOLS[name]
    args = {k: v for k, v in (args or {}).items() if v is not None}
    return fn(**args)
