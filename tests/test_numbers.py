"""Every figure the bot gives is checked here against the workbook itself.

Two kinds of oracle:
  1. The Summary sheet's own cached values (what Excel computed).
  2. Independent recomputation straight from the raw rows with openpyxl,
     not through the bot's loader, so a loader bug can't hide itself.
"""
from collections import defaultdict
from datetime import datetime

import openpyxl
import pytest

from accountant import tools as T
from accountant.loader import DEFAULT_PATH, load

WB = openpyxl.load_workbook(DEFAULT_PATH, data_only=True)


def rows(sheet, header_row=1):
    ws = WB[sheet]
    it = ws.iter_rows(min_row=header_row, values_only=True)
    hdr = next(it)
    return [dict(zip(hdr, r)) for r in it if any(v is not None for v in r)]


def summary_block(title):
    ws = WB["Summary"]
    vals = [list(r) for r in ws.iter_rows(values_only=True)]
    i = next(k for k, r in enumerate(vals) if r[0] == title)
    hdr = vals[i + 1]
    out = {}
    for r in vals[i + 2:]:
        if r[0] is None:
            break
        out[r[0]] = dict(zip(hdr[1:], r[1:]))
    return out


SUMMARY_OUTLET = summary_block("Net sales by outlet")
SUMMARY_CHANNEL = summary_block("Net sales by channel")
SUMMARY_PURCH = summary_block("Purchases by location (invoice total incl. GST)")
SUMMARY_OPEN = {k: v["Amount"] for k, v in summary_block("Open balances as of 30 Nov 2026").items()}
MONTHS = {"2026-09": "Sep-2026", "2026-10": "Oct-2026", "2026-11": "Nov-2026"}


# ---------------------------------------------------------------- sales vs Summary sheet
@pytest.mark.parametrize("m", MONTHS)
def test_net_sales_by_outlet_matches_summary(m):
    r = T.outlet_performance(m)
    for outlet, net in r.facts["net_by_outlet"].items():
        assert net == pytest.approx(SUMMARY_OUTLET[outlet][MONTHS[m]], abs=0.5), outlet


@pytest.mark.parametrize("m", MONTHS)
@pytest.mark.parametrize("ch", ["Dine-in", "Takeaway", "Swiggy", "Zomato", "Catering"])
def test_net_sales_by_channel_matches_summary(m, ch):
    assert T.sales_summary(m, channel=ch).facts["net"] == pytest.approx(SUMMARY_CHANNEL[ch][MONTHS[m]], abs=0.5)


def test_total_net_sales():
    assert T.sales_summary(None).facts["net"] == pytest.approx(SUMMARY_CHANNEL["Total"]["Total"], abs=0.5)


def test_best_outlet_last_month():
    r = T.outlet_performance("last month")
    nov = {k: v["Nov-2026"] for k, v in SUMMARY_OUTLET.items() if k != "Total"}
    assert r.facts["best"] == max(nov, key=nov.get) == "Koramangala"
    assert r.facts["best_net"] == nov["Koramangala"]


# ---------------------------------------------------------------- open balances vs Summary
def test_vendor_payables_total_matches_summary():
    assert T.vendor_payables().facts["total"] == pytest.approx(SUMMARY_OPEN["Vendor payables outstanding"], abs=0.01)


def test_catering_receivable_matches_summary():
    assert T.catering_receivables().facts["total"] == pytest.approx(SUMMARY_OPEN["Catering receivable"], abs=0.01)


def test_bank_closing_matches_summary():
    assert T.bank_summary(None).facts["closing"] == pytest.approx(SUMMARY_OPEN["Bank closing balance"], abs=0.01)
    assert T.pay_vendors_cash_impact().facts["closing"] == pytest.approx(SUMMARY_OPEN["Bank closing balance"], abs=0.01)


def test_aggregator_open_items_match_summary():
    d = load()
    a = d.payouts
    not_recv = a[a["Status"].isin(["Pending - not yet due", "Not received"])]["Payout expected"].sum()
    short = -a[a["Status"] == "Short received"]["Difference"].sum()
    assert not_recv == pytest.approx(SUMMARY_OPEN["Aggregator payouts not yet received"], abs=0.01)
    assert short == pytest.approx(SUMMARY_OPEN["Aggregator short receipts"], abs=0.01)


def test_purchases_by_location_match_summary():
    r = T.purchases_summary(group_by="location")
    for loc, v in SUMMARY_PURCH.items():
        if loc == "Total":
            assert r.facts["total"] == pytest.approx(v["Invoice total"], abs=0.01)
        else:
            assert r.facts["by_group"][loc] == pytest.approx(v["Invoice total"], abs=0.01), loc


# ---------------------------------------------------------------- vendor payables vs its own sheet
def test_vendor_ageing_matches_vendor_payables_sheet():
    ws = WB["Vendor payables"]
    vals = list(ws.iter_rows(min_row=3, values_only=True))
    hdr = vals[0]
    sheet = {r[0]: dict(zip(hdr, r)) for r in vals[1:] if r[0] and str(r[0]).startswith("V")}
    r = T.vendor_payables()
    mine = r.facts["by_vendor"]
    for vid, row in sheet.items():
        assert mine.get(vid, 0.0) == pytest.approx(row["Outstanding"], abs=0.01), vid
    over = T.vendor_payables(overdue_only=True).facts["total"]
    sheet_over = sum(row[c] for row in sheet.values() for c in hdr if c and str(c).startswith("Overdue"))
    assert over == pytest.approx(sheet_over, abs=0.01)


# ---------------------------------------------------------------- Zomato October, recomputed from raw rows
def test_zomato_october_independent():
    pay = rows("Aggregator payouts")
    bank = rows("Bank statement")
    oct_ = lambda dt: dt.year == 2026 and dt.month == 10
    paid_bank = sum(r["Deposit (Cr)"] for r in bank if "ZOMATO" in r["Narration"] and oct_(r["Txn date"]))
    z = [r for r in pay if r["Aggregator"] == "Zomato" and oct_(r["Payout date"])]
    expected = sum(r["Payout expected"] for r in z)
    received = sum(r["Amount received"] or 0 for r in z)
    sales = sum(r["Net sales"] for r in rows("Daily sales") if r["Channel"] == "Zomato" and r["Month"] == "Oct-2026")
    res = T.aggregator_reconciliation("Zomato", "October")
    assert res.facts["paid_in_bank"] == pytest.approx(paid_bank, abs=0.01) == pytest.approx(received, abs=0.01)
    assert res.facts["expected_on_payout_dates"] == pytest.approx(expected, abs=0.01)
    assert res.facts["pos_net_sales"] == sales == SUMMARY_CHANNEL["Zomato"]["Oct-2026"]
    assert res.facts["tie_ok"]
    # money owed must equal the not-received + short amounts, spread to October days
    f = res.facts
    assert f["expected_for_sales"] - f["received_for_sales"] == pytest.approx(f["owed_not_received"] + f["owed_short"] + f["pending"], abs=0.05)


def test_settlement_spread_is_lossless():
    """Spreading weekly settlements over days must add back to every settlement exactly."""
    d = load()
    sd = T.settlement_days(d)
    g = sd.dropna(subset=["settlement"]).groupby("settlement")[["expected", "received", "nov"]].sum()
    a = d.payouts.set_index("Settlement ID")
    assert (g["expected"] - a["Payout expected"]).abs().max() < 0.01
    assert (g["received"] - a["Amount received"].fillna(0)).abs().max() < 0.01
    assert (g["nov"] - a["Net order value"]).abs().max() < 0.01


def test_zomato_by_outlet_sums_to_total():
    r = T.aggregator_reconciliation("Zomato", "2026-10", by_outlet=True)
    assert sum(r.facts["gap_by_outlet"].values()) == pytest.approx(r.facts["pos_net_sales"] - r.facts["received_for_sales"], abs=0.05)
    assert max(r.facts["owed_by_outlet"], key=r.facts["owed_by_outlet"].get) == "Malleshwaram"


# ---------------------------------------------------------------- unpaid vendors, recomputed from raw rows
def test_unpaid_vendors_independent():
    inv = rows("Purchase invoices")
    owed = defaultdict(float)
    for r in inv:
        bal = r["Invoice total"] - r["Amount paid"]
        if bal > 0.005:
            owed[r["Vendor ID"]] += bal
    r = T.vendor_payables()
    assert r.facts["vendors"] == len(owed)
    assert r.facts["total"] == pytest.approx(sum(owed.values()), abs=0.01)
    asof = datetime(2026, 11, 30)
    overdue = sum(r_["Invoice total"] - r_["Amount paid"] for r_ in inv if r_["Due date"] < asof and r_["Invoice total"] - r_["Amount paid"] > 0.005)
    assert T.vendor_payables(overdue_only=True).facts["total"] == pytest.approx(overdue, abs=0.01)


def test_cash_after_paying_overdue():
    r = T.pay_vendors_cash_impact("overdue")
    assert r.facts["after"] == pytest.approx(SUMMARY_OPEN["Bank closing balance"] - T.vendor_payables(overdue_only=True).facts["total"], abs=0.01)


# ---------------------------------------------------------------- messy-data handling
def test_text_dates_parsed_and_flagged():
    d = load()
    assert d.invoices["Invoice date"].notna().all()
    kinds = {i.kind for i in d.issues}
    assert {"text_date", "vendor_alias", "outlet_code", "outlet_spelling", "missing_gstin"} <= kinds
    # no hidden formula breaks
    assert not kinds & {"formula", "pos_mismatch", "balance", "utr_not_in_bank", "ref_not_in_bank", "due_date"}


def test_misspelled_outlets_normalised():
    d = load()
    assert set(d.variance["Outlet"]) <= set(T.OUTLET_ORDER)
    assert set(d.petty["Outlet"]) <= set(T.OUTLET_ORDER)


def test_month_words():
    assert T.resolve_month("last month") == "2026-11"
    assert T.resolve_month("Oct") == "2026-10"
    assert T.resolve_month("in september") == "2026-09"
    with pytest.raises(ValueError):
        T.resolve_month("December")
