"""Load the Namma Oota data pack, clean it, and log every fix as a data-quality flag.

Nothing here invents numbers. Each sheet is read as exported, then:
  * text fields are normalised (outlet spellings, outlet codes, vendor names),
  * mixed date formats are parsed,
  * every formula column is recomputed in Python and compared with the value the
    workbook cached, so a broken formula would show up as a flag,
  * every row keeps its Excel row number so answers can cite it.
"""

from __future__ import annotations

import difflib
import re
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import pandas as pd

from .fmt import inr

warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")

DEFAULT_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "namma_oota_data_pack.xlsx"
)
AS_OF = pd.Timestamp(
    "2026-11-30"
)  # last day in the pack; Vendor payables uses this date
MONTHS = ["2026-09", "2026-10", "2026-11"]
MONTH_LABEL = {"2026-09": "Sep-2026", "2026-10": "Oct-2026", "2026-11": "Nov-2026"}


@dataclass
class Issue:
    sheet: str
    kind: str  # short machine key, e.g. "text_date"
    message: str  # one human sentence
    rows: list = field(default_factory=list)  # Excel row numbers
    impact: str = ""  # what we did about it

    def cite(self, limit: int = 6) -> str:
        if not self.rows:
            return self.sheet
        rs = ", ".join(str(r) for r in self.rows[:limit])
        more = f" +{len(self.rows) - limit} more" if len(self.rows) > limit else ""
        return f"{self.sheet} rows {rs}{more}"


@dataclass
class Data:
    outlets: pd.DataFrame
    sales: pd.DataFrame
    catering: pd.DataFrame
    payouts: pd.DataFrame
    vendors: pd.DataFrame
    invoices: pd.DataFrame
    payables_sheet: pd.DataFrame
    petty: pd.DataFrame
    variance: pd.DataFrame
    bank: pd.DataFrame
    summary_cached: dict
    issues: list
    opening_balance: float
    path: str

    def issues_for(self, *sheets: str) -> list:
        return [i for i in self.issues if i.sheet in sheets]


def _xl_rows(df: pd.DataFrame, header_row: int = 1) -> pd.Series:
    """Excel row number for each dataframe row (header on `header_row`)."""
    return pd.Series(range(header_row + 1, header_row + 1 + len(df)), index=df.index)


# --------------------------------------------------------------------------- outlets
def _build_outlet_maps(outlets: pd.DataFrame):
    o = outlets.copy()
    code_to_name = dict(zip(o["Outlet code"], o["Outlet"]))
    name_to_code = {v: k for k, v in code_to_name.items()}
    rid = {}
    for _, r in o.dropna(subset=["Swiggy restaurant ID"]).iterrows():
        rid[str(int(r["Swiggy restaurant ID"]))] = (r["Outlet code"], "Swiggy")
        rid[str(int(r["Zomato restaurant ID"]))] = (r["Outlet code"], "Zomato")
    upi = {
        str(r["UPI MID"]): r["Outlet code"]
        for _, r in o.dropna(subset=["UPI MID"]).iterrows()
    }
    card = {
        str(int(r["Card MID"])): r["Outlet code"]
        for _, r in o.dropna(subset=["Card MID"]).iterrows()
    }
    cashier = {}
    for _, r in o.dropna(subset=["Cashiers"]).iterrows():
        for c in str(r["Cashiers"]).split(","):
            cashier[c.strip().upper()] = r["Outlet code"]
    return code_to_name, name_to_code, rid, upi, card, cashier


def make_outlet_normaliser(code_to_name: dict):
    names = list(code_to_name.values())
    squashed = {re.sub(r"[^a-z]", "", n.lower()): n for n in names}

    def norm(raw):
        if raw is None or (isinstance(raw, float) and pd.isna(raw)):
            return None
        s = str(raw).strip()
        if s in names:
            return s
        if s.upper() in code_to_name:
            return code_to_name[s.upper()]
        key = re.sub(r"[^a-z]", "", s.lower())
        if key in squashed:
            return squashed[key]
        hit = difflib.get_close_matches(key, list(squashed), n=1, cutoff=0.8)
        return squashed[hit[0]] if hit else s

    return norm


# --------------------------------------------------------------------------- dates
_TEXT_DATE_FORMATS = (
    "%d-%m-%Y",
    "%d/%m/%y",
    "%d/%m/%Y",
    "%d %b %Y",
    "%d-%b-%Y",
    "%Y-%m-%d",
)


def parse_mixed_date(v):
    if isinstance(v, (datetime, pd.Timestamp)):
        return pd.Timestamp(v), False
    if isinstance(v, str):
        s = v.strip()
        for f in _TEXT_DATE_FORMATS:
            try:
                return pd.Timestamp(datetime.strptime(s, f)), True
            except ValueError:
                continue
    return pd.NaT, True


# --------------------------------------------------------------------------- bank
def categorise_bank(narr: str):
    n = narr.upper()
    if n.startswith("OPENING BALANCE"):
        return "Opening balance", None
    if n.startswith("UPI SETTLEMENT"):
        return "UPI settlement", re.search(r"MID (\S+)", n).group(1)
    if n.startswith("MERCHANT SETTL"):
        return "Card settlement", re.search(r"SETTL (\d+)", n).group(1)
    if "SWIGGY" in n:
        return "Swiggy payout", None
    if "ZOMATO" in n:
        return "Zomato payout", None
    if n.startswith("CASH DEP"):
        return "Cash deposit", None
    if "SALARY" in n:
        return "Salaries", None
    if n.startswith("SI-RENT"):
        return "Rent", None
    if "BESCOM" in n:
        return "Electricity (BESCOM)", None
    if n.startswith("GST CHALLAN"):
        return "GST paid", None
    if n.startswith("CHGS"):
        return "Bank charges", None
    if "CR-" in n:
        return "Catering receipt", None
    if "DR-" in n:
        return "Vendor payment", None
    return "Other", None


# --------------------------------------------------------------------------- main loader
@lru_cache(maxsize=2)
def load(path: str | None = None) -> Data:
    path = str(path or DEFAULT_PATH)
    xl = pd.read_excel(path, sheet_name=None)  # cached formula values come through
    issues: list[Issue] = []

    # ---- outlets
    outlets = xl["Outlets"].copy()
    code_to_name, name_to_code, rid_map, upi_map, card_map, cashier_map = (
        _build_outlet_maps(outlets)
    )
    norm_outlet = make_outlet_normaliser(code_to_name)

    # ---- daily sales
    s = xl["Daily sales"].copy()
    s["xl_row"] = _xl_rows(s)
    s["month"] = s["Date"].dt.strftime("%Y-%m")
    bad = s[
        (
            s["Gross sales"] - s["Discounts"] - s["Loyalty redeemed"] - s["Net sales"]
        ).abs()
        > 0.5
    ]
    if len(bad):
        issues.append(
            Issue(
                "Daily sales",
                "net_mismatch",
                "Gross - discounts - loyalty does not equal Net sales.",
                bad.xl_row.tolist(),
            )
        )
    pay = s["Cash"] + s["UPI"] + s["Card"] + s["Collected by aggregator / on credit"]
    bad = s[(pay - s["Total billed"]).abs() > 0.5]
    if len(bad):
        issues.append(
            Issue(
                "Daily sales",
                "tender_mismatch",
                "Payment split does not add up to Total billed.",
                bad.xl_row.tolist(),
            )
        )
    dup = s[s.duplicated(["Date", "Outlet code", "Channel"], keep=False)]
    if len(dup):
        issues.append(
            Issue(
                "Daily sales",
                "duplicate",
                "Duplicate outlet/channel/day rows.",
                dup.xl_row.tolist(),
            )
        )

    # ---- catering invoices
    c = xl["Catering invoices"].copy()
    c["xl_row"] = _xl_rows(c)
    c["Balance (calc)"] = c["Invoice total"] - c["Amount received"]
    bad = c[(c["Balance (calc)"] - c["Balance"]).abs() > 0.5]
    if len(bad):
        issues.append(
            Issue(
                "Catering invoices",
                "formula",
                "Balance formula disagrees with recomputed value.",
                bad.xl_row.tolist(),
            )
        )
    # status vs due date on AS_OF
    stale = c[(c["Status"] == "Not due") & (c["Due date"] < AS_OF)]
    if len(stale):
        issues.append(
            Issue(
                "Catering invoices",
                "stale_status",
                "Marked 'Not due' though the due date has passed.",
                stale.xl_row.tolist(),
            )
        )
    pp = c[(c["Status"] == "Part paid") & (c["Due date"] < AS_OF)]
    if len(pp):
        issues.append(
            Issue(
                "Catering invoices",
                "part_paid_overdue",
                f"{len(pp)} invoices are 'Part paid' but their due date has passed, so the balance is overdue too.",
                pp.xl_row.tolist(),
                "Counted as overdue in receivables answers.",
            )
        )

    # ---- aggregator payouts
    a = xl["Aggregator payouts"].copy()
    a["xl_row"] = _xl_rows(a)
    a["Restaurant ID"] = a["Restaurant ID"].astype(str)
    a["Outlet code"] = a["Restaurant ID"].map(lambda r: rid_map.get(r, (None, None))[0])
    a["Outlet"] = a["Outlet code"].map(code_to_name)
    unknown = a[a["Outlet code"].isna()]
    if len(unknown):
        issues.append(
            Issue(
                "Aggregator payouts",
                "unknown_restaurant",
                "Restaurant ID not in the outlet master.",
                unknown.xl_row.tolist(),
            )
        )
    a["Payout expected (calc)"] = (
        a["Net order value"]
        - a["Commission"]
        - a["GST on commission (18%)"]
        - a["Penalties"]
        - a["Ads / promotions"]
        - a["TDS 194-O"]
    ).round(2)
    bad = a[(a["Payout expected (calc)"] - a["Payout expected"]).abs() > 0.05]
    if len(bad):
        issues.append(
            Issue(
                "Aggregator payouts",
                "formula",
                "Payout expected formula disagrees with recomputed value.",
                bad.xl_row.tolist(),
            )
        )
    # tie Net order value to POS
    pos_nov, pos_orders = [], []
    for _, r in a.iterrows():
        m = s[
            (s["Outlet code"] == r["Outlet code"])
            & (s["Channel"] == r["Aggregator"])
            & (s["Date"] >= r["Period from"])
            & (s["Date"] <= r["Period to"])
        ]
        pos_nov.append(m["Net sales"].sum())
        pos_orders.append(m["Orders"].sum())
    a["POS net sales (same week)"] = pos_nov
    a["POS orders (same week)"] = pos_orders
    bad = a[(a["POS net sales (same week)"] - a["Net order value"]).abs() > 0.5]
    if len(bad):
        issues.append(
            Issue(
                "Aggregator payouts",
                "pos_mismatch",
                "Settlement Net order value differs from POS Net sales for the same outlet and week.",
                bad.xl_row.tolist(),
            )
        )
    short = a[a["Status"] == "Short received"]
    if len(short):
        issues.append(
            Issue(
                "Aggregator payouts",
                "short_received",
                f"{len(short)} settlements were paid short by a total of {inr(-short['Difference'].sum())}.",
                short.xl_row.tolist(),
                "Shown as a gap in payout answers.",
            )
        )
    nr = a[a["Status"] == "Not received"]
    if len(nr):
        issues.append(
            Issue(
                "Aggregator payouts",
                "not_received",
                f"{len(nr)} settlements past their payout date never reached the bank ({inr(nr['Payout expected'].sum())}).",
                nr.xl_row.tolist(),
                "Shown as a gap in payout answers.",
            )
        )
    last_to = a["Period to"].max()
    tail = s[(s["Channel"].isin(["Swiggy", "Zomato"])) & (s["Date"] > last_to)]
    if len(tail):
        issues.append(
            Issue(
                "Aggregator payouts",
                "unsettled_days",
                f"Aggregator sales after {last_to:%d %b} ({inr(tail['Net sales'].sum())} net) are in no settlement yet.",
                [],
                "Shown separately when a month's sales are compared with payouts.",
            )
        )

    # ---- vendors and purchase invoices
    v = xl["Vendors"].copy()
    v["xl_row"] = _xl_rows(v)
    p = xl["Purchase invoices"].copy()
    p["xl_row"] = _xl_rows(p)
    parsed = p["Invoice date"].map(parse_mixed_date)
    p["Invoice date raw"] = p["Invoice date"].astype(str)
    p["Invoice date"] = parsed.map(lambda t: t[0])
    text_rows = p.loc[parsed.map(lambda t: t[1]), "xl_row"].tolist()
    if text_rows:
        issues.append(
            Issue(
                "Purchase invoices",
                "text_date",
                f"{len(text_rows)} invoice dates were typed as text in three formats (01-09-2026, 02/09/26, 04 Sep 2026).",
                text_rows,
                "Parsed day-first; each one checked against due date = invoice date + vendor credit days.",
            )
        )
    p = p.merge(
        v[["Vendor ID", "Vendor name", "GSTIN", "Credit days", "Status"]].rename(
            columns={
                "Vendor name": "Vendor (master)",
                "GSTIN": "GSTIN (master)",
                "Status": "Vendor status",
            }
        ),
        on="Vendor ID",
        how="left",
    )
    p.index = range(len(p))
    calc_due = p["Invoice date"] + pd.to_timedelta(p["Credit days"], unit="D")
    bad = p[calc_due != p["Due date"]]
    if len(bad):
        issues.append(
            Issue(
                "Purchase invoices",
                "due_date",
                "Due date is not invoice date + vendor credit days.",
                bad.xl_row.tolist(),
            )
        )
    alias = p[p["Vendor name (as on bill)"] != p["Vendor (master)"]]
    if len(alias):
        issues.append(
            Issue(
                "Purchase invoices",
                "vendor_alias",
                f"{len(alias)} bills spell the vendor name differently from the vendor master "
                f"({alias['Vendor name (as on bill)'].nunique()} variants, e.g. '{alias.iloc[0]['Vendor name (as on bill)']}').",
                alias.xl_row.tolist(),
                "Grouped by Vendor ID, never by name.",
            )
        )
    amb = alias.groupby("Vendor name (as on bill)")["Vendor ID"].nunique()
    amb = amb[amb > 1]
    if len(amb):
        rows = alias[alias["Vendor name (as on bill)"].isin(amb.index)].xl_row.tolist()
        issues.append(
            Issue(
                "Purchase invoices",
                "ambiguous_name",
                "Short names like "
                + ", ".join(f"'{n}'" for n in amb.index[:3])
                + " are used on bills from different vendors, so a name alone can't identify the vendor.",
                rows,
                "Vendor ID used instead.",
            )
        )
    nogst = p[p["Vendor GSTIN"].isna() & p["GSTIN (master)"].notna()]
    if len(nogst):
        issues.append(
            Issue(
                "Purchase invoices",
                "missing_gstin",
                f"{len(nogst)} bills have no GSTIN although the vendor is GST-registered (input tax credit at risk).",
                nogst.xl_row.tolist(),
            )
        )
    p["Invoice total (calc)"] = p["Taxable value"] + p["CGST"] + p["SGST"] + p["IGST"]
    p["Balance due (calc)"] = p["Invoice total (calc)"] - p["Amount paid"]
    bad = p[(p["Invoice total (calc)"] - p["Invoice total"]).abs() > 0.05]
    if len(bad):
        issues.append(
            Issue(
                "Purchase invoices",
                "formula",
                "Invoice total formula disagrees with recomputed value.",
                bad.xl_row.tolist(),
            )
        )
    status_bad = p[
        ((p["Payment status"] == "Paid") & (p["Balance due"].abs() > 0.5))
        | ((p["Payment status"] == "Unpaid") & (p["Amount paid"] > 0))
    ]
    if len(status_bad):
        issues.append(
            Issue(
                "Purchase invoices",
                "status",
                "Payment status disagrees with amounts.",
                status_bad.xl_row.tolist(),
            )
        )
    p["Days overdue"] = (AS_OF - p["Due date"]).dt.days

    # ---- vendor payables (sheet as delivered, used as a cross-check)
    vp = pd.read_excel(path, sheet_name="Vendor payables", header=2)
    vp = vp[vp["Vendor ID"].astype(str).str.match(r"^V\d+")].copy()

    # ---- bank
    b = xl["Bank statement"].copy()
    b["xl_row"] = _xl_rows(b)
    opening = float(xl["Bank accounts"].iloc[0]["Opening balance 1 Sep 2026"])
    cat = b["Narration"].map(categorise_bank)
    b["Category"] = cat.map(lambda t: t[0])
    b["MID"] = cat.map(lambda t: t[1])
    b["Outlet code"] = None
    up = b["Category"] == "UPI settlement"
    b.loc[up, "Outlet code"] = b.loc[up, "MID"].map(upi_map)
    cd = b["Category"] == "Card settlement"
    b.loc[cd, "Outlet code"] = b.loc[cd, "MID"].map(card_map)
    dep = b["Category"] == "Cash deposit"
    for i in b[dep].index:
        n = b.at[i, "Narration"].upper()
        m = re.search(r"BLR0\d", n)
        if m:
            b.at[i, "Outlet code"] = m.group(0)
        else:
            m = re.search(r"CASH DEPOSIT BY (\w+)", n)
            b.at[i, "Outlet code"] = cashier_map.get(m.group(1)) if m else None
    by_name = b[dep & b["Narration"].str.upper().str.contains("DEPOSIT BY")]
    if len(by_name):
        issues.append(
            Issue(
                "Bank statement",
                "deposit_by_cashier",
                f"{len(by_name)} cash deposits name only the cashier, not the outlet.",
                by_name.xl_row.tolist(),
                "Mapped to the outlet through the cashier list in Outlets.",
            )
        )
    b["Dr"] = b["Withdrawal (Dr)"].fillna(0.0)
    b["Cr"] = b["Deposit (Cr)"].fillna(0.0)
    b["month"] = b["Txn date"].dt.strftime("%Y-%m")
    b["utr"] = b["Narration"].str.extract(r"((?:UTIB|HDFC)\d{12})", expand=False)
    run = opening + (b["Cr"] - b["Dr"]).cumsum()
    bad = b[(run - b["Balance"]).abs() > 0.05]
    if len(bad):
        issues.append(
            Issue(
                "Bank statement",
                "balance",
                "Running balance breaks.",
                bad.xl_row.tolist(),
            )
        )
    cut = b[
        (b["Category"].isin(["Vendor payment", "Catering receipt"]))
        & b["Narration"].str.contains("BILL PMT|-PMT")
    ]
    if len(cut):
        issues.append(
            Issue(
                "Bank statement",
                "narration_no_ref",
                f"{len(cut)} vendor/catering lines carry no invoice number in the narration (e.g. 'BILL PMT') and names are cut at 22 characters.",
                cut.xl_row.tolist(),
                "Matched to bills through the Payment ref / bank Ref no instead.",
            )
        )

    # payouts <-> bank
    a = a.merge(
        b.loc[b["utr"].notna(), ["utr", "Txn date", "Cr", "xl_row"]].rename(
            columns={"Txn date": "Bank date", "Cr": "Bank amount", "xl_row": "Bank row"}
        ),
        left_on="UTR",
        right_on="utr",
        how="left",
    ).drop(columns=["utr"])
    assert len(a) == len(xl["Aggregator payouts"]), "payout/bank join duplicated rows"
    miss = a[a["UTR"].notna() & a["Bank row"].isna()]
    if len(miss):
        issues.append(
            Issue(
                "Aggregator payouts",
                "utr_not_in_bank",
                "UTR not found in the bank statement.",
                miss.xl_row.tolist(),
            )
        )
    # invoice payment refs <-> bank
    p["Paid in bank"] = p["Payment ref"].isin(set(b["Ref no"].dropna()))
    miss = p[p["Payment ref"].notna() & ~p["Paid in bank"]]
    if len(miss):
        issues.append(
            Issue(
                "Purchase invoices",
                "ref_not_in_bank",
                "Payment ref not found in the bank statement.",
                miss.xl_row.tolist(),
            )
        )

    # ---- petty cash
    pc = xl["Petty cash"].copy()
    pc["xl_row"] = _xl_rows(pc)
    pc["Outlet raw"] = pc["Outlet"]
    pc["Outlet"] = pc["Outlet"].map(norm_outlet)
    pc["month"] = pc["Date"].dt.strftime("%Y-%m")
    codes = pc[pc["Outlet raw"] != pc["Outlet"]]
    if len(codes):
        issues.append(
            Issue(
                "Petty cash",
                "outlet_code",
                f"{len(codes)} rows use the outlet code (e.g. BLR01) instead of the outlet name.",
                codes.xl_row.tolist(),
                "Mapped to the outlet name.",
            )
        )
    nob = pc[pc["Bill available"].astype(str).str.lower() == "no"]
    if len(nob):
        issues.append(
            Issue(
                "Petty cash",
                "no_bill",
                f"{len(nob)} petty cash spends ({inr(nob['Amount'].sum())}) have no bill.",
                nob.xl_row.tolist(),
            )
        )
    nopay = pc[pc["Paid to"].isna()]
    if len(nopay):
        issues.append(
            Issue(
                "Petty cash",
                "blank_payee",
                f"{len(nopay)} rows have no 'Paid to'.",
                nopay.xl_row.tolist(),
            )
        )

    # ---- cash / UPI variance
    cu = xl["Cash-UPI variance"].copy()
    cu["xl_row"] = _xl_rows(cu)
    cu["Outlet raw"] = cu["Outlet"]
    cu["Outlet"] = cu["Outlet"].map(norm_outlet)
    cu["month"] = cu["Date"].dt.strftime("%Y-%m")
    mis = cu[cu["Outlet raw"] != cu["Outlet"]]
    if len(mis):
        variants = sorted(mis["Outlet raw"].unique())
        issues.append(
            Issue(
                "Cash-UPI variance",
                "outlet_spelling",
                f"{len(mis)} rows misspell the outlet ({', '.join(variants)}).",
                mis.xl_row.tolist(),
                "Matched to the correct outlet.",
            )
        )
    for col, f in (
        ("Cash difference", cu["Cash counted at closing"] - cu["Cash as per POS"]),
        ("UPI difference", cu["UPI as per payment app report"] - cu["UPI as per POS"]),
    ):
        bad = cu[(f - cu[col]).abs() > 0.05]
        if len(bad):
            issues.append(
                Issue(
                    "Cash-UPI variance",
                    "formula",
                    f"{col} formula disagrees with recomputed value.",
                    bad.xl_row.tolist(),
                )
            )
    # tie POS cash/UPI to daily sales
    pos = (
        s[s["Channel"].isin(["Dine-in", "Takeaway", "Catering"])]
        .groupby(["Date", "Outlet"])[["Cash", "UPI"]]
        .sum()
    )
    j = cu.merge(pos.reset_index(), on=["Date", "Outlet"], how="left")
    bad = j[
        ((j["Cash as per POS"] - j["Cash"]).abs() > 0.5)
        | ((j["UPI as per POS"] - j["UPI"]).abs() > 0.5)
    ]
    if len(bad):
        issues.append(
            Issue(
                "Cash-UPI variance",
                "pos_mismatch",
                "POS cash/UPI here differs from Daily sales for that day.",
                bad.xl_row.tolist(),
            )
        )

    # ---- summary sheet cached values (the test oracle)
    summ = pd.read_excel(path, sheet_name="Summary", header=None)
    summary_cached = {"rows": summ.values.tolist()}

    return Data(
        outlets=outlets,
        sales=s,
        catering=c,
        payouts=a,
        vendors=v,
        invoices=p,
        payables_sheet=vp,
        petty=pc,
        variance=cu,
        bank=b,
        summary_cached=summary_cached,
        issues=issues,
        opening_balance=opening,
        path=path,
    )
