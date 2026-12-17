"""The conversation layer: picks a finance tool, words the answer, remembers the chat.

The LLM never does arithmetic. It chooses a tool and its arguments, reads the tool's
already-computed answer, and rewrites it for the person. Before a reply is sent, every
number in it is checked against the numbers the tools produced. If even one number
can't be found there, the reply is thrown away and the tool's own wording is sent.

With no LLM key (or if the LLM fails) a keyword router answers instead, so the bot
keeps working and the numbers stay identical.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass, field

from . import tools as T
from .fmt import inr

log = logging.getLogger(__name__)

# ----------------------------------------------------------------------------- tool schemas
_MONTH = {
    "type": "string",
    "description": "Month: '2026-09', '2026-10' or '2026-11'. 'last month' = 2026-11. Omit for the whole Sep–Nov period.",
}
_OUTLET = {
    "type": "string",
    "description": "Outlet name, e.g. Koramangala, Indiranagar, HSR Layout, Whitefield, Jayanagar, JP Nagar, Malleshwaram, Electronic City. Omit for all.",
}

TOOL_SPECS = [
    (
        "aggregator_reconciliation",
        "Swiggy/Zomato: how much they paid into the bank in a month, whether it matches our POS sales, deductions (commission, GST, ads, penalties, TDS), "
        "short or missing payouts, and per-outlet gaps. Use for any payout / settlement / 'does it match sales' question.",
        {
            "aggregator": {"type": "string", "enum": ["Zomato", "Swiggy", "both"]},
            "month": _MONTH,
            "outlet": _OUTLET,
            "by_outlet": {
                "type": "boolean",
                "description": "True to compare outlets and find the biggest gap.",
            },
        },
    ),
    (
        "sales_summary",
        "Net/gross sales, discounts, orders and average order value, filtered by month, outlet, channel; grouped by outlet, channel, month or day.",
        {
            "month": _MONTH,
            "outlet": _OUTLET,
            "channel": {
                "type": "string",
                "enum": ["Dine-in", "Takeaway", "Swiggy", "Zomato", "Catering"],
            },
            "group_by": {
                "type": "string",
                "enum": ["outlet", "channel", "month", "day", "none"],
            },
        },
    ),
    (
        "outlet_performance",
        "Rank outlets for a month: which did best/worst, growth vs previous month, orders, average order, aggregator share, contribution margin.",
        {"month": _MONTH},
    ),
    (
        "vendor_payables",
        "Unpaid vendor bills as of 30 Nov 2026: who we owe, how much, ageing (not due / 1-30 / 31-60 / 61-90 days), oldest bills.",
        {
            "overdue_only": {"type": "boolean"},
            "vendor": {"type": "string"},
            "bill_to": {"type": "string"},
            "category": {"type": "string"},
        },
    ),
    (
        "pay_vendors_cash_impact",
        "What happens to the bank balance if we pay overdue (or all) vendors this week, with salaries, rent and incoming payouts for 1–7 Dec.",
        {"scope": {"type": "string", "enum": ["overdue", "all"]}},
    ),
    (
        "purchases_summary",
        "Purchase bills (incl. GST) by category, location (bill to), vendor or month.",
        {
            "month": _MONTH,
            "bill_to": {"type": "string"},
            "category": {"type": "string"},
            "group_by": {
                "type": "string",
                "enum": ["category", "location", "vendor", "month"],
            },
        },
    ),
    (
        "catering_receivables",
        "Money catering / corporate clients still owe us, overdue invoices.",
        {"overdue_only": {"type": "boolean"}, "client": {"type": "string"}},
    ),
    (
        "cash_upi_variance",
        "Cashier closing differences: cash short/excess, UPI rung as cash, by cashier, outlet or month.",
        {
            "month": _MONTH,
            "outlet": _OUTLET,
            "group_by": {"type": "string", "enum": ["cashier", "outlet", "month"]},
        },
    ),
    (
        "petty_cash",
        "Petty cash spent at outlets, items, missing bills.",
        {"month": _MONTH, "outlet": _OUTLET},
    ),
    (
        "bank_summary",
        "Bank account: opening/closing balance, money in and out by category (salaries, rent, GST, vendors, UPI, card, aggregators).",
        {"month": _MONTH},
    ),
    (
        "collections_check",
        "Did UPI, card and cash sales reach the bank? POS vs bank settlements, card fees (MDR), cash deposit gaps by outlet.",
        {"month": _MONTH, "outlet": _OUTLET},
    ),
    (
        "data_quality",
        "List the messy-data problems found in the sheets and how each was handled.",
        {"sheet": {"type": "string"}},
    ),
    (
        "vendor_lookup",
        "Details and bills for one vendor (fuzzy name match).",
        {"name": {"type": "string"}},
    ),
]


def openai_tools():
    out = []
    for name, desc, props in TOOL_SPECS:
        out.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": desc,
                    "parameters": {"type": "object", "properties": props},
                },
            }
        )
    return out


SYSTEM = """You are the finance assistant ("AI accountant") for Namma Oota Kitchens, a chain of 8 restaurants in Bengaluru.
You answer the owner's and finance head's questions in a Telegram chat, using ONLY the tools provided.

Facts: the data covers 1 Sep – 30 Nov 2026. Today is {today}. "Last month" means November 2026; "this month" also means the latest data month, November 2026.
Amounts are INR.

How to answer:
1. Always call a tool first. Never answer a number from memory. For follow-ups ("and Swiggy?", "what about September?", "which outlet?"), reuse the previous question's tool and change only what the user changed.
2. Copy every number exactly as the tool wrote it (same ₹ format, same paise). Never add, subtract, round or convert numbers yourself, and never write lakh/crore. If a number you want isn't in the tool output, leave it out.
3. Lead with the direct answer in one sentence, then 2–5 short bullet points (use •). Keep it under 150 words unless the user asked for detail. Use **bold** for the key figure. No tables, no headings.
4. If the tool reports data flags (missing payouts, short payments, messy rows), mention the most important one in one line starting with ⚠️.
5. Don't list sources; they are attached automatically. For long lists, give the top 5–8 and say the full list is in the PDF (the user can tap 📄 PDF).
6. If a question is ambiguous, pick the most sensible reading, answer it, and say in a few words which reading you used.
7. Some tools give two views (e.g. A. cash received in a month vs B. that month's sales). Keep each figure with its own view and label which view it is; never present a figure from one view as an explanation of a figure in the other.
8. If asked something outside this company's finances, say briefly what you can help with."""


# ----------------------------------------------------------------------------- number checking
_NUM = re.compile(
    r"(?<![\w.])([-+]?)₹?\s?(\d[\d,]*(?:\.\d+)?)\s?(%|lakh|lakhs|crore|crores|cr|L\b)?",
    re.I,
)


def extract_numbers(text: str):
    out = []
    for sign, n, unit in _NUM.findall(text):
        try:
            v = float(n.replace(",", ""))
        except ValueError:
            continue
        out.append((v, (unit or "").lower()))
    return out


def unverified_numbers(reply: str, sources: list[str]) -> list[str]:
    allowed = set()
    for s in sources:
        for v, _ in extract_numbers(s):
            allowed.add(round(v, 2))
    bad = []
    for v, unit in extract_numbers(reply):
        if unit in ("lakh", "lakhs", "l", "crore", "crores", "cr"):
            bad.append(f"{v} {unit}")
            continue
        if round(v, 2) in allowed:
            continue
        if v.is_integer() and (v <= 31 or 2020 <= v <= 2030):
            continue  # day numbers, small counts, years
        bad.append(str(v))
    return bad


def mixed_views(reply: str, results: list) -> list[str]:
    """Catch a reply that puts a cash-view figure next to the sales-view gap it doesn't explain."""
    flat = reply.replace(" ", "")
    for r in results:
        pair = r.facts.get("do_not_mix") if r.facts else None
        if not pair:
            continue
        a, b = pair
        if any(x.replace(" ", "") in flat for x in a) and any(
            x.replace(" ", "") in flat for x in b
        ):
            return [f"mixed views: {a} with {b}"]
    return []


# ----------------------------------------------------------------------------- memory
@dataclass
class ChatState:
    history: list = field(default_factory=list)  # [{"role","content"}]
    last_tool: str | None = None
    last_args: dict = field(default_factory=dict)
    last_question: str = ""
    last_results: list = field(default_factory=list)
    updated: float = field(default_factory=time.time)


@dataclass
class Reply:
    text: str  # markdown-lite (**bold**, • bullets)
    results: list  # [T.Result]
    used_llm: bool
    verified: bool
    note: str = ""


# ----------------------------------------------------------------------------- keyword router (no-LLM fallback)
def route(question: str, state: ChatState) -> tuple[str, dict]:
    q = question.lower()
    args: dict = {}
    m = None
    for word in (
        "last month",
        "previous month",
        "this month",
        "september",
        "october",
        "november",
        " sep",
        " oct",
        " nov",
    ):
        if word in f" {q}":
            m = word.strip()
            break
    month = T.resolve_month(m) if m else None
    outlet = None
    for o in T.OUTLET_ORDER + [
        "kormangala",
        "indira nagar",
        "malleswaram",
        "hsr",
        "ecity",
        "e-city",
        "jp nagar",
    ]:
        if o.lower() in q:
            outlet = {
                "hsr": "HSR Layout",
                "ecity": "Electronic City",
                "e-city": "Electronic City",
            }.get(o.lower(), o)
            break
    agg = (
        "Zomato"
        if "zomato" in q
        else "Swiggy" if "swiggy" in q else ("both" if "aggregator" in q else None)
    )
    follow = (
        len(q.split()) <= 7
        and state.last_tool is not None
        and (
            q.startswith(("and", "what about", "how about", "same", "now"))
            or agg
            or m
            or outlet
        )
    )

    if any(
        w in q
        for w in (
            "messy",
            "data quality",
            "data issue",
            "problems in the data",
            "flags",
            "errors in",
        )
    ):
        return "data_quality", {}
    if any(
        w in q
        for w in (
            "pay them all",
            "pay all",
            "pay everyone",
            "what happens to cash",
            "cash if we pay",
            "afford",
        )
    ):
        return "pay_vendors_cash_impact", {
            "scope": "all" if ("all" in q and "overdue" not in q) else "overdue"
        }
    if (
        "vendor" in q
        or "supplier" in q
        or "owe" in q
        and "catering" not in q
        or "payable" in q
        or "haven't we paid" in q
        or "unpaid" in q
    ):
        if "who is" in q or "details" in q:
            name = re.sub(r".*(?:vendor|supplier)\s+", "", question).strip(" ?")
            return "vendor_lookup", {"name": name}
        return "vendor_payables", {"overdue_only": "overdue" in q or "late" in q}
    if agg or "payout" in q or "settlement" in q:
        base = (
            dict(state.last_args)
            if follow and state.last_tool == "aggregator_reconciliation"
            else {"aggregator": "Zomato", "month": "2026-10"}
        )
        if agg:
            base["aggregator"] = agg
        if month:
            base["month"] = month
        if outlet:
            base["outlet"] = outlet
        if any(
            w in q
            for w in (
                "each outlet",
                "per outlet",
                "by outlet",
                "outlets",
                "biggest gap",
                "which gap",
            )
        ):
            base["by_outlet"] = True
        return "aggregator_reconciliation", base
    if "catering" in q or "receivable" in q or "clients owe" in q:
        return "catering_receivables", {"overdue_only": "overdue" in q}
    if "petty" in q:
        return "petty_cash", {"month": month, "outlet": outlet}
    if "variance" in q or "cashier" in q or "short at closing" in q or "rung" in q:
        return "cash_upi_variance", {"month": month, "outlet": outlet}
    if "bank" in q or "balance" in q or "cash position" in q:
        if any(w in q for w in ("upi", "card", "deposit", "reach", "mdr")):
            return "collections_check", {"month": month, "outlet": outlet}
        return "bank_summary", {"month": month}
    if any(w in q for w in ("upi", "card fee", "mdr", "cash deposit", "collections")):
        return "collections_check", {"month": month, "outlet": outlet}
    if any(w in q for w in ("purchase", "spend", "spent", "buying", "bills")):
        return "purchases_summary", {"month": month}
    if any(
        w in q
        for w in ("best", "worst", "rank", "top outlet", "performing", "did well")
    ):
        return "outlet_performance", {"month": month or "2026-11"}
    if follow and state.last_tool:
        base = dict(state.last_args)
        if month:
            base["month"] = month
        if outlet and "outlet" in _params(state.last_tool):
            base["outlet"] = outlet
        if agg and "aggregator" in _params(state.last_tool):
            base["aggregator"] = agg
        return state.last_tool, base
    channel = next((c for c in T.CHANNELS if c.lower() in q), None)
    return "sales_summary", {
        "month": month,
        "outlet": outlet,
        "channel": channel,
        "group_by": (
            "channel" if "channel" in q else ("outlet" if not outlet else "channel")
        ),
    }


def _params(tool: str) -> set:
    for name, _, props in TOOL_SPECS:
        if name == tool:
            return set(props)
    return set()


# ----------------------------------------------------------------------------- agent
class Accountant:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        max_history: int = 12,
    ):
        self.api_key = (
            api_key
            if api_key is not None
            else (os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY"))
        )
        self.base_url = base_url or os.getenv(
            "LLM_BASE_URL", "https://api.groq.com/openai/v1"
        )
        self.model = model or os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
        self.max_history = max_history
        self.chats: dict = {}
        self.client = None
        if self.api_key:
            from openai import OpenAI

            self.client = OpenAI(
                api_key=self.api_key, base_url=self.base_url, timeout=40, max_retries=2
            )

    def state(self, chat_id) -> ChatState:
        return self.chats.setdefault(chat_id, ChatState())

    def reset(self, chat_id):
        self.chats.pop(chat_id, None)

    # -- main entry
    def answer(self, chat_id, question: str) -> Reply:
        st = self.state(chat_id)
        reply = None
        if self.client:
            try:
                reply = self._answer_llm(st, question)
            except Exception as e:  # network, rate limit, bad tool args…
                log.warning("LLM path failed, using router: %s", e)
        if reply is None:
            reply = self._answer_router(st, question)
        st.history += [
            {"role": "user", "content": question},
            {"role": "assistant", "content": reply.text},
        ]
        st.history = st.history[-self.max_history :]
        st.last_question = question
        st.last_results = reply.results
        st.updated = time.time()
        return reply

    def _run(self, st: ChatState, name: str, args: dict) -> T.Result:
        res = T.run_tool(name, args)
        st.last_tool, st.last_args = name, {
            k: v for k, v in args.items() if v is not None
        }
        return res

    def _answer_router(self, st: ChatState, question: str) -> Reply:
        try:
            name, args = route(question, st)
            res = self._run(st, name, args)
            return Reply(res.text, [res], used_llm=False, verified=True)
        except ValueError as e:
            return Reply(str(e), [], used_llm=False, verified=True)

    def _answer_llm(self, st: ChatState, question: str) -> Reply:
        msgs = [
            {
                "role": "system",
                "content": SYSTEM.format(today=time.strftime("%d %b %Y")),
            }
        ]
        if st.last_tool:
            msgs.append(
                {
                    "role": "system",
                    "content": f"Previous tool call in this chat: {st.last_tool}({json.dumps(st.last_args)})",
                }
            )
        msgs += st.history
        msgs.append({"role": "user", "content": question})
        results: list[T.Result] = []
        tool_texts: list[str] = []
        for _ in range(4):
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=msgs,
                tools=openai_tools(),
                tool_choice="auto",
                temperature=0.1,
                max_tokens=1200,
            )
            msg = resp.choices[0].message
            if not msg.tool_calls:
                text = (msg.content or "").strip()
                break
            msgs.append(
                {
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in msg.tool_calls
                    ],
                }
            )
            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                    res = self._run(st, tc.function.name, args)
                    results.append(res)
                    out = res.for_llm()
                    tool_texts.append(out)
                except Exception as e:
                    out = f"ERROR: {e}"
                msgs.append(
                    {"role": "tool", "tool_call_id": tc.id, "content": out[:12000]}
                )
        else:
            text = ""
        if not results:
            # the model answered without data: only allow it if it contains no numbers
            if text and not extract_numbers(text):
                return Reply(text, [], used_llm=True, verified=True)
            return None
        if any(r.verbatim for r in results):
            # reconciliations mix two views (cash in a month vs that month's sales); the LLM tends to
            # pair figures across them, so the tool's own wording is sent as is.
            return Reply(
                "\n\n".join(r.text for r in results),
                results,
                used_llm=True,
                verified=True,
                note="verbatim tool text",
            )
        bad = unverified_numbers(text, tool_texts + [question]) if text else ["(empty)"]
        bad += mixed_views(text, results)
        if bad:
            log.warning(
                "Unverified numbers %s in LLM reply; sending tool text instead", bad
            )
            return Reply(
                "\n\n".join(r.text for r in results),
                results,
                used_llm=True,
                verified=False,
                note=f"LLM reply replaced: unverified numbers {bad[:5]}",
            )
        return Reply(text, results, used_llm=True, verified=True)


def footer(results: list, max_sources: int = 3) -> str:
    """Sources and flags, appended by code (not the LLM) so they are always accurate."""
    if not results:
        return ""
    src, flags = [], []
    for r in results:
        src += r.sources
        flags += r.flags
    src = list(dict.fromkeys(src))[:max_sources]
    lines = ["", "📎 *Where these numbers come from*"] + [f"– {s}" for s in src]
    return "\n".join(lines)
