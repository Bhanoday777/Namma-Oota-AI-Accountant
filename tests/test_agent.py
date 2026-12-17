"""The conversation layer: routing, follow-up memory, and the number guard."""

import json
from types import SimpleNamespace as NS

from accountant.agent import Accountant, unverified_numbers


def test_router_sample_questions_and_followups():
    a = Accountant(api_key="")
    a.answer(1, "How much did Zomato pay us in October, and does it match our sales?")
    assert a.state(1).last_args == {"aggregator": "Zomato", "month": "2026-10"}
    a.answer(1, "and Swiggy?")
    assert a.state(1).last_args == {"aggregator": "Swiggy", "month": "2026-10"}
    a.answer(1, "what about November")
    assert a.state(1).last_args == {"aggregator": "Swiggy", "month": "2026-11"}
    r = a.answer(1, "Which outlet did best last month?")
    assert "Koramangala" in r.text and "₹24,01,319" in r.text
    r = a.answer(1, "Which vendors haven't we paid, and how much do we owe them?")
    assert "₹42,11,215.50" in r.text
    r = a.answer(
        1,
        "Compare Zomato payouts to sales for each outlet in October. Which gap is biggest?",
    )
    assert a.state(1).last_args.get("by_outlet") is True
    r = a.answer(
        1,
        "Which vendors are overdue, and what happens to cash if we pay them all this week?",
    )
    assert (
        a.state(1).last_tool == "pay_vendors_cash_impact" and "₹18,60,082.70" in r.text
    )


def test_number_guard():
    src = ["Paid **₹23,00,066.65** … sales ₹28,83,611 … 25.1% of sales"]
    assert (
        unverified_numbers("Zomato paid ₹23,00,066.65, 25.1% of ₹28,83,611 sales.", src)
        == []
    )
    assert unverified_numbers("Zomato paid ₹23,00,067.", src) == ["2300067.0"]
    assert unverified_numbers("about 23 lakh", src)  # unit conversions are refused
    assert (
        unverified_numbers("over 3 weeks in 2026", src) == []
    )  # small counts and years are fine


class FakeLLM:
    """Plays the LLM: first asks for a tool, then answers with given text."""

    def __init__(self, tool, args, final):
        self.tool, self.args, self.final, self.calls = tool, args, final, 0
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kw):
        self.calls += 1
        if self.calls == 1:
            tc = NS(
                id="t1", function=NS(name=self.tool, arguments=json.dumps(self.args))
            )
            return NS(choices=[NS(message=NS(content="", tool_calls=[tc]))])
        return NS(choices=[NS(message=NS(content=self.final, tool_calls=None))])


def test_llm_reply_kept_when_numbers_match():
    a = Accountant(api_key="")
    a.client = FakeLLM(
        "outlet_performance",
        {"month": "2026-11"},
        "**Koramangala** did best with ₹24,01,319 of net sales.",
    )
    r = a.answer(9, "best outlet last month?")
    assert r.used_llm and r.verified and r.text.startswith("**Koramangala**")


def test_llm_reply_replaced_when_a_number_is_invented():
    a = Accountant(api_key="")
    a.client = FakeLLM(
        "outlet_performance",
        {"month": "2026-11"},
        "Koramangala did best with ₹24,50,000.",
    )
    r = a.answer(9, "best outlet last month?")
    assert r.used_llm and not r.verified
    assert "₹24,01,319" in r.text  # the tool's own wording was sent instead


def test_llm_reply_replaced_when_views_are_mixed():
    a = Accountant(api_key="")
    a.client = FakeLLM(
        "aggregator_reconciliation",
        {"aggregator": "Zomato", "month": "2026-10"},
        "₹39,233.87 is still owed: two payouts (₹1,18,926.12) never arrived.",
    )
    r = a.answer(5, "zomato october?")
    assert (
        "A. Cash view" in r.text
        and "₹1,18,926.12) never arrived." not in r.text.split("B. Sales view")[1]
    )
