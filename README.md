# Namma Oota Kitchens – AI Accountant (Telegram bot)

Ask a finance question in Telegram, by typing or with a voice note, and get the answer worked out from the data right then. Each reply says where its numbers came from and flags messy data. Tap **📄 PDF** or **📝 Word** under any answer for a file with full tables, a chart, sources and data flags.

> "How much did Zomato pay us in October, and does it match our sales?"
>
> **Zomato paid ₹23,00,066.65 into the bank in October** (38 credits). On the sales side it matches: Zomato's statements report the same net order value as our POS for every week. October Zomato net sales were ₹28,83,611. ₹7,22,523.50 (25.1%) went on commission, GST on commission, ads, penalties and TDS. ⚠️ ₹39,233.87 is still owed for October's sales: Malleshwaram's 28 Sep–4 Oct payout never arrived, and Whitefield and Koramangala were each paid short. (The bot's full reply also shows the cash view and sales view separately; this is shortened.)
> 📎 Bank statement rows 673–679, … · Aggregator payouts (40 rows) · Daily sales, Channel = Zomato, Oct-2026

**Live bot:** [t.me/Lekka_bot](https://t.me/Lekka_bot) (hosted on Render's free plan, so the first reply after a quiet spell can take up to a minute) · **Demo video:** see the link in my submission email

The AI never does the maths. Python does, and a check throws out any number the AI makes up.

---

## How it works

```
Telegram (text / voice)
   │  voice → Whisper (Groq) → text
   ▼
LLM (Groq, gpt-oss-120b) ── only chooses a tool and words the reply
   │  tool call, e.g. aggregator_reconciliation(aggregator="Zomato", month="2026-10")
   ▼
Finance tools (pandas) ──── do ALL the arithmetic on the cleaned sheets
   │  answer text + tables + sources + data flags
   ▼
Number guard ────────────── every number in the LLM's reply must appear in the tool output,
   │                        otherwise the tool's own wording is sent instead
   ▼
Reply + "where these numbers come from" + 📄 PDF / 📝 Word buttons
```

1. **Load and clean** (`accountant/loader.py`). The workbook is read once at start-up. Every fix is logged as a data-quality issue with its Excel row numbers. Every formula column (payout expected, balances, invoice totals, variances) is recomputed in Python and compared with the value Excel cached.
2. **Finance tools** (`accountant/tools.py`): 13 deterministic functions. Each returns the worded answer, the rows behind it, source citations (sheet, filter, row numbers, column) and the data flags that touch it.
   | Tool | Answers |
   |---|---|
   | `aggregator_reconciliation` | Swiggy/Zomato money received vs POS sales, deductions, short or missing payouts, per-outlet gaps |
   | `vendor_payables` | who we owe, ageing (not due / 1-30 / 31-60 / 61-90 / 90+), oldest bills |
   | `pay_vendors_cash_impact` | bank balance after paying overdue or all vendors, with the week's salary, rent and incoming payouts |
   | `outlet_performance` | outlet ranking, growth, average order, aggregator share, contribution before salaries |
   | `sales_summary` | net/gross sales, discounts and orders by outlet, channel, month or day |
   | `collections_check` | did UPI, card and cash reach the bank (POS vs settlements, card fee %, cash deposit gaps) |
   | `catering_receivables`, `purchases_summary`, `cash_upi_variance`, `petty_cash`, `bank_summary`, `vendor_lookup`, `data_quality` | as named |
3. **Conversation** (`accountant/agent.py`). The LLM gets the tools as function definitions plus the last 12 messages and the previous tool call, so follow-ups work: "and Swiggy?", "what about September?", "which outlet?". If there is no LLM key, or the LLM fails, a keyword router picks the tool instead, with the same follow-up memory and the same numbers.
4. **Files** (`accountant/report.py`). A PDF (reportlab) or Word file (python-docx) is built on request, with a matplotlib chart.

## How the numbers are checked

`pytest` runs 39 checks. The oracle is the workbook itself, never the bot's own output:

* **Summary sheet:** net sales by outlet × month and channel × month (39 figures), purchases by location, vendor payables outstanding, catering receivable, aggregator open items and the bank closing balance all match the cached Summary values.
* **Independent recomputation:** the three sample questions and both bonus questions are recomputed straight from raw rows with `openpyxl`, not through the bot's loader. Zomato's October bank credits = Σ Amount received = the bot's figure. Unpaid vendors and overdue totals are summed bill by bill. The overdue total equals the Vendor payables sheet's overdue buckets, vendor by vendor.
* **Settlement spreading is lossless:** when weekly settlements are spread over days to answer month questions, they add back to every one of the 208 settlements to the paisa.
* **Data integrity:** the bank running balance holds on every line; every payout UTR and vendor payment ref is in the bank; settlement net order value = POS net sales for all 208 weeks; due date = invoice date + vendor credit days for all 150 bills, including the 40 typed as text.
* **Number guard (runtime):** a reply with any number not found in the tool output is replaced by the tool's text. This is tested with a fake LLM that invents a figure.

```bash
python -m pytest -q        # 39 passed
```

## Messy data it catches (and says so in answers)

| Sheet | Problem | Handling |
|---|---|---|
| Purchase invoices | 40 invoice dates typed as text in 3 formats (`01-09-2026`, `02/09/26`, `04 Sep 2026`) | parsed day-first, each checked against due date − credit days |
| Purchase invoices | 49 bills spell the vendor differently from the master (40 variants); short names like "Green Valley" and "Shree Balaji" belong to different vendors | always grouped by Vendor ID |
| Purchase invoices | 11 bills missing a GSTIN the vendor master has | flagged (input tax credit at risk) |
| Aggregator payouts | 2 payouts never received (₹1,18,926.12), 7 short-paid (₹15,710); sales after 29 Nov in no settlement yet | shown as money owed / pending in payout answers |
| Petty cash | 24 rows use outlet codes (BLR01) instead of names; 57 spends (₹27,780) without bills; 11 blank payees | mapped / flagged |
| Cash-UPI variance | outlet misspelt ("Kormangala", "Indira Nagar", "Malleswaram") | fuzzy-matched to the outlet master |
| Bank statement | 127 cash deposits name only the cashier; 35 narrations are cut short with no invoice no. | cashier → outlet via the Outlets sheet; bills matched by payment ref |
| Catering invoices | 3 "Part paid" invoices are past due | counted as overdue |

Ask the bot "what's wrong with the data?" or send `/flags`.

## Assumptions

* **Today:** the data ends on 30 Nov 2026, so "last month" and "this month" mean November 2026, and balances and ageing are as of 30 Nov (same as the Vendor payables sheet).
* **"How much did Zomato pay us in October":** money that reached the bank in October (bank statement, by payout date). **"Does it match our sales":** October POS sales followed through to cash. Weekly settlements straddle month ends, so commission, GST and penalties are taken from each day's POS row, which ties exactly. Ads and TDS, and the money received, are spread over the week by each day's share of net order value. The answer gives both views.
* **"Gap" per outlet:** POS net sales − money received for that outlet's October sales. The reply splits it into normal fees and money the aggregator still owes.
* **"Did best":** highest net sales (as in the Summary sheet). The reply also gives growth and a contribution figure (sales − aggregator fees − purchases billed to the outlet − rent − power − petty cash, before salaries and central kitchen costs, which aren't split by outlet).
* **"This week" for paying vendors:** 1–7 Dec 2026, the week after the data ends. Salary (₹32,40,000 on the 1st) and rent (₹18,45,000 on the 5th) follow the Sep–Nov pattern and are labelled as estimates. Pending aggregator payouts (2–3 Dec) are added. Daily UPI, card and cash collections are mentioned but not counted.
* **Overdue:** due date before 30 Nov 2026. Bills due on 30 Nov are "not yet due", matching the Vendor payables sheet formula.
* Net sales exclude GST. Purchases are invoice totals including GST, as in the Summary sheet.

## Run it locally (VS Code)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then put your TELEGRAM_BOT_TOKEN and GROQ_API_KEY in .env
python -m pytest -q           # 39 passed
python ask.py "Which outlet did best last month?"   # terminal chat, no Telegram needed
python bot.py                 # start the Telegram bot (long polling)
```

The LLM provider is swappable in `.env` (`LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`) and works with any OpenAI-compatible API, such as Groq, Gemini or OpenRouter.

## Deploy (free, on Render)

1. Push the repo to GitHub, then in Render choose **New → Blueprint** and pick the repo (it reads `render.yaml`).
2. Set `TELEGRAM_BOT_TOKEN`, `GROQ_API_KEY`, and `WEBHOOK_URL` = the service URL Render gives you (e.g. `https://namma-oota-ai-accountant.onrender.com`).
3. With `WEBHOOK_URL` set, the bot runs in webhook mode on `$PORT`. Free instances sleep when idle, so the first message after a quiet spell takes about 30–50 seconds; Telegram retries delivery, so nothing is lost.

## Choices I made

* **Telegram**, because it has a free bot API, voice notes and file sending, and I could test it on my own phone.
* **Render free plan**, because it costs nothing. The trade-off is the slow first reply after idle.
* **Payout answers are sent as the tool wrote them.** The LLM kept mixing "money received in October" with "October's sales followed to cash", so for Swiggy and Zomato I stopped letting it reword the answer.
* **No phone-call or spoken-reply mode.** The brief lists it as a bonus. I decided it wasn't worth the extra moving parts over getting the numbers right.

## How AI tools were used

* **Claude (Anthropic)** wrote most of the code and tests with me, and helped me spot the messy data in the sheets. I picked the design: the AI only chooses which calculation to run and words the answer, and Python does all the maths.
* **How I checked it:** I ran the 39 tests locally, then asked the live bot the sample questions and compared the numbers with the sheet. Two answers mixed up cash received and sales for the month, so I sent them back for a fix.
* **Groq `openai/gpt-oss-120b`** at runtime picks the tool and words the reply. **Whisper** handles voice notes. Neither does any arithmetic.

## Project layout

```
bot.py                 Telegram bot (text, voice, PDF/Word buttons, /start /help /flags /reset)
ask.py                 same brain in the terminal
accountant/loader.py   read + clean the workbook, data-quality log, formula re-checks
accountant/tools.py    13 finance tools (all the maths)
accountant/agent.py    LLM tool-calling, chat memory, number guard, keyword fallback
accountant/report.py   PDF / Word builder with charts
tests/                 39 checks against the workbook
data/                  the data pack (dummy data)
```
