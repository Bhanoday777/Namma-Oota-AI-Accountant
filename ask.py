"""Ask the accountant from the terminal, no Telegram needed.

    python ask.py                      # interactive chat (keeps follow-up memory)
    python ask.py "Which outlet did best last month?"
    python ask.py --pdf "Which vendors are overdue?"   # also writes answer.pdf
"""
import sys

from dotenv import load_dotenv

load_dotenv()

from accountant.agent import Accountant, footer  # noqa: E402
from accountant.report import build_pdf  # noqa: E402


def main():
    args = sys.argv[1:]
    pdf = "--pdf" in args
    args = [a for a in args if a != "--pdf"]
    acc = Accountant()
    print(f"[LLM: {acc.model if acc.client else 'off – keyword router'}]")
    qs = [" ".join(args)] if args else None
    while True:
        q = qs.pop(0) if qs else (input("\nYou: ").strip() if qs is None else None)
        if not q:
            break
        r = acc.answer("cli", q)
        print("\n" + r.text + footer(r.results))
        if not r.verified:
            print(f"\n[{r.note}]")
        if pdf and r.results:
            open("answer.pdf", "wb").write(build_pdf(q, r.text, r.results))
            print("\n[wrote answer.pdf]")
        if qs == []:
            break


if __name__ == "__main__":
    main()
