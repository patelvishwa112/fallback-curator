"""Generates fallback_curator/sample_data/sample_utterances.csv --
entirely synthetic, fictional-financial-company fallback utterances (no
real user data, safe to redistribute) for the zero-setup quickstart and
the bundled example ground truth in examples/.

Deliberately messy in the ways spec V2 describes real fallback logs being
messy: short/incomplete fragments, keyword-only utterances, informal
casing/punctuation, a few misspellings, plus a chunk of genuinely
off-topic "background" content so the demo corpus has a real haystack to
search, not just the target topics.

Run: python scripts/generate_sample_data.py
"""
from __future__ import annotations

import csv
import datetime as dt
import random
from pathlib import Path

RNG = random.Random(42)

OUT_PATH = Path(__file__).resolve().parent.parent / "fallback_curator" / "sample_data" / "sample_utterances.csv"

# ---------------------------------------------------------------------------
# Topic templates. Each topic is a list of natural phrasings; a handful of
# short/fragment/keyword-only variants are appended per topic to exercise
# spec §43's "handling short utterances" requirement.
# ---------------------------------------------------------------------------
TOPICS: dict[str, list[str]] = {
    "account_closure": [
        "How do I close my savings account?",
        "Can I shut down my checking account online?",
        "I want to cancel my account, what's the process?",
        "How do I terminate my account permanently?",
        "I don't need this account anymore, how do I close it",
        "What happens to my balance if I close my account?",
        "Can I close a joint account by myself?",
        "Is there a fee to close my account early?",
        "How long does it take to close an account?",
        "I want to shut down my savings account before the end of the month",
        "close account",
        "how to cancel acct",
        "account closure",
        "shut down my acount",  # deliberate misspelling
        "close my account pls",
    ],
    "account_closed_unexpectedly": [
        "Why was my account closed without notice?",
        "My account got closed and I don't know why",
        "Someone closed my account, what happened?",
        "Why is my account suddenly restricted?",
        "My account was terminated, how do I appeal?",
        "account closed suddenly",
        "why is my acct locked",
    ],
    "apr_fees": [
        "What is the APR on my credit card?",
        "How much are your account maintenance fees?",
        "What's the interest rate on a personal loan?",
        "Why was I charged a monthly fee?",
        "Can you explain the APY on my savings account?",
        "What are the fees for international transactions?",
        "Is there a minimum balance fee?",
        "How do I avoid monthly service charges?",
        "apr",
        "what are the fees",
        "intrest rate",  # deliberate misspelling
        "monthly fee?",
    ],
    "card_dispute": [
        "I want to dispute a charge on my card",
        "There's a fraudulent transaction on my account",
        "I didn't make this purchase, how do I report it?",
        "Someone used my card without permission",
        "How do I file a chargeback?",
        "I was charged twice for the same purchase",
        "This charge looks suspicious, what do I do?",
        "How long does a dispute investigation take?",
        "dispute a charge",
        "fraud on my card",
        "didnt make this purchse",  # deliberate misspelling
    ],
    "password_reset": [
        "I can't log into my account, forgot my password",
        "How do I reset my online banking password?",
        "I'm locked out of my account",
        "My password isn't working, what do I do?",
        "How do I change my login credentials?",
        "I forgot my username and password",
        "reset password",
        "locked out",
        "cant log in",
        "forgot pw",
    ],
    "loan_application": [
        "How do I apply for a personal loan?",
        "What's the status of my mortgage application?",
        "What documents do I need for a loan application?",
        "How long does loan approval take?",
        "Can I check my loan eligibility online?",
        "What's the minimum credit score for a car loan?",
        "How do I apply for a home equity loan?",
        "loan application status",
        "apply for loan",
        "mortgage status",
    ],
    "mobile_app_issues": [
        "The mobile app keeps crashing when I try to check my balance",
        "I can't log into the app on my phone",
        "The app won't load, is there an outage?",
        "How do I update the banking app?",
        "Mobile deposit isn't working for me",
        "The app shows the wrong balance",
        "app keeps crashing",
        "app wont open",
        "mobile deposit not working",
    ],
    "direct_deposit": [
        "How do I set up direct deposit for my paycheck?",
        "My direct deposit didn't show up this month",
        "How do I change my direct deposit information?",
        "Can I split my direct deposit between two accounts?",
        "direct deposit not showing",
        "set up direct deposit",
        "change direct deposit info",
    ],
    "wire_transfer": [
        "How do I send an international wire transfer?",
        "What's the daily limit for wire transfers?",
        "My wire transfer failed, what happened?",
        "How long does a wire transfer take to arrive?",
        "What are the fees for an international wire?",
        "wire transfer failed",
        "international wire fees",
        "transfer limit",
    ],
    "statement_request": [
        "How do I download my account statement?",
        "I need my tax documents for this year",
        "Where can I find my transaction history?",
        "How do I get a paper statement mailed to me?",
        "I need a statement from six months ago",
        "download statement",
        "need tax documents",
        "transaction history",
    ],
    "overdraft": [
        "Why was I charged an overdraft fee?",
        "How does overdraft protection work?",
        "My transaction was declined due to insufficient funds",
        "Can I opt out of overdraft coverage?",
        "How do I avoid overdraft fees?",
        "overdraft fee",
        "declined insufficient funds",
        "opt out of overdraft",
    ],
}

# Background / off-topic utterances: general customer-service noise that
# should NOT match any of the topics above, so the demo corpus has a real
# haystack rather than being 100% target-topic content.
BACKGROUND = [
    "How do I speak to a human representative?",
    "Your app is so slow, please fix it",
    "This is ridiculous, I've been waiting for 20 minutes",
    "What are your customer service hours?",
    "Do you have a branch near downtown?",
    "How do I update my mailing address?",
    "Can I order new checks?",
    "What's the routing number for wire transfers?",
    "How do I set up a savings goal in the app?",
    "Do you offer student accounts?",
    "What credit cards do you offer?",
    "How do I refer a friend for a bonus?",
    "Can I open a joint account with my spouse?",
    "What's your routing number?",
    "How do I order a replacement debit card?",
    "Is there a fee for using an out-of-network ATM?",
    "How do I enable two-factor authentication?",
    "Can I use Apple Pay with my card?",
    "What's the interest rate on your CDs?",
    "How do I set up account alerts?",
    "thanks",
    "ok got it",
    "hi",
    "test",
    "How do I close a support ticket?",
    "Can I schedule an appointment with a banker?",
    "What ID do I need to open an account?",
    "How do I add a beneficiary to my account?",
    "Do you support Zelle transfers?",
    "How do I dispute my credit score?",
    "What's your privacy policy?",
    "How do I unsubscribe from marketing emails?",
    "Can I get a business account?",
    "How do I link an external bank account?",
    "What happens to my rewards points if I don't use them?",
    "How do I set a travel notice on my card?",
    "Can I freeze my card temporarily?",
    "How do I increase my credit limit?",
    "What is a good credit score?",
    "How do I add a co-signer to my loan?",
    "Can minors have their own account?",
]


def _casing_noise(text: str) -> str:
    r = RNG.random()
    if r < 0.15:
        return text.lower()
    if r < 0.20:
        return text.upper()
    return text


def _punctuation_noise(text: str) -> str:
    if RNG.random() < 0.2 and text.endswith("?"):
        return text[:-1]
    return text


def build_rows() -> list[dict]:
    rows = []
    week1 = dt.date(2025, 1, 6)
    uid = 0

    def add(text: str, topic: str):
        nonlocal uid
        uid += 1
        day_offset = RNG.randint(0, 364)
        event_date = week1 + dt.timedelta(days=day_offset)
        text = _punctuation_noise(_casing_noise(text))
        rows.append(
            {
                "utterance_id": f"u{uid:05d}",
                "session_id": f"session_{RNG.randint(1, 180)}",
                "message_id": f"m{uid:05d}",
                "event_date": event_date.isoformat(),
                "utterance_text": text,
                "topic": topic,  # extra column, harmless -- ignored by column_map unless mapped
            }
        )

    for topic, templates in TOPICS.items():
        for t in templates:
            add(t, topic)
    for t in BACKGROUND:
        add(t, "background")

    RNG.shuffle(rows)
    return rows


def main():
    rows = build_rows()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {OUT_PATH}")
    from collections import Counter

    print(Counter(r["topic"] for r in rows))


if __name__ == "__main__":
    main()
