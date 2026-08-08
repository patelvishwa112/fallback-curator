"""Demo: run the evaluation harness against the bundled sample dataset,
using its own "topic" column as ground truth (see
scripts/generate_sample_data.py -- that column is synthetic-but-known,
exactly the kind of small labeled benchmark spec V2 §54 asks you to build
before trusting a retrieval pipeline's behavior).

    python examples/run_eval_demo.py

For your OWN data, replace `build_cases_from_labels` with hand-built
`EvalCase` objects (see fallback_curator/eval/harness.py) -- most real
ground truth doesn't come pre-labeled in the source table.
"""
from __future__ import annotations

from fallback_curator import build_index, load_and_prepare_corpus, load_pipeline_config
from fallback_curator.eval import build_cases_from_labels, run_variant_sweep

DESCRIPTIONS = {
    "account_closure": "Customer wants to close or cancel their bank account.",
    "apr_fees": "Customer is asking about interest rates, APR, or account fees.",
    "card_dispute": "Customer wants to dispute a charge or report card fraud.",
    "password_reset": "Customer is locked out or needs to reset their login password.",
    "loan_application": "Customer wants to apply for or check status of a loan.",
    "mobile_app_issues": "Customer is reporting a problem with the mobile banking app.",
    "direct_deposit": "Customer wants to set up or troubleshoot direct deposit.",
    "wire_transfer": "Customer wants to send or troubleshoot a wire transfer.",
    "statement_request": "Customer wants an account statement or transaction history.",
    "overdraft": "Customer is asking about overdraft fees or protection.",
    "account_closed_unexpectedly": "Customer's account was closed or restricted and they want to know why.",
}


def main():
    config = load_pipeline_config("balanced")
    corpus, stats = load_and_prepare_corpus(config)
    print(f"corpus: {stats}")

    cases = build_cases_from_labels(corpus, label_column="topic", descriptions=DESCRIPTIONS, n_held_in=2, max_examples=15)
    print(f"built {len(cases)} eval cases from the bundled sample data's topic labels")

    index = build_index(corpus, config)
    results = run_variant_sweep(index, cases, config, variants=["keyword_only", "lexical_full", "proposed"])

    print(f"\n{'variant':<16} {'recall@pool':>12} {'precision@final':>16} {'recall@final':>14} {'diversity':>10}")
    for variant, res in results.items():
        agg = res["aggregate"]
        print(
            f"{variant:<16} {agg['recall_at_pool']:>12.3f} {agg['precision_at_final']:>16.3f} "
            f"{agg['recall_at_final']:>14.3f} {agg['diversity_ratio']:>10.3f}"
        )


if __name__ == "__main__":
    main()
