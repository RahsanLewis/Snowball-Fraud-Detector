"""Check that the demo gives the same scores here as on the Mac the model was trained on.

Usage:
    python scripts/check_demo_scores.py                      # score the examples in this environment
    python scripts/check_demo_scores.py --url https://...    # send them to a running demo API
    python scripts/check_demo_scores.py --save               # rewrite the expected results (see below)

Render runs the first form at the end of its build, so a server that scores differently is never
deployed. The threshold, the alert and the rules must match exactly. Scores may differ by up to
TOLERANCE, because processors round differently.

Use ``--save`` only on the machine that trained the model, after retraining it, or changing a rule, on purpose.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

from fraud_detector.demo_api import SCORE_PATH, DemoPurchase, load_checked_model, score_demo_purchase

EXAMPLES_FILE = Path(__file__).resolve().parents[1] / "tests" / "demo_examples.json"
COMPARED_EXACTLY = ["threshold", "alert", "not_enough_history", "habit_rule_applied",
                    "large_purchase_rule_applied"]
TOLERANCE = 1e-6
WAKE_UP_SECONDS = 180  # a sleeping Render service takes a minute or more to answer


def score_here(purchases: list[dict]) -> list[dict]:
    saved = load_checked_model()
    return [score_demo_purchase(DemoPurchase(**purchase), saved).model_dump() for purchase in purchases]


def score_at(url: str, purchases: list[dict]) -> list[dict]:
    results = []
    for purchase in purchases:
        request = urllib.request.Request(url.rstrip("/") + SCORE_PATH, data=json.dumps(purchase).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=WAKE_UP_SECONDS) as response:
            results.append(json.load(response))
    return results


def differences(expected: dict, actual: dict) -> list[str]:
    found = [f"{name} is {actual[name]}, expected {expected[name]}"
             for name in COMPARED_EXACTLY if actual[name] != expected[name]]
    if not abs(actual["score"] - expected["score"]) <= TOLERANCE:
        found.append(f"score is {actual['score']}, expected {expected['score']}")
    return found


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the demo's scores against the saved ones.")
    where = parser.add_mutually_exclusive_group()
    where.add_argument("--url", help="a running demo API, for example http://localhost:8001")
    where.add_argument("--save", action="store_true", help="rewrite the expected results from this machine")
    options = parser.parse_args(arguments)

    examples = json.loads(EXAMPLES_FILE.read_text())
    purchases = [example["purchase"] for example in examples]
    results = score_at(options.url, purchases) if options.url else score_here(purchases)

    if options.save:
        kept = ["score", *COMPARED_EXACTLY]
        examples = [{"purchase": purchase, "expected": {name: result[name] for name in kept}}
                    for purchase, result in zip(purchases, results)]
        EXAMPLES_FILE.write_text(json.dumps(examples, indent=2) + "\n")
        print(f"Saved {len(examples)} expected results to {EXAMPLES_FILE.name}.")
        return 0

    failed = 0
    for example, result in zip(examples, results, strict=True):
        found = differences(example["expected"], result)
        failed += bool(found)
        print(f"{'DIFFERS' if found else 'same':<8} {result['score']:.6f}  {example['purchase']}")
        for difference in found:
            print(f"         {difference}")
    print(f"{len(examples) - failed} of {len(examples)} examples match.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
