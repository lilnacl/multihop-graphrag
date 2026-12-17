"""Select a measured configuration using the archived benchmark, without ML dependencies."""

import argparse
import csv
from pathlib import Path

METRICS = ("recall", "fact", "all", "hit", "mrr")
RESULTS = Path(__file__).resolve().parent / "results" / "metrics.csv"


def choose(rows, budget, metric="recall", *, no_bge=False, require_stop=False):
    candidates = (
        row
        for row in rows
        if float(row["prompt"]) <= budget
        and (not no_bge or float(row["encoder"]) == 0)
        and (not require_stop or float(row["null_f1"]) > 0)
    )
    return max(
        candidates,
        key=lambda row: (
            float(row[metric]),
            -float(row["prompt"]),
            -float(row["encoder"]),
        ),
        default=None,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Подбор режима по среднему размеру промпта"
    )
    parser.add_argument(
        "budget", type=int, help="Лимит среднего числа токенов cl100k_base"
    )
    parser.add_argument("--metric", choices=METRICS, default="recall")
    parser.add_argument(
        "--no-bge", action="store_true", help="Исключить режимы с энкодером"
    )
    parser.add_argument(
        "--require-stop", action="store_true", help="Только режимы с ранним отказом"
    )
    args = parser.parse_args()
    with RESULTS.open(encoding="utf-8", newline="") as stream:
        row = choose(
            csv.DictReader(stream),
            args.budget,
            args.metric,
            no_bge=args.no_bge,
            require_stop=args.require_stop,
        )
    if row is None:
        parser.error("Среди измеренных режимов нет подходящего по бюджету и фильтрам.")
    print(f"{row['method']}  ·  k ≤ {row['k']}")
    print(f"Промпт {float(row['prompt']):.1f}  ·  BGE {float(row['encoder']):.1f}")
    print("  ·  ".join(f"{key} {float(row[key]):.2%}" for key in (*METRICS, "null_f1")))


if __name__ == "__main__":
    main()
