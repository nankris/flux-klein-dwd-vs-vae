#!/usr/bin/env python3
"""Recalculate summary statistics from the committed per-image CSV (CPU only)."""
import csv
import json
import statistics
from pathlib import Path

root = Path(__file__).resolve().parent / "results"
with (root / "per_image.csv").open(newline="") as f:
    rows = list(csv.DictReader(f))
with (root / "summary.json").open() as f:
    summary = json.load(f)

def mean(key, subset):
    return round(statistics.mean(float(r[key]) for r in subset if r[key] != ""), 4)

checks = {}
for key in summary["quality_overall"]:
    checks[f"quality_overall.{key}"] = (mean(key, rows), summary["quality_overall"][key])
latency = {"text_encode_mean": "text_encode_ms", "decode_vae_mean": "decode_vae_ms", "decode_dwd_mean": "decode_dwd_ms", "e2e_no_text_vae_mean": "e2e_vae_no_text_ms", "e2e_no_text_dwd_mean": "e2e_dwd_no_text_ms", "e2e_total_vae_mean": "e2e_vae_total_ms", "e2e_total_dwd_mean": "e2e_dwd_total_ms"}
for key, column in latency.items():
    checks[f"latency_ms.{key}"] = (mean(column, rows), summary["latency_ms"][key])
for cat, values in summary["by_category"].items():
    subset = [r for r in rows if r["category"] == cat]
    for key, expected in values.items():
        column = key.replace("ocr_match_rate_", "ocr_match_")
        actual = len(subset) if key == "n" else mean(column, subset)
        checks[f"by_category.{cat}.{key}"] = (actual, expected)
for name, (actual, expected) in checks.items():
    print(f"{name}: {actual} (committed: {expected}) {'OK' if actual == expected else 'MISMATCH'}")
if any(actual != expected for actual, expected in checks.values()):
    raise SystemExit(1)
