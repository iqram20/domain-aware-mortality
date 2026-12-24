#!/usr/bin/env python3
"""Read-only reviewer audit: locate saved metrics matching the submitted mortality manuscript.

This is a provenance search, not model selection or independent validation.
Only aggregate metric records and artifact filenames are printed.
"""
import argparse
import csv
import math
import re
from pathlib import Path

TARGET = {"AUROC": (0.9746, 4), "AUPRC": (0.2959, 4),
          "Brier": (0.001959, 6), "Threshold": (0.003909, 6),
          "TP": (43, 0), "FP": (1174, 0), "FN": (4, 0),
          "TN": (18746, 0), "N": (19967, 0), "Events": (47, 0)}

ALIASES = {
    "model": ("model", "model_name", "classifier"),
    "AUROC": ("AUROC", "ROC_AUC", "AUC_ROC"),
    "AUPRC": ("AUPRC", "PR_AUC", "average_precision"),
    "Brier": ("Brier", "Brier_score", "Brier_loss"),
    "Threshold": ("Applied_test_threshold", "Threshold", "operating_threshold", "threshold_probability"),
    "TP": ("TP", "true_positives"), "FP": ("FP", "false_positives"),
    "FN": ("FN", "false_negatives"), "TN": ("TN", "true_negatives"),
    "N": ("N", "n", "encounters"), "Events": ("Events", "Deaths", "n_events"),
}
CORE = ("AUROC", "AUPRC", "Brier")
SOURCE_NAMES = (
    "config.json", "hybrid_metadata.json", "hybrid_blend_weight_search.csv",
    "variance_filtered_out_features_all_folds.csv",
    "variance_filter_all_folds.csv", "paired_bootstrap",
    "bootstrap_confidence_intervals", "predictions", "probabilities",
    "leave_one_domain", "eye_ear", "recalibrat", "manifest",
)

def norm(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())

def fields(headers):
    by_norm = {norm(key): key for key in headers if key}
    return {key: next((by_norm[norm(a)] for a in aliases
                       if norm(a) in by_norm), None)
            for key, aliases in ALIASES.items()}

def number(value):
    try:
        x = float(str(value).strip().replace(",", ""))
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None

def matches(key, value):
    if value is None:
        return False
    target, digits = TARGET[key]
    if digits == 0:
        return value == target
    return abs(value - target) <= 0.5 * 10 ** (-digits) + 1e-12

def run_parent(path, root):
    for p in path.parents:
        if p == root:
            break
        if (p / "config.json").is_file() or p.name.startswith("run_"):
            return p
    return path.parent

def search(root):
    candidates, errors = [], []
    for path in sorted(root.rglob("*.csv")):
        name = path.name.lower()
        if not any(word in name for word in ("metric", "performance", "summary", "comparison", "table")):
            continue
        try:
            with path.open(encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                cols = fields(reader.fieldnames or [])
                if not all(cols[k] for k in ("model", *CORE)):
                    continue
                for row in reader:
                    model = row.get(cols["model"], "")
                    label = norm(model)
                    if "hybrid" not in label or "blend" not in label:
                        continue
                    values = {k: number(row.get(cols[k])) if cols[k] else None for k in TARGET}
                    if any(values[k] is None for k in CORE):
                        continue
                    good = [k for k, v in values.items() if matches(k, v)]
                    bad = [k for k, v in values.items() if v is not None and k not in good]
                    missing = [k for k, v in values.items() if v is None]
                    distance = (abs(values["AUROC"] - TARGET["AUROC"][0])
                                + abs(values["AUPRC"] - TARGET["AUPRC"][0])
                                + 100 * abs(values["Brier"] - TARGET["Brier"][0]))
                    candidates.append((path, model, values, good, bad, missing, distance))
        except (OSError, UnicodeError, csv.Error) as exc:
            errors.append((path, str(exc)))
    candidates.sort(key=lambda x: (-sum(k in x[3] for k in CORE), -len(x[3]), len(x[4]), x[6], str(x[0])))
    return candidates, errors

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="INSPIRE Results root")
    parser.add_argument("--top", type=int, default=15, help="Maximum candidate records printed")
    parser.add_argument("--prior-run", type=Path, default=None, help="Previously audited run, optional")
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.is_dir():
        parser.error(f"Results root not found: {root}")
    if args.top < 1:
        parser.error("--top must be positive")
    print("MANUSCRIPT-MATCHED RESULT SEARCH (READ ONLY)")
    print("Root:", root)
    print("Manuscript targets:", {k: v[0] for k, v in TARGET.items()})
    candidates, errors = search(root)
    print("Candidate aggregate rows:", len(candidates))
    full = [c for c in candidates if not c[4] and not c[5]]
    core = [c for c in candidates if all(k in c[3] for k in CORE)]
    print("Full matches:", len(full), "| Core metric matches:", len(core))
    for i, (path, model, values, good, bad, missing, dist) in enumerate(candidates[:args.top], 1):
        print(f"\nCANDIDATE {i}: {path}")
        print("Model:", model)
        print("Values:", values)
        print("Matched:", ", ".join(good) or "none")
        print("Mismatch:", ", ".join(bad) or "none")
        print("Not available:", ", ".join(missing) or "none")
        print("Associated artifact directory:", run_parent(path, root))
    parents = {run_parent(c[0], root) for c in candidates[:min(args.top, 3)]}
    if args.prior_run:
        prior = args.prior_run.resolve()
        if prior.is_dir():
            parents.add(prior)
        else:
            print("WARNING: prior run not found:", prior)
    for parent in sorted(parents):
        print("\nARTIFACT INVENTORY:", parent)
        hits = [p for p in sorted(parent.rglob("*"))
                if p.is_file() and any(term in p.name.lower() for term in SOURCE_NAMES)]
        for p in hits[:80]:
            print(" ", p.relative_to(parent))
        if len(hits) > 80:
            print(f" ... {len(hits) - 80} additional matching files")
    if errors:
        print(f"\nUnreadable candidate CSVs: {len(errors)}")
        for path, reason in errors[:5]:
            print(" ", path, reason)
    print("\nAUDIT STATUS:",
          "FULL_AGGREGATE_MATCH_REQUIRES_PROVENANCE_CHECK" if full else
          "CORE_MATCH_REQUIRES_PROVENANCE_CHECK" if core else
          "NO_CORE_MATCH_REVIEW_REQUIRED")
    print("No file was written and no model was fitted. Confirm candidate source and cohort before inference.")

if __name__ == "__main__":
    main()
