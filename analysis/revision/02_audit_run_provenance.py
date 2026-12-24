#!/usr/bin/env python3
"""Read-only, aggregate-only provenance audit for two existing INSPIRE runs."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

FLAG = re.compile(r"post.?op|post.?surg|discharge|death|mortality|ward|icu.?in|icu.?out|length.?of.?stay|(^|_)los(_|$)", re.I)
KEY = re.compile(r"data_path|target|test_size|random_state|n_folds|variance|^cap_|darn_|platt|hybrid_|threshold|strict|temporal|split|early_stopping", re.I)

def read_json(path):
    return json.loads(path.read_text()) if path.is_file() else {}

def read_csv(path):
    return pd.read_csv(path, low_memory=False) if path.is_file() else None

def names(items):
    return ", ".join(map(str, items)) or "(none)"

def audit(root, trust_local_npy=False):
    print("\n" + "=" * 85 + "\nRUN: " + str(root))
    cfg = read_json(root / "config.json")
    print("CONFIGURATION:")
    for k, v in sorted(cfg.items()):
        if KEY.search(k):
            print(f"  {k}: {v}")
    print("HYBRID METADATA:")
    print(json.dumps(read_json(root / "hybrid_metadata.json"), indent=2))
    split = read_csv(root / "outer_split_rows.csv")
    tables = {}
    for role, filename in [("development", "development_oof_predictions.csv"),
                           ("test", "test_predictions_all_models.csv")]:
        df = read_csv(root / filename)
        if df is None:
            print(f"{filename}: missing")
            continue
        tables[role] = df
        print(f"{role} predictions: N={len(df)}, columns={names(df.columns)}")
        if "y_true" not in df:
            continue
        y = df.y_true
        if not y.isin([0, 1]).all() or y.nunique() != 2:
            print("  INVALID OR SINGLE-CLASS OUTCOME; metrics skipped")
            continue
        print(f"  Events={int(y.sum())}")
        for col in df.columns:
            if col.endswith("_calibrated_probability"):
                p = pd.to_numeric(df[col], errors="coerce")
                if not np.isfinite(p).all() or not p.between(0, 1).all():
                    print(f"  {col}: INVALID PROBABILITIES")
                    continue
                print(f"  {col}: AUROC={roc_auc_score(y,p):.9f} AP={average_precision_score(y,p):.9f} Brier={brier_score_loss(y,p):.9f}")
        if split is not None and {"split","outcome","source_row_position"}.issubset(split) and "source_row_position" in df:
            s = split.loc[split.split.eq(role), ["source_row_position","outcome"]]
            a = df[["source_row_position","y_true"]]
            if s.source_row_position.is_unique and a.source_row_position.is_unique:
                joined = s.merge(a, on="source_row_position", how="outer", indicator=True)
                print(f"  Split alignment: unmatched={int(joined._merge.ne('both').sum())}; outcome disagreements={int((joined._merge.eq('both') & joined.outcome.ne(joined.y_true)).sum())}")
            else:
                print("  Split alignment: nonunique row positions")
    test = tables.get("test")
    metrics = read_csv(root / "test_model_metrics.csv")
    if metrics is not None:
        print("SAVED TEST METRICS (aggregate):")
        print(metrics.to_string(index=False))
        if test is not None and "y_true" in test and "hybrid_darn_xgb_blend_calibrated_probability" in test:
            colmap = {str(c).lower():c for c in metrics}
            if "model" in colmap and "threshold" in colmap:
                m = metrics.loc[metrics[colmap["model"]].astype(str).str.contains("Hybrid DARN-XGB Blend", case=False, regex=False)]
                if len(m) == 1:
                    t = float(m.iloc[0][colmap["threshold"]])
                    pred = test.hybrid_darn_xgb_blend_calibrated_probability.ge(t)
                    y = test.y_true
                    print(f"  Recomputed blend at saved threshold={t:.12g}: TP={int((pred & y.eq(1)).sum())} FP={int((pred & y.eq(0)).sum())} FN={int((~pred & y.eq(1)).sum())} TN={int((~pred & y.eq(0)).sum())}")
    print("FEATURE AND CALIBRATION RECORDS:")
    var = read_csv(root / "variance_filter_all_folds.csv")
    if var is not None and {"fold","feature","retained"}.issubset(var):
        for fold, group in var.groupby("fold"):
            retained = group.loc[group.retained.astype(str).str.lower().isin(["true","1","1.0"]), "feature"].astype(str)
            flags = sorted(set(x for x in retained if FLAG.search(x)))
            print(f"  Fold {fold}: variance input={len(group)}, retained={len(retained)}, name flags among retained={len(flags)}; examples={names(flags[:25])}")
    for fd in sorted((root / "fold_artifacts").glob("fold_*")):
        selected = fd / "selected_feature_names.npy"
        if selected.is_file():
            try:
                arr = np.load(selected, allow_pickle=trust_local_npy)
                features = [str(x) for x in arr.ravel()]
                flags = sorted(set(x for x in features if FLAG.search(x)))
                print(f"  {fd.name}: selected={len(features)}, name flags={len(flags)}; examples={names(flags[:25])}")
            except ValueError:
                print(f"  {fd.name}: selected feature array unreadable without explicit trusted-local pickle permission")
        for fn in ["domain_selection_summary.csv", "selected_domain_metadata.json"]:
            f = fd / fn
            if f.is_file():
                print(f"  {fd.name}/{fn}:")
                if f.suffix == ".csv":
                    print(pd.read_csv(f).to_string(index=False))
                else:
                    # Only show metadata keys, not arbitrary nested content.
                    print("    keys:", names(read_json(f).keys()))
        print(f"  {fd.name} calibration files: {names(sorted(p.name for p in fd.iterdir() if 'calibrat' in p.name.lower() or 'platt' in p.name.lower()))}")
    print("Root calibration files:", names(sorted(p.name for p in root.iterdir() if 'calibrat' in p.name.lower() or 'platt' in p.name.lower())))
    data = Path(str(cfg.get("data_path", "")))
    if not data.is_file():
        print("Configured input data path unavailable")
        return cfg, None, None
    header = pd.read_csv(data, nrows=0).columns
    flags = [c for c in header if FLAG.search(c)]
    print(f"INPUT HEADER: columns={len(header)}, name flags={len(flags)}; examples={names(flags[:40])}")
    keys = [k for k in ["op_id","operation_id","subject_id","patient_id"] if k in header]
    target = cfg.get("target_column", "mortality_30d")
    cols = keys + ([target] if target in header else [])
    if split is None or not {"split","outcome","source_row_position"}.issubset(split) or not cols:
        print("Cannot verify source-row alignment or stable identifiers")
        return cfg, None, None
    pos = pd.to_numeric(split.source_row_position, errors="coerce")
    ids = pd.read_csv(data, usecols=cols, dtype=str, low_memory=False)
    if pos.isna().any() or (pos % 1 != 0).any() or not pos.between(0, len(ids)-1).all() or not pos.is_unique:
        print("INVALID SOURCE ROW POSITIONS")
        return cfg, None, None
    mapped = ids.iloc[pos.astype(int).to_numpy()].reset_index(drop=True)
    mapped["split"] = split.split.to_numpy()
    mapped["outcome"] = split.outcome.to_numpy()
    if target in mapped:
        src = pd.to_numeric(mapped[target], errors="coerce")
        print(f"Source outcome alignment: missing/non-numeric={int(src.isna().sum())}; disagreements={int((src.notna() & src.ne(mapped.outcome)).sum())}")
    for k in keys:
        dev = mapped.loc[mapped.split.eq("development"), k]
        tst = mapped.loc[mapped.split.eq("test"), k]
        print(f"  {k}: development unique={dev.nunique()}, test unique={tst.nunique()}, overlap={len(set(dev.dropna()) & set(tst.dropna()))}, missing={int(mapped[k].isna().sum())}")
    print("Source identifier audit prints counts only; no row-level identifiers or predictions exported.")
    return cfg, mapped, keys

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manuscript-run", required=True, type=Path)
    parser.add_argument("--strict-run", required=True, type=Path)
    parser.add_argument("--trust-local-npy", action="store_true", help="Allow pickle only for trusted locally generated selected_feature_names.npy artifacts.")
    args = parser.parse_args()
    a, ma, ka = audit(args.manuscript_run, args.trust_local_npy)
    b, mb, kb = audit(args.strict_run, args.trust_local_npy)
    print("\nCONFIGURATION DIFFERENCES (manuscript vs strict):")
    for k in sorted(set(a) | set(b)):
        if a.get(k) != b.get(k):
            print(f"  {k}: {a.get(k, '<missing>')} -> {b.get(k, '<missing>')}")
    print("\nCROSS-RUN COHORT CHECK:")
    if ma is not None and mb is not None:
        for k in ["op_id", "operation_id"]:
            if k in ka and k in kb and ma[k].notna().all() and mb[k].notna().all() and ma[k].is_unique and mb[k].is_unique:
                j = ma[[k,"split","outcome"]].merge(mb[[k,"split","outcome"]], on=k, how="outer", suffixes=("_a","_b"), indicator=True)
                both = j._merge.eq("both")
                print(f"  Stable operation key={k}; shared={int(both.sum())}; manuscript-only={int(j._merge.eq('left_only').sum())}; strict-only={int(j._merge.eq('right_only').sum())}; split changes={int((both & j.split_a.ne(j.split_b)).sum())}; outcome changes={int((both & j.outcome_a.ne(j.outcome_b)).sum())}")
                break
        else:
            print("  No shared unique complete operation key; identical cohort cannot be established.")
    else:
        print("  Source mapping unavailable for at least one run.")
    print("\nAUDIT STATUS: REVIEW_REQUIRED. Names, configuration and file presence do not establish temporal safety or calibration lineage. No model fitted; no files written.")

if __name__ == "__main__":
    main()
