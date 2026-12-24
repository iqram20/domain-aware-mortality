#!/usr/bin/env python3
"""Paired holdout comparisons of the prespecified hybrid blend vs all baselines.

Read-only by default. Bootstrap is stratified by outcome and paired across
models. AP is non-interpolated average precision (the pipeline's AUPRC).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

MODELS = {
    "Hybrid DARN-XGB Blend": "hybrid_darn_xgb_blend",
    "XGBoost": "xgboost",
    "Uniform DARN": "uniform_darn",
    "Hybrid DARN-XGB Stack": "hybrid_darn_xgb_stack",
    "MLP": "mlp",
    "Logistic Regression": "logistic_regression",
    "ASA-only Logistic": "asa_only_logistic",
}

def placements(y, p):
    """DeLong positive/negative placement vectors with half credit for ties."""
    pos, neg = p[y == 1], p[y == 0]
    sn, sp = np.sort(neg), np.sort(pos)
    lo, hi = np.searchsorted(sn, pos, "left"), np.searchsorted(sn, pos, "right")
    vp = (lo + hi) / (2.0 * len(neg))
    lo, hi = np.searchsorted(sp, neg, "left"), np.searchsorted(sp, neg, "right")
    vn = 1.0 - (lo + hi) / (2.0 * len(pos))
    return vp, vn

def delong_difference(y, a, b):
    ap, an = placements(y, a)
    bp, bn = placements(y, b)
    d = float(np.mean(ap - bp))
    v = np.var(ap - bp, ddof=1) / len(ap) + np.var(an - bn, ddof=1) / len(an)
    se = np.sqrt(max(0.0, v))
    if se == 0:
        return d, d, d, 1.0 if d == 0 else np.nan
    z = norm.ppf(.975)
    return d, d-z*se, d+z*se, float(2*norm.sf(abs(d/se)))

def ap_plan(y, p):
    order = np.argsort(-p, kind="stable")
    s = p[order]
    ends = np.r_[np.flatnonzero(s[:-1] != s[1:]), len(s)-1]
    return order, ends, y[order]

def weighted_ap(plan, w):
    order, ends, ys = plan
    ws = w[order]
    tp = np.cumsum(ws*ys)[ends]
    total = np.cumsum(ws)[ends]
    increments = np.diff(np.r_[0, tp])
    precision = np.divide(tp, total, out=np.zeros(len(tp)), where=total>0)
    return float(np.sum(increments * precision) / tp[-1])

def holm(p):
    p = np.asarray(p, dtype=float)
    result = np.full_like(p, np.nan)
    good = np.flatnonzero(np.isfinite(p))
    order = good[np.argsort(p[good])]
    result[order] = np.minimum(1., np.maximum.accumulate(p[order] * np.arange(len(order),0,-1)))
    return result

def bootstrap_summary(samples, observed):
    lo, hi = np.quantile(samples, [.025, .975])
    # Null-centered, two-sided bootstrap test; a finite-resample correction
    # avoids reporting zero. Percentile intervals are reported separately.
    p = (1 + np.count_nonzero(np.abs(samples-observed) >= abs(observed))) / (len(samples)+1)
    return float(lo), float(hi), float(p)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--n-bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261223)
    parser.add_argument("--output", type=Path, help="Optional new aggregate CSV; never overwrites.")
    args = parser.parse_args()
    if args.n_bootstrap < 100:
        parser.error("Use at least 100 bootstrap replicates (5000 recommended).")
    if args.output is not None and args.output.exists():
        parser.error("Output already exists; choose a new file.")
    path = args.run_dir / "test_predictions_all_models.csv"
    cols = ["source_row_position", "y_true"] + [v+"_calibrated_probability" for v in MODELS.values()]
    df = pd.read_csv(path, usecols=cols)
    split = pd.read_csv(args.run_dir / "outer_split_rows.csv", usecols=["source_row_position","split","outcome"])
    expected = split.loc[split.split.eq("test"), ["source_row_position","outcome"]]
    if df.source_row_position.isna().any() or expected.source_row_position.isna().any():
        raise ValueError("Missing source row positions")
    check = df[["source_row_position","y_true"]].merge(expected, on="source_row_position", how="outer", validate="one_to_one", indicator=True)
    if not check._merge.eq("both").all() or not check.y_true.eq(check.outcome).all():
        raise ValueError("Holdout prediction/split mismatch")
    y = df.y_true.to_numpy()
    if not np.isin(y,[0,1]).all() or len(y)!=19967 or y.sum()!=47:
        raise ValueError("Expected the frozen 19,967-encounter/47-event holdout")
    y = y.astype(int)
    names = list(MODELS)
    P = df[[v+"_calibrated_probability" for v in MODELS.values()]].to_numpy(dtype=float).T
    if not np.isfinite(P).all() or not ((P>=0)&(P<=1)).all():
        raise ValueError("Invalid probabilities")
    auc = np.array([roc_auc_score(y,p) for p in P])
    ap = np.array([average_precision_score(y,p) for p in P])
    brier = np.array([brier_score_loss(y,p) for p in P])
    print("PAIRED LOCKED-HOLDOUT INFERENCE")
    print("Run:", args.run_dir)
    print(f"N={len(y)}, events={y.sum()}, bootstrap={args.n_bootstrap}, seed={args.seed}")
    print(pd.DataFrame({"Model":names,"AUROC":auc,"AUPRC_AP":ap,"Brier":brier}).to_string(index=False,float_format=lambda v:f"{v:.9f}"))
    plans = [ap_plan(y,p) for p in P]
    for j, plan in enumerate(plans):
        if not np.isclose(weighted_ap(plan,np.ones(len(y),dtype=int)), ap[j], atol=1e-12):
            raise RuntimeError("Internal AP verification failed")
    losses = (P-y)**2
    dloss = losses[0]-losses[1:]
    pos, neg = np.flatnonzero(y==1), np.flatnonzero(y==0)
    rng = np.random.default_rng(args.seed)
    boot_ap = np.empty((args.n_bootstrap,len(names)-1))
    boot_brier = np.empty_like(boot_ap)
    for i in range(args.n_bootstrap):
        sample = np.r_[pos[rng.integers(len(pos),size=len(pos))],neg[rng.integers(len(neg),size=len(neg))]]
        w = np.bincount(sample,minlength=len(y))
        v = np.array([weighted_ap(plan,w) for plan in plans])
        boot_ap[i] = v[0]-v[1:]
        boot_brier[i] = np.sum(dloss*w,axis=1)/len(y)
        if (i+1)%1000 == 0:
            print(f"  Completed {i+1}/{args.n_bootstrap} paired bootstrap replicates",flush=True)
    rows = []
    for j in range(1,len(names)):
        d,lo,hi,p = delong_difference(y,P[0],P[j])
        if not np.isclose(d,auc[0]-auc[j],atol=1e-12):
            raise RuntimeError("Internal DeLong AUROC verification failed")
        rows.append(dict(comparator=names[j],metric="AUROC",delta=d,ci_low=lo,ci_high=hi,p_value=p,method="paired DeLong"))
        for metric,values,dist in [("AUPRC_AP",ap,boot_ap),("Brier",brier,boot_brier)]:
            d = float(values[0]-values[j])
            lo,hi,p = bootstrap_summary(dist[:,j-1],d)
            rows.append(dict(comparator=names[j],metric=metric,delta=d,ci_low=lo,ci_high=hi,p_value=p,method="paired stratified bootstrap"))
    result = pd.DataFrame(rows)
    result["p_holm_within_metric"] = result.groupby("metric")["p_value"].transform(holm)
    print("\nDelta = primary hybrid blend minus comparator; negative Brier delta favors blend.")
    print("DeLong normal-theory 95% CI; bootstrap percentile 95% CI and null-centered two-sided p-value.")
    print("Holm adjustment across six comparisons separately within each metric.")
    print(result.to_string(index=False,float_format=lambda v:f"{v:.9g}"))
    if args.output is not None:
        with args.output.open("x") as f:
            result.to_csv(f,index=False)
        print("Aggregate results written to",args.output)
    print("No model fitting, threshold tuning, or patient-level export. With 47 events, inference is exploratory.")

if __name__ == "__main__":
    main()
