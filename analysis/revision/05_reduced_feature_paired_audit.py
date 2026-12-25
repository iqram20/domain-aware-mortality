#!/usr/bin/env python3
"""Aggregate paired comparisons of completed L1 sensitivity experiments."""
import argparse
import importlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

stats = importlib.import_module("03_paired_model_comparisons")
MODELS = {"Uniform DARN":"uniform_darn", "XGBoost":"xgboost",
          "Hybrid DARN-XGB Blend":"hybrid_darn_xgb_blend"}
BUDGETS = (30,40,50,60)
KEYS = ["source_row_position","y_true"]

def load_predictions(path, reference=None):
    df = pd.read_csv(path, usecols=KEYS+[s+"_calibrated_probability" for s in MODELS.values()])
    if df.source_row_position.isna().any() or not df.source_row_position.is_unique:
        raise ValueError(f"Invalid row identifiers: {path}")
    df = df.set_index("source_row_position")
    if reference is not None:
        if len(df)!=len(reference) or set(df.index)!=set(reference.index):
            raise ValueError(f"Different holdout membership: {path}")
        df = df.reindex(reference.index)
        if not np.array_equal(df.y_true,reference.y_true):
            raise ValueError(f"Outcome alignment failure: {path}")
    p = df[[s+"_calibrated_probability" for s in MODELS.values()]].to_numpy()
    if not np.isfinite(p).all() or not ((p>=0)&(p<=1)).all():
        raise ValueError(f"Invalid probabilities: {path}")
    return df

def compare(y, P, pairs, n_boot, seed):
    auc=np.array([roc_auc_score(y,p) for p in P])
    ap=np.array([average_precision_score(y,p) for p in P])
    brier=np.array([brier_score_loss(y,p) for p in P])
    plans=[stats.ap_plan(y,p) for p in P]
    for plan, target in zip(plans,ap):
        if not np.isclose(stats.weighted_ap(plan,np.ones(len(y),dtype=int)),target,atol=1e-12):
            raise RuntimeError("AP verification failed")
    a=np.array([p[3] for p in pairs]); b=np.array([p[4] for p in pairs])
    loss=(P-y)**2
    dl=loss[a]-loss[b]
    boot_ap=np.empty((n_boot,len(pairs)))
    boot_brier=np.empty_like(boot_ap)
    rng=np.random.default_rng(seed)
    pos=np.flatnonzero(y==1); neg=np.flatnonzero(y==0)
    for i in range(n_boot):
        w=np.bincount(np.r_[rng.choice(pos,size=len(pos),replace=True),
                            rng.choice(neg,size=len(neg),replace=True)],minlength=len(y))
        ap_i=np.array([stats.weighted_ap(plan,w) for plan in plans])
        boot_ap[i]=ap_i[a]-ap_i[b]
        boot_brier[i]=np.sum(dl*w,axis=1)/len(y)
        if (i+1)%1000==0:
            print(f"Completed {i+1}/{n_boot} paired bootstrap replicates",flush=True)
    rows=[]
    for j,(family,k,model,ai,bi) in enumerate(pairs):
        d,lo,hi,p=stats.delong_difference(y,P[ai],P[bi])
        if not np.isclose(d,auc[ai]-auc[bi],atol=1e-12):
            raise RuntimeError("DeLong verification failed")
        rows.append(dict(contrast=family,budget=k,model=model,metric="AUROC",delta=d,ci_low=lo,ci_high=hi,p_value=p))
        for metric,values,dist in [("AUPRC",ap,boot_ap),("Brier",brier,boot_brier)]:
            d=float(values[ai]-values[bi])
            lo,hi,p=stats.bootstrap_summary(dist[:,j],d)
            rows.append(dict(contrast=family,budget=k,model=model,metric=metric,delta=d,ci_low=lo,ci_high=hi,p_value=p))
    result=pd.DataFrame(rows)
    result["p_holm"]=result.groupby(["contrast","metric"])["p_value"].transform(stats.holm)
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-run",required=True,type=Path)
    parser.add_argument("--sensitivity-dir",required=True,type=Path)
    parser.add_argument("--n-bootstrap",type=int,default=5000)
    parser.add_argument("--seed",type=int,default=20261225)
    parser.add_argument("--output",type=Path,help="Optional new aggregate CSV; never overwrites")
    args=parser.parse_args()
    if args.n_bootstrap<100:
        parser.error("At least 100 bootstrap replicates required")
    if args.output is not None and args.output.exists():
        parser.error("Output already exists")
    ref=load_predictions(args.reference_run/"test_predictions_all_models.csv")
    y=ref.y_true.to_numpy()
    if len(y)!=19967 or y.sum()!=47 or not np.isin(y,[0,1]).all():
        raise ValueError("Expected locked holdout of 19967 encounters and 47 events")
    split=pd.read_csv(args.reference_run/"outer_split_rows.csv",usecols=["source_row_position","split","outcome"])
    test=split.loc[split.split.eq("test")].set_index("source_row_position")
    if not test.index.is_unique or set(test.index)!=set(ref.index) or not np.array_equal(test.reindex(ref.index).outcome,y):
        raise ValueError("Reference split alignment failed")
    import json
    all_pred={"reference_650":ref}
    audit=[]
    fingerprints=set()
    for mode in ("full","no_intraop"):
        for k in BUDGETS:
            run=args.sensitivity_dir/f"{mode}_K{k}"
            if not (run/"SUCCESS").is_file():
                raise ValueError(f"Incomplete run: {run}")
            provenance=json.loads((run/"provenance.json").read_text())
            if Path(provenance["reference_run"]).resolve()!=args.reference_run.resolve() or provenance["features"]!=k or provenance["drop_intraop"]!=(mode=="no_intraop"):
                raise ValueError(f"Provenance mismatch: {run}")
            fingerprints.add((provenance["pipeline_sha256"],provenance["driver_sha256"]))
            folds=pd.read_csv(run/"fold_audit.csv")
            if set(folds.fold)!=set(range(1,6)) or len(folds)!=5 or not folds.selected_features.eq(k).all() or not folds.training_events.isin([150,151]).all():
                raise ValueError(f"Fold audit mismatch: {run}")
            if mode=="no_intraop":
                domains=pd.read_csv(run/"domain_selection.csv")
                if ((domains.domain=="Intraop_Vitals") & (domains.selected_features>0)).any():
                    raise ValueError(f"Ablated domain still selected: {run}")
            frame=load_predictions(run/"test_predictions.csv",ref)
            reported=pd.read_csv(run/"test_metrics.csv")
            for model,slug in MODELS.items():
                p=frame[slug+"_calibrated_probability"].to_numpy()
                observed=np.array([roc_auc_score(y,p),average_precision_score(y,p),brier_score_loss(y,p)])
                row=reported.loc[reported.model.eq(model)]
                if len(row)!=1 or not np.allclose(observed,row[["AUROC","AUPRC","Brier"]].iloc[0].to_numpy(dtype=float),atol=1e-10,rtol=1e-8):
                    raise ValueError(f"Saved metrics mismatch: {run}/{model}")
            all_pred[f"{mode}_K{k}"]=frame
            audit.append({"mode":mode,"budget":k,"min_selected":folds.selected_features.min(),"max_selected":folds.selected_features.max(),
                          "min_events_per_feature":folds.events_per_selected_feature.min(),"max_events_per_feature":folds.events_per_selected_feature.max()})
    if len(fingerprints)!=1:
        raise ValueError("Sensitivity run code fingerprints differ")
    print("PASS: all eight sensitivity runs, saved metrics, reference cohort, outcome alignment and feature counts verified.")
    print(pd.DataFrame(audit).to_string(index=False))
    arrays=[]; idx={}
    for run,frame in all_pred.items():
        for model,slug in MODELS.items():
            idx[(run,model)]=len(arrays)
            arrays.append(frame[slug+"_calibrated_probability"].to_numpy())
    pairs=[]
    for k in BUDGETS:
        for model in MODELS:
            pairs.append(("full_minus_no_intraop",k,model,idx[(f"full_K{k}",model)],idx[(f"no_intraop_K{k}",model)]))
            pairs.append(("reduced_minus_reference650",k,model,idx[(f"full_K{k}",model)],idx[("reference_650",model)]))
    result=compare(y,np.asarray(arrays),pairs,args.n_bootstrap,args.seed)
    print("\nDelta = first model minus second model. For Brier, negative values favor first model.")
    print("DeLong AUROC; paired outcome-stratified bootstrap percentile CI and null-centered two-sided p-values for AP and Brier.")
    print("Holm adjusted separately within each contrast family and metric across 12 comparisons.")
    print("650-feature comparisons are exploratory: selector and training environment may differ; no equivalence or noninferiority claim.")
    print(result.to_string(index=False,float_format=lambda v:f"{v:.9g}"))
    if args.output is not None:
        with args.output.open("x") as f:
            result.to_csv(f,index=False)
        print("Aggregate CSV:",args.output)
    print("No training, no holdout selection, no patient-level data exported.")

if __name__=="__main__":
    main()
