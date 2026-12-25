#!/usr/bin/env python3
"""Paired locked-holdout comparison of informative-missingness sensitivities."""
import argparse
import importlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

audit=importlib.import_module("05_reduced_feature_paired_audit")
driver=importlib.import_module("09_missingness_sensitivity")
MODES=driver.MODES
MODELS=audit.MODELS

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-run",required=True,type=Path)
    parser.add_argument("--sensitivity-dir",required=True,type=Path)
    parser.add_argument("--n-bootstrap",type=int,default=5000)
    parser.add_argument("--seed",type=int,default=20261225)
    args=parser.parse_args()
    if args.n_bootstrap<100: parser.error("At least 100 bootstrap replicates required.")
    refdir=args.reference_run.resolve()
    root=args.sensitivity_dir.resolve()
    outputs=[root/"aggregate_metrics.csv",root/"paired_missingness_comparisons.csv"]
    if any(p.exists() for p in outputs): parser.error("Aggregate files already exist; refusing overwrite.")
    ref=audit.load_predictions(refdir/"test_predictions_all_models.csv")
    y=ref.y_true.to_numpy()
    if len(y)!=19967 or y.sum()!=47 or not np.isin(y,[0,1]).all():
        raise ValueError("Expected locked holdout of 19967 encounters and 47 events")
    split=pd.read_csv(refdir/"outer_split_rows.csv",usecols=["source_row_position","split","outcome"])
    test=split.loc[split.split.eq("test")].set_index("source_row_position")
    if not test.index.is_unique or set(test.index)!=set(ref.index) or not np.array_equal(test.reindex(ref.index).outcome,y):
        raise ValueError("Reference split alignment failed")
    all_pred={"reference_650":ref}
    tables=[]
    ref_metrics=pd.read_csv(refdir/"test_model_metrics.csv")
    ref_metrics=ref_metrics.loc[ref_metrics.model.isin(MODELS)].copy()
    ref_metrics["mode"]="reference_650"
    tables.append(ref_metrics)
    fingerprints=set()
    for mode in MODES:
        run=root/mode
        if not (run/"SUCCESS").is_file(): raise RuntimeError(f"Incomplete run: {run}")
        p=json.loads((run/"provenance.json").read_text())
        if Path(p["reference_run"]).resolve()!=refdir or p["mode"]!=mode:
            raise ValueError(f"Provenance mismatch: {run}")
        fingerprints.add((p["pipeline_sha256"],p["driver_sha256"],p["device"],p["xgboost_version"],p["torch_version"]))
        folds=pd.read_csv(run/"fold_audit.csv")
        if set(folds.fold)!=set(range(1,6)) or len(folds)!=5 or not folds.training_events.isin([150,151]).all():
            raise ValueError(f"Fold audit mismatch: {run}")
        if mode=="full_replay" and not folds.selected_features.eq(folds.reference_selected_features).all():
            raise ValueError("Full replay selected feature counts differ")
        if mode=="drop_explicit_missingness" and not folds.selected_explicit_missingness.eq(0).all():
            raise ValueError("Missingness indicator survived")
        if mode=="drop_all_preop_spo2" and not p["removed_raw_features"]:
            raise ValueError("No SpO2 raw features removed")
        for fold in range(1,6):
            names=pd.read_csv(run/f"fold_{fold}"/"selected_features.csv").feature.astype(str)
            if mode=="drop_explicit_missingness" and names.map(driver.is_explicit_missing).any():
                raise ValueError("Explicit missingness survived final selection")
            if mode=="drop_spo2_variability" and names.str.lower().str.contains("preop_std_spo2",regex=False).any():
                raise ValueError("SpO2 variability survived selection")
            if mode=="drop_all_preop_spo2" and (names.str.lower().str.contains("preop_",regex=False)&names.str.lower().str.contains("spo2",regex=False)).any():
                raise ValueError("Preop SpO2 survived selection")
            if mode=="full_replay":
                orig=np.load(refdir/"fold_artifacts"/f"fold_{fold}"/"selected_feature_names.npy",allow_pickle=True).astype(str)
                if not np.array_equal(names.to_numpy(),orig):
                    raise ValueError("Full replay feature identity/order mismatch")
        frame=audit.load_predictions(run/"test_predictions.csv",ref)
        all_pred[mode]=frame
        reported=pd.read_csv(run/"test_metrics.csv")
        if set(reported.model)!=set(MODELS) or len(reported)!=len(MODELS): raise ValueError("Invalid model table")
        tables.append(reported)
        print(f"{mode}: selected features {folds.selected_features.min()}–{folds.selected_features.max()}, removed raw={p['removed_raw_features']}",flush=True)
    if len(fingerprints)!=1: raise ValueError("Run code/dependency/device fingerprints differ")
    metrics=pd.concat(tables,ignore_index=True,sort=False)
    if len(metrics)!=len(all_pred)*len(MODELS): raise ValueError("Invalid aggregate metric coverage")
    for _,r in metrics.iterrows():
        p=all_pred[r["mode"]][MODELS[r.model]+"_calibrated_probability"].to_numpy()
        obs=np.array([roc_auc_score(y,p),average_precision_score(y,p),brier_score_loss(y,p)])
        if not np.allclose(obs,r[["AUROC","AUPRC","Brier"]].to_numpy(dtype=float),atol=1e-10,rtol=1e-8):
            raise ValueError(f"Saved metrics mismatch: {r['mode']}/{r.model}")
        pred=p>=float(r.Threshold)
        counts=np.array([(pred&(y==1)).sum(),(pred&(y==0)).sum(),(~pred&(y==1)).sum(),(~pred&(y==0)).sum()])
        if not np.array_equal(counts,r[["TP","FP","FN","TN"]].to_numpy(dtype=int)):
            raise ValueError(f"Threshold/confusion mismatch: {r['mode']}/{r.model}")
    metrics["Alert_rate"]=(metrics.TP+metrics.FP)/len(y)
    columns=["mode","model","AUROC","AUPRC","Brier","Threshold","Recall","Specificity","Precision","Alert_rate","TP","FP","FN","TN"]
    summary=metrics[columns]
    print("PASS: all four experiments, reference cohort, feature exclusions, predictions and reported metrics verified.",flush=True)
    print(summary.to_string(index=False,float_format=lambda v:f"{v:.8g}"),flush=True)
    arrays=[]; idx={}
    for mode,frame in all_pred.items():
        for model,slug in MODELS.items():
            idx[(mode,model)]=len(arrays)
            arrays.append(frame[slug+"_calibrated_probability"].to_numpy())
    pairs=[]
    for mode in MODES[1:]:
        for model in MODELS:
            pairs.append(("ablation_minus_reference",mode,model,idx[(mode,model)],idx[("reference_650",model)]))
            pairs.append(("ablation_minus_replay",mode,model,idx[(mode,model)],idx[("full_replay",model)]))
    for model in MODELS:
        pairs.append(("replay_minus_reference","full_replay",model,idx[("full_replay",model)],idx[("reference_650",model)]))
    result=audit.compare(y,np.asarray(arrays),pairs,args.n_bootstrap,args.seed).rename(columns={"budget":"mode"})
    print("Delta = ablated model minus comparator. Negative Brier favors ablated model.")
    print("Paired DeLong AUROC; paired outcome-stratified bootstrap AUPRC/Brier. Holm within each contrast family and metric.")
    print(result.to_string(index=False,float_format=lambda v:f"{v:.9g}"))
    for path,df in zip(outputs,[summary,result]):
        with path.open("x") as f: df.to_csv(f,index=False)
    print("No holdout tuning. 47 events; exploratory comparisons, not equivalence or fairness tests.")
    print("Aggregate outputs:",*[str(p) for p in outputs],sep="\n")

if __name__=="__main__":
    main()
