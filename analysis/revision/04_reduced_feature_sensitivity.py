#!/usr/bin/env python3
"""Frozen-split L1-ranked feature budget sensitivity: DARN, XGB, blend."""
import argparse
import hashlib
import json
import sys
import warnings
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

C_GRID = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1., 3., 10.)
MODEL_NAMES = ("Uniform DARN", "XGBoost", "Hybrid DARN-XGB Blend")
SLUGS = ("uniform_darn", "xgboost", "hybrid_darn_xgb_blend")

def l1_rank(X, y, seed, needed=60):
    """Select the first converged L1 fit with >= needed nonzero coefficients.

    Scaling is ranking-only and fitted on outer-training rows. The downstream
    model uses the original fold-preprocessed input representation.
    """
    scaler = StandardScaler()
    Z = scaler.fit_transform(X).astype(np.float64, copy=False)
    for c in C_GRID:
        model = LogisticRegression(penalty="l1", solver="liblinear",
                                   class_weight="balanced", C=c,
                                   max_iter=2000, tol=1e-4, random_state=seed)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(Z, y)
        converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        coef = model.coef_[0]
        nonzero = np.flatnonzero(np.abs(coef)>1e-10)
        print(f"L1 C={c}: nonzero={len(nonzero)}, converged={converged}", flush=True)
        if converged and len(nonzero)>=needed:
            ranked = nonzero[np.argsort(-np.abs(coef[nonzero]), kind="stable")]
            return ranked, coef, c
    raise RuntimeError(f"No converged prespecified L1 fit has {needed} nonzero coefficients; no zero-coefficient padding permitted.")

def domain_subset(ranked, k, domain_names, domain_indices, feature_names):
    """Global absolute L1 coefficient rank, then group by original domain."""
    keep = set(ranked[:k].tolist())
    indices, slices, labels = [], [], []
    rows = []
    for domain in domain_names:
        subset = [int(i) for i in domain_indices[domain] if int(i) in keep]
        rows.append({"domain":domain,"selected_features":len(subset)})
        if subset:
            slices.append(np.arange(len(indices),len(indices)+len(subset),dtype=np.int64))
            indices.extend(subset)
            labels.append(domain)
    if len(indices)!=k or len(set(indices))!=k or len(labels)<2:
        raise RuntimeError("Selected feature count/domain mapping invalid (at least two represented domains required).")
    return np.asarray(indices,dtype=np.int64), slices, labels, rows

def check_order(ref, source, y, positions, filename):
    table = pd.read_csv(ref/filename, usecols=["source_row_position","y_true"])
    if not np.array_equal(table.source_row_position.to_numpy(),source[positions]) or not np.array_equal(table.y_true.to_numpy(),y[positions]):
        raise ValueError(f"Frozen prediction row order/outcome mismatch: {filename}")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-run",required=True,type=Path)
    parser.add_argument("--output-dir",required=True,type=Path)
    parser.add_argument("--features",required=True,type=int,choices=[30,40,50,60])
    parser.add_argument("--drop-intraop",action="store_true")
    parser.add_argument("--cpu-threads",type=int,default=8)
    args=parser.parse_args()
    if args.cpu_threads<1:
        parser.error("cpu threads must be positive")
    ref=args.reference_run.resolve()
    out=args.output_dir.resolve()
    repo=Path(__file__).resolve().parents[2]
    if out.is_relative_to(repo) or out.is_relative_to(ref) or ref.is_relative_to(out):
        parser.error("Output must be a new private directory outside Git and the reference run.")
    if out.exists():
        parser.error("Output directory already exists; never overwrite a previous experiment.")
    sys.path.insert(0,str(repo/"src"))
    import Mortality_DARN_full_pipe_v6_temporal_safe_strict_oof as m
    import torch
    import joblib
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(args.cpu_threads)
    saved=json.loads((ref/"config.json").read_text())
    cfg=m.PipelineConfig(**{f.name:saved[f.name] for f in fields(m.PipelineConfig) if f.name in saved})
    if not Path(cfg.data_path).name.endswith("_temporal_safe.csv") or cfg.n_folds!=5 or cfg.threshold_transport_mode!="absolute":
        raise ValueError("Expected five-fold temporal-safe reference with absolute threshold transport")
    if not m.XGBOOST_AVAILABLE or not cfg.run_xgboost:
        raise RuntimeError("XGBoost is required")
    cfg.xgb_n_jobs=args.cpu_threads
    m.set_seed(cfg.random_state)
    df_input=pd.read_csv(cfg.data_path,low_memory=False)
    df,_=m.apply_reviewer_cohort_exclusions(df_input,target_column=cfg.target_column,exclude_asa6=cfg.exclude_asa6)
    del df_input
    if cfg.add_interactions:
        df=m.add_mortality_interactions(df)
    X=m.extract_model_features_classification(df)
    y=df.loc[X.index,cfg.target_column].astype(int).to_numpy()
    source=df.loc[X.index,"_source_row_position"].to_numpy(dtype=int)
    del df
    X=m.clean_raw_predictors(X)
    dev,test=train_test_split(np.arange(len(y)),test_size=cfg.test_size,random_state=cfg.random_state,stratify=y)
    if (len(y),int(y.sum()),len(dev),int(y[dev].sum()),len(test),int(y[test].sum()))!=(99834,235,79867,188,19967,47):
        raise ValueError("Frozen cohort counts do not match")
    split=pd.DataFrame({"source_row_position":source,"split":np.where(np.isin(np.arange(len(y)),test),"test","development"),"outcome":y})
    expected=pd.read_csv(ref/"outer_split_rows.csv",usecols=split.columns.tolist())
    if not split.sort_values("source_row_position").reset_index(drop=True).equals(expected[split.columns].sort_values("source_row_position").reset_index(drop=True)):
        raise ValueError("Frozen cohort membership/outcome mismatch")
    check_order(ref,source,y,dev,"development_oof_predictions.csv")
    check_order(ref,source,y,test,"test_predictions_all_models.csv")
    print("PASS: frozen cohort, split, outcomes and prediction row order")
    removed=m.raw_columns_removed_for_domain(X.columns,"Intraop_Vitals") if args.drop_intraop else []
    if args.drop_intraop and not removed:
        raise ValueError("No intraoperative domain columns found")
    if removed:
        X=X.drop(columns=removed)
    Xd=X.iloc[dev].reset_index(drop=True)
    Xt=X.iloc[test].reset_index(drop=True)
    del X
    yd,yt=y[dev],y[test]
    out.mkdir(parents=True,exist_ok=False)
    provenance={"reference_run":str(ref),"features":args.features,"drop_intraop":args.drop_intraop,
                "selector":"balanced L1 logistic, standardized fold training inputs, smallest converged C with >=60 nonzero, top K absolute coefficients",
                "C_grid":C_GRID,"removed_raw_features":removed,"config":asdict(cfg),
                "pipeline_sha256":hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest(),
                "driver_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out/"provenance.json").write_text(json.dumps(provenance,indent=2,default=str))
    fold_splits=list(StratifiedKFold(n_splits=cfg.n_folds,shuffle=True,random_state=cfg.random_state).split(Xd,yd))
    oof={name:np.full(len(yd),np.nan) for name in MODEL_NAMES[:2]}
    test_folds={name:[] for name in MODEL_NAMES[:2]}
    selections=[]
    fold_audit=[]
    with threadpool_limits(limits=args.cpu_threads):
        for fold,(tr,va) in enumerate(fold_splits,1):
            foldseed=cfg.random_state+fold*100
            fd=out/f"fold_{fold}"
            fd.mkdir()
            print(f"FOLD {fold}: K={args.features}, training events={yd[tr].sum()}, validation events={yd[va].sum()}",flush=True)
            train=Xd.iloc[tr].copy()
            pre=m.make_preprocessor(train)
            a=pre.fit_transform(train)
            b=pre.transform(Xd.iloc[va])
            c=pre.transform(Xt)
            del train
            a,b,c=[np.nan_to_num(z,nan=0.,posinf=0.,neginf=0.).astype(np.float32) for z in (a,b,c)]
            vt=VarianceThreshold(threshold=cfg.variance_threshold)
            a=vt.fit_transform(a);b=vt.transform(b);c=vt.transform(c)
            domains,di,f_names=m.build_domain_indices(pre,vt,Xd.columns.tolist())
            ranked,coef,l1_c=l1_rank(a,yd[tr],foldseed)
            selected,slices,labels,rows=domain_subset(ranked,args.features,domains,di,f_names)
            if args.drop_intraop and "Intraop_Vitals" in labels:
                raise RuntimeError("Removed domain still represented")
            a,b,c=a[:,selected],b[:,selected],c[:,selected]
            rank_lookup={int(idx):rank+1 for rank,idx in enumerate(ranked)}
            feature_domain={int(idx):d for d in domains for idx in di[d]}
            pd.DataFrame({"feature":f_names[selected],"domain":[feature_domain[int(i)] for i in selected],
                          "coefficient":coef[selected],"rank":[rank_lookup[int(i)] for i in selected]}).to_csv(fd/"selected_features.csv",index=False)
            for row in rows:
                selections.append({"fold":fold,"budget":args.features,"L1_C":l1_c,**row})
            fold_audit.append({"fold":fold,"training_events":int(yd[tr].sum()),"validation_events":int(yd[va].sum()),
                               "selected_features":len(selected),"selected_domains":len(labels),"events_per_selected_feature":float(yd[tr].sum()/len(selected)),"L1_C":l1_c})
            joblib.dump(pre,fd/"preprocessor.joblib")
            joblib.dump(vt,fd/"variance_selector.joblib")
            np.save(fd/"selected_indices.npy",selected)
            (fd/"domain_metadata.json").write_text(json.dumps({"domain_names":labels,"domain_slices":[s.tolist() for s in slices]}))
            vp, tp=[],[]
            for offset in range(cfg.darn_seeds_per_fold):
                seed=foldseed+offset
                m.set_seed(seed)
                model=m.UniformDARNClassifier(domain_slices=slices,hidden_dim=cfg.darn_hidden_dim,dropout=cfg.darn_dropout,feature_dropout=cfg.darn_feature_dropout)
                model,hist,best=m.train_torch_binary_model(model,a,yd[tr],b,yd[va],
                     learning_rate=cfg.darn_learning_rate,weight_decay=cfg.darn_weight_decay,batch_size=cfg.darn_batch_size,
                     max_epochs=cfg.darn_max_epochs,patience=cfg.darn_patience,pos_weight=cfg.darn_pos_weight,
                     focal_gamma=cfg.darn_focal_gamma,seed=seed,label=f"L1 K{args.features} F{fold} S{seed}")
                device=next(model.parameters()).device
                vp.append(m.predict_torch_model(model,b,cfg.prediction_batch_size,device))
                tp.append(m.predict_torch_model(model,c,cfg.prediction_batch_size,device))
                hist.to_csv(fd/f"darn_history_{seed}.csv",index=False)
                torch.save(model.state_dict(),fd/f"darn_{seed}.pt")
                del model
                if torch.cuda.is_available():torch.cuda.empty_cache()
            xgb=m.make_xgboost_model(yd[tr],cfg,seed=foldseed)
            xgb=m.fit_xgboost_with_early_stopping(xgb,a,yd[tr],b,yd[va],cfg.xgb_early_stopping_rounds)
            joblib.dump(xgb,fd/"xgboost.joblib")
            for name,v,t,offset in [(MODEL_NAMES[0],np.mean(vp,axis=0),np.mean(tp,axis=0),11),
                                    (MODEL_NAMES[1],xgb.predict_proba(b)[:,1],xgb.predict_proba(c)[:,1],14)]:
                vc,tc,cal=m.cross_fitted_fold_calibration(yd[va],v,t,n_splits=cfg.platt_crossfit_folds,c_value=cfg.platt_c,random_state=foldseed+offset)
                oof[name][va]=vc
                test_folds[name].append(tc)
                joblib.dump(cal,fd/f"calibrator_{SLUGS[MODEL_NAMES.index(name)]}.joblib")
            del a,b,c,pre,vt,xgb
    for name in MODEL_NAMES[:2]:
        if not np.isfinite(oof[name]).all() or not np.isfinite(test_folds[name]).all():
            raise RuntimeError("Incomplete predictions")
    hold={name:np.mean(test_folds[name],axis=0) for name in MODEL_NAMES[:2]}
    w,search=m.optimize_darn_xgb_blend(yd,oof[MODEL_NAMES[0]],oof[MODEL_NAMES[1]],grid_size=cfg.hybrid_blend_grid_size,
                min_darn_weight=cfg.hybrid_min_darn_weight,max_darn_weight=cfg.hybrid_max_darn_weight)
    oof[MODEL_NAMES[2]],hold[MODEL_NAMES[2]],cal=m.cross_fitted_fold_calibration(yd,
            w*oof[MODEL_NAMES[0]]+(1-w)*oof[MODEL_NAMES[1]],w*hold[MODEL_NAMES[0]]+(1-w)*hold[MODEL_NAMES[1]],
            n_splits=cfg.platt_crossfit_folds,c_value=cfg.platt_c,random_state=cfg.random_state+801)
    joblib.dump(cal,out/"calibrator_hybrid.joblib")
    search.to_csv(out/"hybrid_blend_weight_search.csv",index=False)
    (out/"hybrid_metadata.json").write_text(json.dumps({"darn_weight":w,"xgboost_weight":1-w,"selection_source":"development OOF only"},indent=2))
    rows=[]
    for name in MODEL_NAMES:
        t=m.select_operating_threshold(yd,oof[name],strategy=cfg.threshold_strategy,target_sensitivity=cfg.target_sensitivity,target_specificity=cfg.selective_target_specificity)
        metrics=m.calculate_binary_metrics(yt,hold[name],t)
        rows.append({"model":name,"budget":args.features,"drop_intraop":args.drop_intraop,
            "OOF_AUROC":roc_auc_score(yd,oof[name]),"OOF_AUPRC":average_precision_score(yd,oof[name]),
            "OOF_Brier":brier_score_loss(yd,oof[name]),**metrics})
    metrics=pd.DataFrame(rows)
    metrics.to_csv(out/"test_metrics.csv",index=False)
    pd.DataFrame(selections).to_csv(out/"domain_selection.csv",index=False)
    pd.DataFrame(fold_audit).to_csv(out/"fold_audit.csv",index=False)
    for positions,labels,probs,fn in [(dev,yd,oof,"development_oof_predictions.csv"),(test,yt,hold,"test_predictions.csv")]:
        pred=pd.DataFrame({"source_row_position":source[positions],"y_true":labels})
        for name,slug in zip(MODEL_NAMES,SLUGS):
            pred[slug+"_calibrated_probability"]=probs[name]
        pred.to_csv(out/fn,index=False)
    print(pd.DataFrame(fold_audit).to_string(index=False))
    print(pd.DataFrame(selections).pivot(index="domain",columns="fold",values="selected_features").to_string())
    print(metrics[["model","budget","drop_intraop","OOF_AUROC","OOF_AUPRC","OOF_Brier","AUROC","AUPRC","Brier","Recall","Specificity","Precision","TP","FP","FN","TN"]].to_string(index=False))
    print(f"DARN blend weight={w:.6f}; output={out}")
    (out/"SUCCESS").write_text("Completed frozen-split experiment.\n")

if __name__=="__main__":
    main()
