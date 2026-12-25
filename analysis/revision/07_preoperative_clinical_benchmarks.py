#!/usr/bin/env python3
"""Locally fitted preoperative clinical comparators, not published risk scores."""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, roc_curve, confusion_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

stats=importlib.import_module("03_paired_model_comparisons")
MODELS={"Basic preoperative logistic":["age","asa","emop"],
        "Expanded preoperative logistic":["age","asa","emop","sex","bmi","department","pcs_group"]}
HYBRID="hybrid_darn_xgb_blend_calibrated_probability"

def make_pipeline(cols,c,seed,max_iter):
    cats=[x for x in cols if x!="bmi"]
    transforms=[("categorical",Pipeline([("missing",SimpleImputer(strategy="constant",fill_value="__MISSING__")),
                    ("onehot",OneHotEncoder(handle_unknown="ignore"))]),cats)]
    if "bmi" in cols:
        transforms.append(("bmi",Pipeline([("impute",SimpleImputer(strategy="median",add_indicator=True)),
                            ("scale",RobustScaler())]),["bmi"]))
    return Pipeline([("preprocess",ColumnTransformer(transforms)),
                     ("model",LogisticRegression(C=c,solver="lbfgs",class_weight="balanced",max_iter=max_iter,random_state=seed))])

def logit(p):
    p=np.clip(np.asarray(p,dtype=float),1e-6,1-1e-6)
    return np.log(p/(1-p)).reshape(-1,1)

def calibrate(y,v,t,c,n,seed):
    if np.bincount(y,minlength=2).min()<n:
        raise ValueError("Insufficient calibration events")
    out=np.full(len(y),np.nan)
    cv=StratifiedKFold(n_splits=n,shuffle=True,random_state=seed)
    for tr,va in cv.split(v,y):
        model=LogisticRegression(C=c,solver="lbfgs",max_iter=2000,random_state=seed)
        model.fit(logit(v[tr]),y[tr])
        out[va]=model.predict_proba(logit(v[va]))[:,1]
    model=LogisticRegression(C=c,solver="lbfgs",max_iter=2000,random_state=seed)
    model.fit(logit(v),y)
    return out,model.predict_proba(logit(t))[:,1]

def threshold(y,p,target):
    fpr,tpr,t=roc_curve(y,p)
    idx=np.flatnonzero(np.isfinite(t)&(tpr>=target))
    if len(idx)==0:
        raise ValueError("No eligible threshold")
    best=idx[fpr[idx]==fpr[idx].min()]
    return float(t[best].max())

def metrics(y,p,t):
    tn,fp,fn,tp=confusion_matrix(y,p>=t,labels=[0,1]).ravel()
    return {"AUROC":roc_auc_score(y,p),"AUPRC":average_precision_score(y,p),
            "Brier":brier_score_loss(y,p),"Threshold":t,"TP":tp,"FP":fp,"FN":fn,"TN":tn,
            "Recall":tp/(tp+fn),"Specificity":tn/(tn+fp),"Precision":tp/max(tp+fp,1),
            "Alert_rate":(tp+fp)/len(y),"O_E":y.sum()/p.sum()}

def paired(y,ref,preds,n,seed):
    plans=[stats.ap_plan(y,p) for p in [ref]+preds]
    allp=np.asarray([ref]+preds)
    ap=np.array([average_precision_score(y,p) for p in allp])
    loss=(allp-y)**2
    dl=loss[0]-loss[1:]
    boot_ap=np.empty((n,len(preds))); boot_bs=np.empty_like(boot_ap)
    pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0);rng=np.random.default_rng(seed)
    for i in range(n):
        w=np.bincount(np.r_[rng.choice(pos,len(pos),replace=True),rng.choice(neg,len(neg),replace=True)],minlength=len(y))
        a=np.array([stats.weighted_ap(plan,w) for plan in plans])
        boot_ap[i]=a[0]-a[1:];boot_bs[i]=np.sum(dl*w,axis=1)/len(y)
        if (i+1)%1000==0:print(f"Bootstrap {i+1}/{n}",flush=True)
    rows=[]
    for j,(name,p) in enumerate(zip(MODELS,preds)):
        d,lo,hi,pval=stats.delong_difference(y,ref,p)
        rows.append(dict(comparator=name,metric="AUROC",delta=d,ci_low=lo,ci_high=hi,p_value=pval))
        for metric,d,samples in [("AUPRC",ap[0]-ap[j+1],boot_ap[:,j]),("Brier",dl[j].mean(),boot_bs[:,j])]:
            lo,hi,pval=stats.bootstrap_summary(samples,float(d))
            rows.append(dict(comparator=name,metric=metric,delta=d,ci_low=lo,ci_high=hi,p_value=pval))
    df=pd.DataFrame(rows)
    df["p_holm"]=df.groupby("metric")["p_value"].transform(stats.holm)
    return df

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-run",type=Path,required=True)
    parser.add_argument("--raw-operations",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--n-bootstrap",type=int,default=5000)
    args=parser.parse_args()
    if args.n_bootstrap<100:parser.error("At least 100 bootstrap replicates")
    ref=args.reference_run.resolve();out=args.output_dir.resolve()
    repo=Path(__file__).resolve().parents[2]
    if out.exists() or out.is_relative_to(repo) or out.is_relative_to(ref):
        parser.error("Use a new output directory outside Git and the reference run")
    config=json.loads((ref/"config.json").read_text())
    source=pd.read_csv(config["data_path"],usecols=["op_id","mortality_30d","bmi"],dtype={"op_id":"string"},low_memory=False)
    split=pd.read_csv(ref/"outer_split_rows.csv",usecols=["source_row_position","split","outcome"])
    pos=pd.to_numeric(split.source_row_position,errors="coerce")
    if pos.isna().any() or (pos%1!=0).any() or not pos.is_unique or not pos.between(0,len(source)-1).all():
        raise ValueError("Invalid reference positions")
    source=source.iloc[pos.astype(int).to_numpy()].reset_index(drop=True)
    if source.op_id.isna().any() or not source.op_id.is_unique or not source.mortality_30d.eq(split.outcome.to_numpy()).all():
        raise ValueError("Reference source mismatch")
    y=split.outcome.to_numpy(dtype=int)
    if (len(y),int(y.sum()))!=(99834,235):
        raise ValueError("Unexpected cohort")
    raw_cols=["op_id","age","asa","emop","sex","department","icd10_pcs"]
    raw=pd.read_csv(args.raw_operations,usecols=raw_cols,dtype="string")
    if not raw.op_id.is_unique or not source.op_id.isin(raw.op_id).all():
        raise ValueError("Operations linkage failed")
    X=raw.set_index("op_id").reindex(source.op_id).reset_index(drop=True)
    X["pcs_group"]=X.icd10_pcs.str.strip().str.upper().str[:3]
    # Age is retained as recorded deidentified age category, without reconstructing exact age.
    # Original recorded ASA, urgency and procedural department are used.
    # BMI is the existing perioperative demographic measurement; no outcome-derived variables.
    X["bmi"]=pd.to_numeric(source.bmi,errors="coerce").replace([np.inf,-np.inf],np.nan)
    X=X.drop(columns="icd10_pcs")
    for col in X.columns.difference(["bmi"]):
        X[col]=X[col].astype(object).where(X[col].notna(),np.nan)
    seed=int(config["random_state"])
    dev,test=train_test_split(np.arange(len(y)),test_size=config["test_size"],random_state=seed,stratify=y)
    if not np.array_equal(split.split.to_numpy(),np.where(np.isin(np.arange(len(y)),test),"test","development")):
        raise ValueError("Original split membership mismatch")
    for role,idx,fn in [("development",dev,"development_oof_predictions.csv"),("test",test,"test_predictions_all_models.csv")]:
        tab=pd.read_csv(ref/fn,usecols=["source_row_position","y_true",HYBRID])
        if not np.array_equal(tab.source_row_position.to_numpy(),pos.to_numpy()[idx]) or not np.array_equal(tab.y_true,y[idx]):
            raise ValueError(f"Reference {role} ordering mismatch")
        if role=="development":ref_dev=tab[HYBRID].to_numpy()
        else:ref_test=tab[HYBRID].to_numpy()
    yd,yt=y[dev],y[test]
    if (len(yd),int(yd.sum()),len(yt),int(yt.sum()))!=(79867,188,19967,47):
        raise ValueError("Frozen cohort counts mismatch")
    if not np.isfinite(np.r_[ref_dev,ref_test]).all() or not ((np.r_[ref_dev,ref_test]>=0)&(np.r_[ref_dev,ref_test]<=1)).all():
        raise ValueError("Invalid reference probabilities")
    print("PASS: frozen cohort, raw operations linkage, prediction order and outcomes.")
    print("Missingness, development and holdout (aggregate):")
    print(pd.DataFrame({"development":X.iloc[dev].isna().sum(),"holdout":X.iloc[test].isna().sum()}).to_string())
    cv=list(StratifiedKFold(n_splits=config["n_folds"],shuffle=True,random_state=seed).split(X.iloc[dev],yd))
    oof_all={};test_all={};rows=[]
    for name,cols in MODELS.items():
        oof=np.full(len(dev),np.nan);fold_test=[]
        for fold,(tr,va) in enumerate(cv,1):
            fs=seed+fold*100
            model=make_pipeline(cols,config["logistic_c"],fs,config["logistic_max_iter"])
            model.fit(X.iloc[dev[tr]][cols],yd[tr])
            v=model.predict_proba(X.iloc[dev[va]][cols])[:,1]
            t=model.predict_proba(X.iloc[test][cols])[:,1]
            vc,tc=calibrate(yd[va],v,t,config["platt_c"],config["platt_crossfit_folds"],fs+12)
            oof[va]=vc;fold_test.append(tc)
            print(f"{name}: fold {fold} completed",flush=True)
        hold=np.mean(fold_test,axis=0)
        if not np.isfinite(oof).all() or not np.isfinite(hold).all():
            raise RuntimeError("Incomplete predictions")
        t=threshold(yd,oof,config["target_sensitivity"])
        rows.append({"model":name,"OOF_AUROC":roc_auc_score(yd,oof),"OOF_AUPRC":average_precision_score(yd,oof),
                     "OOF_Brier":brier_score_loss(yd,oof),**metrics(yt,hold,t)})
        oof_all[name]=oof;test_all[name]=hold
    t=threshold(yd,ref_dev,config["target_sensitivity"])
    rows.append({"model":"Hybrid DARN-XGB Blend (reference)","OOF_AUROC":roc_auc_score(yd,ref_dev),
                 "OOF_AUPRC":average_precision_score(yd,ref_dev),"OOF_Brier":brier_score_loss(yd,ref_dev),**metrics(yt,ref_test,t)})
    summary=pd.DataFrame(rows)
    print("\nClinical benchmark performance")
    print(summary.to_string(index=False,float_format=lambda v:f"{v:.8g}"))
    comparisons=paired(yt,ref_test,list(test_all.values()),args.n_bootstrap,20261225)
    print("\nHybrid minus comparator; negative Brier favors hybrid. Holm across two new comparisons per metric.")
    print(comparisons.to_string(index=False,float_format=lambda v:f"{v:.8g}"))
    out.mkdir(parents=True,exist_ok=False)
    summary.to_csv(out/"clinical_benchmark_metrics.csv",index=False)
    comparisons.to_csv(out/"clinical_benchmark_paired.csv",index=False)
    (out/"provenance.json").write_text(json.dumps({"reference_run":str(ref),"models":MODELS,"config":config,
          "pcs_group":"first three characters of the recorded ICD-10-PCS code, not surgical severity",
          "asa":"raw operations, missing encoded as category","age":"recorded age category",
          "bootstrap_replicates":args.n_bootstrap,"bootstrap_seed":20261225},indent=2))
    # Private SCU artifacts only, never printed or written to Git.
    for idx,labels,preds,fn in [(dev,yd,oof_all,"development_oof_predictions.csv"),(test,yt,test_all,"test_predictions.csv")]:
        table=pd.DataFrame({"source_row_position":pos.to_numpy()[idx],"y_true":labels,**preds})
        table.to_csv(out/fn,index=False)
    (out/"SUCCESS").write_text("Complete\n")
    print("Output:",out)
    print("Locally fitted preoperative clinical benchmarks, not SORT, SRS, P-POSSUM or ACS-NSQIP.")

if __name__=="__main__":
    main()
