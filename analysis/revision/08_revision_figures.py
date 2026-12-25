#!/usr/bin/env python3
"""Publication-quality figures for clinical comparators and L1 sensitivity.

Uses verified saved aggregate metrics and aligned locked-holdout predictions.
No model fitting, holdout model selection, or row-level export.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score

MODELS=["Uniform DARN","XGBoost","Hybrid DARN-XGB Blend"]
COLORS={"Uniform DARN":"#0072B2","XGBoost":"#D55E00","Hybrid DARN-XGB Blend":"#009E73"}
SHORT={"Uniform DARN":"Uniform DARN","XGBoost":"XGBoost","Hybrid DARN-XGB Blend":"Hybrid blend"}
BUDGETS=[30,40,50,60]
METRICS=["AUROC","AUPRC","Brier"]
LABELS=["AUROC","Average precision (AUPRC)","Brier score"]
CLINICAL=["ASA-only logistic","Basic preoperative logistic","Expanded preoperative logistic","Hybrid DARN-XGB Blend"]
CLINCOL=["#777777","#0072B2","#D55E00","#009E73"]

plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.labelsize":11,
                     "axes.titlesize":11,"axes.titleweight":"bold","legend.fontsize":9,
                     "xtick.labelsize":9,"ytick.labelsize":9,"pdf.fonttype":42,"ps.fonttype":42,
                     "svg.fonttype":"none","axes.spines.top":False,"axes.spines.right":False,
                     "figure.facecolor":"white","savefig.facecolor":"white"})

def save(fig,out,name):
    for ext in ["pdf","svg","png","tiff"]:
        kwargs={"dpi":600} if ext in ("png","tiff") else {}
        if ext=="tiff":kwargs["pil_kwargs"]={"compression":"tiff_lzw"}
        fig.savefig(out/f"{name}.{ext}",bbox_inches="tight",pad_inches=.12,**kwargs)
    plt.close(fig)

def panel(ax,letter,title):
    ax.set_title(f"{letter}. {title}",loc="left",pad=10)
    ax.grid(axis="y",color="#e0e0e0",linewidth=.6)
    ax.set_axisbelow(True)

def clinical_figure(ref,clin,out):
    reference=pd.read_csv(ref/"test_predictions_all_models.csv",usecols=["source_row_position","y_true","asa_only_logistic_calibrated_probability","hybrid_darn_xgb_blend_calibrated_probability"]).set_index("source_row_position")
    new=pd.read_csv(clin/"test_predictions.csv").set_index("source_row_position")
    if not reference.index.is_unique or not new.index.is_unique or len(reference)!=len(new) or set(reference.index)!=set(new.index):
        raise ValueError("Clinical prediction alignment failed")
    new=new.reindex(reference.index)
    y=reference.y_true.to_numpy()
    if len(y)!=19967 or y.sum()!=47 or not np.array_equal(y,new.y_true):
        raise ValueError("Unexpected holdout outcomes")
    pred=[reference.asa_only_logistic_calibrated_probability.to_numpy(),
          new["Basic preoperative logistic"].to_numpy(),new["Expanded preoperative logistic"].to_numpy(),
          reference.hybrid_darn_xgb_blend_calibrated_probability.to_numpy()]
    if not np.isfinite(pred).all() or not ((np.asarray(pred)>=0)&(np.asarray(pred)<=1)).all():
        raise ValueError("Invalid clinical probabilities")
    summary=pd.read_csv(clin/"clinical_benchmark_metrics.csv").set_index("model")
    saved=pd.read_csv(ref/"test_model_metrics.csv")
    asa=saved.loc[saved.model.eq("ASA-only Logistic")]
    if len(asa)!=1:
        raise ValueError("ASA reference row missing or duplicated")
    rows=[asa.iloc[0],summary.loc[CLINICAL[1]],summary.loc[CLINICAL[2]],summary.loc["Hybrid DARN-XGB Blend (reference)"]]
    fig,axes=plt.subplots(2,2,figsize=(11.4,8.5),layout="constrained")
    a,b,c,d=axes.flat
    for name,color,p,row in zip(CLINICAL,CLINCOL,pred,rows):
        auc=roc_auc_score(y,p);ap=average_precision_score(y,p)
        if not np.isclose(auc,row.AUROC,atol=1e-8) or not np.isclose(ap,row.AUPRC,atol=1e-8):
            raise ValueError(f"Clinical metric mismatch: {name}")
        fpr,tpr,_=roc_curve(y,p); pr,re,_=precision_recall_curve(y,p)
        a.plot(fpr,tpr,label=f"{name} ({auc:.3f})",color=color,lw=2)
        b.step(re,pr,where="post",label=f"{name} ({ap:.3f})",color=color,lw=2)
    a.plot([0,1],[0,1],ls="--",lw=1,color="#999999")
    a.set(xlim=(0,1),ylim=(0,1.02),xlabel="False-positive rate",ylabel="Sensitivity")
    a.legend(loc="lower right",frameon=False,fontsize=8)
    panel(a,"A","Receiver operating characteristic")
    b.axhline(y.mean(),color="#999999",ls="--",lw=1,label=f"Prevalence ({100*y.mean():.2f}%)")
    b.set(xlim=(0,1),ylim=(0,1.02),xlabel="Recall",ylabel="Precision")
    b.legend(loc="upper right",frameon=False,fontsize=8)
    panel(b,"B","Precision–recall")
    labels=["ASA only","Basic preop","Expanded preop","Hybrid blend"]
    xx=np.arange(4)
    alerts=np.array([(row.TP+row.FP)/len(y)*100 for row in rows])
    tp=np.array([row.TP for row in rows])
    bars=c.bar(xx,alerts,color=CLINCOL,width=.62)
    c.bar_label(bars,labels=[f"{v:.1f}%" for v in alerts],padding=3,fontsize=9)
    c.set_xticks(xx,labels,rotation=14,ha="right")
    c.set_ylabel("Encounters flagged (%)");c.set_ylim(0,max(alerts)*1.19)
    panel(c,"C","Clinical alert burden")
    sens=np.array([row.Recall for row in rows])*100
    spec=np.array([row.Specificity for row in rows])*100
    d.bar(xx-.18,sens,.36,label="Sensitivity",color="#0072B2")
    d.bar(xx+.18,spec,.36,label="Specificity",color="#D55E00")
    for x,count,v in zip(xx,tp,sens):
        d.text(x-.18,v+2,f"{int(count)}/47",ha="center",fontsize=8)
    d.set_xticks(xx,labels,rotation=14,ha="right");d.set_ylim(0,116);d.set_ylabel("Performance (%)")
    d.legend(loc="upper center",ncols=2,frameon=False)
    panel(d,"D","Detection at development-defined thresholds")
    save(fig,out,"clinical_benchmark_comparison")

def sensitivity_figure(ref,sens,out):
    base=pd.read_csv(ref/"test_model_metrics.csv").set_index("model")
    tests=[]
    for k in BUDGETS:
        for mode in ("full","no_intraop"):
            folder=sens/f"{mode}_K{k}"
            if not (folder/"SUCCESS").is_file():
                raise ValueError(f"Incomplete sensitivity run: {folder}")
            df=pd.read_csv(folder/"test_metrics.csv")
            if len(df)!=3 or set(df.model)!=set(MODELS) or not df.budget.eq(k).all():
                raise ValueError(f"Sensitivity metrics mismatch: {folder}")
            df["mode"]=mode;tests.append(df)
    data=pd.concat(tests,ignore_index=True)
    pairs=pd.read_csv(sens/"paired_comparisons.csv")
    ablation=pairs.loc[pairs.contrast.eq("full_minus_no_intraop")]
    fig,axes=plt.subplots(2,3,figsize=(12.8,7.4),layout="constrained")
    for j,(metric,label) in enumerate(zip(METRICS,LABELS)):
        ax=axes[0,j]
        for model in MODELS:
            full=data.loc[(data.model==model)&(data["mode"]=="full")].sort_values("budget")
            ax.plot(range(4),full[metric],marker="o",lw=1.7,color=COLORS[model],label=SHORT[model])
            ax.scatter([4.45],[base.loc[model,metric]],marker="D",s=42,color=COLORS[model],zorder=4)
        ax.axvline(3.65,color="#bbbbbb",lw=.8,ls=":")
        ax.set_xticks([0,1,2,3,4.45],["30","40","50","60","650 ref."])
        ax.set_xlabel("Selected transformed features");ax.set_ylabel(label)
        panel(ax,"ABC"[j],f"Feature reduction: {metric}")
        if j==0:ax.legend(loc="lower right",frameon=False,fontsize=8)
        if metric=="Brier":ax.ticklabel_format(axis="y",style="sci",scilimits=(0,0))
        ax=axes[1,j]
        for i,model in enumerate(MODELS):
            df=ablation.loc[(ablation.model==model)&(ablation.metric==metric)].sort_values("budget")
            if len(df)!=4 or list(df.budget)!=BUDGETS:raise ValueError("Paired ablation summary incomplete")
            x=np.arange(4)+(i-1)*.17
            # Percentile intervals need not enclose the observed point estimate.
            for xx,row in zip(x,df.itertuples()):
                ax.vlines(xx,row.ci_low,row.ci_high,color=COLORS[model],lw=1.3)
                ax.hlines([row.ci_low,row.ci_high],xx-.04,xx+.04,color=COLORS[model],lw=1.3)
            ax.scatter(x,df.delta,color=COLORS[model],s=23,zorder=3)
        ax.axhline(0,ls="--",color="#999999",lw=1)
        ax.set_xticks(range(4),[str(k) for k in BUDGETS]);ax.set_xlabel("Selected transformed features")
        ax.set_ylabel(f"Δ {metric} (full − no intraop)")
        panel(ax,"DEF"[j],f"Domain ablation: {metric}")
        if metric=="Brier":ax.ticklabel_format(axis="y",style="sci",scilimits=(0,0))
    save(fig,out,"reduced_feature_domain_ablation")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference-run",required=True,type=Path)
    p.add_argument("--sensitivity-dir",required=True,type=Path)
    p.add_argument("--clinical-dir",required=True,type=Path)
    p.add_argument("--output-dir",required=True,type=Path)
    args=p.parse_args()
    out=args.output_dir.resolve()
    if out.exists():p.error("Use a new output directory")
    if not (args.clinical_dir/"SUCCESS").is_file():raise ValueError("Clinical experiment incomplete")
    out.mkdir(parents=True)
    clinical_figure(args.reference_run,args.clinical_dir,out)
    sensitivity_figure(args.reference_run,args.sensitivity_dir,out)
    print("Created:")
    for f in sorted(out.iterdir()):print(f.name,f.stat().st_size)
    print("Vector PDF/SVG and 600-dpi PNG/TIFF. Review before assigning final figure numbers.")

if __name__=="__main__":
    main()
