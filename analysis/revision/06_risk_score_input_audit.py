#!/usr/bin/env python3
"""Aggregate feasibility audit for published surgical risk-score inputs.

No scoring, proxy construction, model training, or patient-level export.
Column-name matches are candidates only, not validated input mappings.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

GROUPS = {
 "Age": r"^age$|^age_years$",
 "ASA status": r"^asa$|asa.?ps|asa.?class",
 "Urgency / emergency": r"emop|urgenc|emergency|cepod|ncepod|elective",
 "Surgical specialty / department": r"specialt|department|^dept$|^surgdept$|^surgical_dept$",
 "Operative severity / complexity": r"severity|complexity|bupa|surgical.?grade|operative.?grade|^op_grade$",
 "Procedure coding": r"icd10.?pcs|icd.?pcs|^cpt|procedure.?code|^opname$|^op_name$",
 "Cancer and malignancy": r"cancer|malignan|neoplasm|metasta|leukemia|lymphoma",
 "Cardiac / respiratory status": r"cardiac|heart.?failure|chf|dyspn|copd|respiratory|angina|chest.?x|cardiomeg|jugular",
 "Preoperative SBP / pulse": r"(^|_)sbp(_|$)|systolic|(^|_)hr(_|$)|heart.?rate|pulse",
 "Glasgow Coma Scale": r"glasgow|(^|_)gcs(_|$)",
 "Preoperative hemoglobin / WBC": r"hemoglobin|haemoglobin|(^|_)hgb(_|$)|(^|_)hb(_|$)|(^|_)wbc(_|$)|leukocyte",
 "Preoperative urea / sodium / potassium": r"(^|_)bun(_|$)|urea|sodium|potassium|(^|_)na(_|$)|(^|_)k(_|$)",
 "ECG findings": r"(^|_)ecg(_|$)|(^|_)ekg(_|$)|atrial.?fibr|ectopi|q.?wave|st.?segment",
 "Operative blood loss": r"blood.?loss|(^|_)ebl(_|$)",
 "Number of procedures": r"num.?proc|proc.?count|n.?procedures|procedure.?number",
 "Peritoneal soiling": r"peritoneal|soiling|contamination",
 "ACS NSQIP patient inputs": r"^bmi$|^sex$|functional.?status|dependen|steroid|ascites|sepsis|ventilat|diabetes|dialysis|renal.?failure|hypertension|smok"
}

def match(header, expression):
    return [c for c in header if re.search(expression,str(c),re.I)]

def coverage(frame, columns, mask):
    for col in columns:
        s=frame.loc[mask,col]
        n=int(s.notna().sum())
        print(f"    {col}: nonmissing={n}/{len(s)} ({100*n/max(len(s),1):.1f}%), unique={s.nunique(dropna=True)}")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-run",required=True,type=Path)
    parser.add_argument("--raw-operations",required=True,type=Path)
    args=parser.parse_args()
    config=json.loads((args.reference_run/"config.json").read_text())
    data=Path(config["data_path"])
    split=pd.read_csv(args.reference_run/"outer_split_rows.csv",usecols=["source_row_position","split","outcome"])
    if len(split)!=99834 or split.outcome.sum()!=235 or not split.source_row_position.is_unique:
        raise ValueError("Frozen cohort mismatch")
    header=pd.read_csv(data,nrows=0).columns.tolist()
    raw_header=pd.read_csv(args.raw_operations,nrows=0).columns.tolist()
    print("RISK-SCORE INPUT FEASIBILITY AUDIT")
    print("Final data:",data)
    print("Operations:",args.raw_operations)
    print("Raw operations header:",", ".join(raw_header))
    for prefix in ("PROC_","DIAG_","CCI_","preop_","intraop_"):
        print(f"Model-data {prefix} columns: {sum(c.startswith(prefix) for c in header)}")
    final_candidates=set()
    raw_candidates=set()
    for expr in GROUPS.values():
        final_candidates.update(match(header,expr))
        raw_candidates.update(match(raw_header,expr))
    # Keep actual explicit fields; derived procedure one-hot variables
    # are counted above instead of being interpreted as a count of procedures.
    final_candidates={c for c in final_candidates if not c.startswith("PROC_")}
    if "op_id" not in header or "op_id" not in raw_header:
        raise ValueError("Operation identifier unavailable")
    target=config.get("target_column","mortality_30d")
    cols=sorted(final_candidates|{"op_id",target})
    source=pd.read_csv(data,usecols=cols,low_memory=False,dtype={"op_id":"string"})
    pos=pd.to_numeric(split.source_row_position,errors="coerce")
    if pos.isna().any() or (pos%1!=0).any() or not pos.between(0,len(source)-1).all():
        raise ValueError("Invalid source positions")
    frozen=source.iloc[pos.astype(int).to_numpy()].reset_index(drop=True)
    if not frozen[target].eq(split.outcome.to_numpy()).all() or not frozen.op_id.is_unique or frozen.op_id.isna().any():
        raise ValueError("Source outcome or ID mismatch")
    raw=pd.read_csv(args.raw_operations,usecols=sorted(raw_candidates|{"op_id"}),low_memory=False,dtype={"op_id":"string"})
    if not raw.op_id.is_unique:
        raise ValueError("Raw operation IDs not unique")
    raw=raw.set_index("op_id").reindex(frozen.op_id).reset_index()
    matched=int(frozen.op_id.isin(pd.read_csv(args.raw_operations,usecols=["op_id"],dtype="string").op_id).sum())
    print(f"Matched frozen operations: {matched}/{len(frozen)}")
    mask=split.split.eq("test").to_numpy()
    print(f"Holdout coverage: N={int(mask.sum())}; events={int(split.loc[mask,'outcome'].sum())}")
    for name,expr in GROUPS.items():
        print("\n"+name)
        fc=sorted(set(match(frozen.columns,expr)) & final_candidates)
        rc=sorted(set(match(raw.columns,expr)) & raw_candidates)
        print("  Final model-data candidates:")
        coverage(frozen,fc,mask)
        if not fc: print("    (none)")
        print("  Raw operations candidates:")
        coverage(raw,rc,mask)
        if not rc: print("    (none)")
    print("\nSelected categorical field distributions (aggregate; small groups combined):")
    for label,df in [("model data",frozen),("operations",raw)]:
        for col in ["asa","emop","department","dept","surgdept","urgency","surgical_severity"]:
            if col not in df: continue
            counts=df.loc[mask,col].fillna("<missing>").astype(str).value_counts()
            if len(counts)>30:
                print(f"  {label}/{col}: more than 30 levels, not printed")
                continue
            print(f"  {label}/{col}: {counts[counts>=10].to_dict()}; pooled small levels={int(counts[counts<10].sum())}")
    print("\nREVIEW REQUIRED: verify definitions, units and time of ascertainment. Candidate proxies are not published score inputs. No model fit or patient-level output.")

if __name__=="__main__":
    main()
