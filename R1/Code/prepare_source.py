"""Build the study's 60-column input from a matching, ordered source CSV."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

# Working name -> source column. The chd alias is the valve-history indicator.
FIELDS = {
    "age": "age",
    "arrival_mode": "arrivalmode",
    "arrival_month": "arrivalmonth",
    "arrival_day": "arrivalday",
    "arrival_hour_bin": "arrivalhour_bin",
    "disposition": "disposition",
    "abdominal_pain": "abdomnlpain",
    "chest_pain": "chestpain",
    "back_pain": "cc_backpain",
    "unclassified": "unclassified",
    "ckd": "chrkidneydisease",
    "dm": "diabmelnoc",
    "headache": "headachemig",
    "htn": "htn",
    "n_admissions": "n_admissions",
    "hr": "triage_vital_hr",
    "bp_systolic": "triage_vital_sbp",
    "bp_diastole": "triage_vital_dbp",
    "respiratory": "triage_vital_rr",
    "temperature": "triage_vital_temp",
    "pulse_rate": "pulse_last",
    "spo2": "spo2_last",
    "cough": "cc_cough",
    "chd": "hrtvalvedx",
    "asthma": "asthma",
    "bronchitis": "bronchitis",
    "dizziness": "dizziness",
    "glaucoma": "glaucoma",
    "hepatitis": "hepatitis",
    "paralysis": "paralysis",
    "pneumonia": "pneumonia",
    "sicklecell": "sicklecell",
    "arm_pain": "cc_armpain",
    "breast_pain": "cc_breastpain",
    "dental_pain": "cc_dentalpain",
    "diarrhea": "cc_diarrhea",
    "ear_pain": "cc_earpain",
    "eye_pain": "cc_eyepain",
    "fever": "cc_fever",
    "pelvic_pain": "cc_pelvicpain"
}
N = 204247
VITALS = ("hr", "pulse_rate", "bp_systolic", "bp_diastole", "respiratory", "temperature", "spo2")


def read_extract(path):
    def read(f):
        return pd.read_csv(f, usecols=list(FIELDS.values()), nrows=N, float_precision="round_trip")
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive, archive.open("dataset2.csv") as stream:
            raw = read(stream)
    else:
        raw = read(path)
    return raw.rename(columns={v: k for k, v in FIELDS.items()})[list(FIELDS)].copy()


def prepare(df):
    if len(df) != N or df.disposition.isna().any() or set(df.disposition) != {"Admit", "Discharge"}:
        raise ValueError("Check the source version, row count and disposition coding.")
    for key in ("abdominal_pain", "chest_pain", "unclassified", "ckd", "dm", "headache",
                "htn", "chd", "asthma", "bronchitis", "dizziness", "glaucoma", "hepatitis",
                "paralysis", "pneumonia", "sicklecell"):
        if not df[key].isin([0, 1]).all():
            raise ValueError(f"Unexpected history values in {key}")
        df[key] = df[key].astype(int)
    df["y"] = df.disposition.eq("Admit").astype(int)
    # Preserve the workbook's six category labels for the wider fitted models.
    hours = {"03-06", "07-10", "11-14", "15-18", "19-22", "23-02"}
    if set(df.arrival_hour_bin) != hours:
        raise ValueError("Expected the six original four-hour labels.")
    df["arrival_hour_bin"] = df.arrival_hour_bin.replace(
        {h: "2026-" + h + " 00:00:00" for h in ("03-06", "07-10", "11-14")})
    df["arrival_hour_bin_raw"] = df.arrival_hour_bin
    df["arrival_mode_missing"] = df.arrival_mode.isna().astype(int)
    df["arrival_mode"] = df.arrival_mode.fillna("Unknown").str.strip()
    # Match spreadsheet precision in these positive, decimal-valued fields.
    for col in ("hr", "bp_systolic", "bp_diastole", "respiratory", "temperature"):
        df[col] = df[col].map(lambda x: float(str(x)[:16]), na_action="ignore")
    for col in VITALS:
        df[col + "_missing"] = df[col].isna().astype(int)
    df["vitals_missing_count"] = df[list(VITALS)].isna().sum(axis=1)
    df["heart_rate_disagreement_flag"] = (df.hr - df.pulse_rate).abs().gt(10).astype(int)
    df["heart_rate_final"] = df.hr.fillna(df.pulse_rate)
    df["heart_rate_final_missing"] = df.heart_rate_final.isna().astype(int)
    for name, field, test in [
        ("tachycardia", "heart_rate_final", df.heart_rate_final.ge(120)),
        ("hypotension", "bp_systolic", df.bp_systolic.lt(90)),
        ("tachypnea", "respiratory", df.respiratory.ge(24)),
        ("hypoxia", "spo2", df.spo2.lt(94)),
        ("fever_temp", "temperature", df.temperature.ge(100.4)),
        ("hypothermia", "temperature", df.temperature.lt(95)),
    ]:
        df[name + "_flag"] = np.where(df[field].isna(), np.nan, test.astype(float))
    counts = (df.y.sum(), df.arrival_mode_missing.sum(), df.hr.isna().sum(),
              df.temperature.isna().sum(), df.spo2.isna().sum(), df.chd.sum())
    if counts != (63660, 7075, 62253, 68325, 110055, 10705):
        raise ValueError("Source order or coding differs from the study extract. Check the input.")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Ordered source CSV or ZIP containing dataset2.csv")
    parser.add_argument("output", type=Path, help="New private path for triage_cleaned_working.csv")
    args = parser.parse_args()
    table = prepare(read_extract(args.source))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False, mode="x")
    print("Wrote 204,247 encounters, 60 columns, 63,660 admissions.")
