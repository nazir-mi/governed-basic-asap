from __future__ import annotations
import hashlib
import gc
import json
import time
from pathlib import Path
import os
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.special import expit, logit
from scipy.optimize import brentq
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
FEATURES = ['age', 'bp_diastole', 'bp_systolic', 'heart_rate', 'respiratory_rate', 'spo2', 'temperature_c', 'abdominal_pain', 'chest_pain', 'back_pain', 'headache', 'other_pain', 'cardiovascular_history', 'dm', 'ckd']

def binary(s):
    return pd.to_numeric(s, errors='coerce').fillna(0).gt(0).astype('int8')

def kaggle_transport(df):
    out = pd.DataFrame(index=df.index)
    out['age'] = pd.to_numeric(df.age, errors='coerce')
    out['bp_diastole'] = pd.to_numeric(df.bp_diastole, errors='coerce')
    out['bp_systolic'] = pd.to_numeric(df.bp_systolic, errors='coerce')
    out['heart_rate'] = pd.to_numeric(df.heart_rate_final, errors='coerce')
    out['respiratory_rate'] = pd.to_numeric(df.respiratory, errors='coerce')
    out['spo2'] = pd.to_numeric(df.spo2, errors='coerce')
    t = pd.to_numeric(df.temperature, errors='coerce')
    out['temperature_c'] = np.where(t.gt(60), (t - 32) * 5 / 9, t)
    for c in ['abdominal_pain', 'chest_pain', 'back_pain', 'headache', 'dm', 'ckd']:
        out[c] = binary(df[c])
    others = ['arm_pain', 'breast_pain', 'dental_pain', 'ear_pain', 'eye_pain', 'pelvic_pain', 'unclassified']
    out['other_pain'] = pd.concat([binary(df[c]) for c in others], axis=1).max(axis=1).astype('int8')
    out['cardiovascular_history'] = np.maximum(binary(df.htn), binary(df.chd))
    return out[FEATURES]

def profile_groups(df):
    normalized = df.copy()
    for c in normalized:
        if pd.api.types.is_numeric_dtype(normalized[c]):
            normalized[c] = pd.to_numeric(normalized[c], errors='coerce').round(6).fillna(-999999)
        else:
            normalized[c] = normalized[c].fillna('<NA>').astype(str).str.strip().str.upper()
    return pd.util.hash_pandas_object(normalized, index=False).astype('uint64').to_numpy()

def model_factory(name, seed):
    if name == 'Logistic Regression':
        return Pipeline([('imputer', SimpleImputer(strategy='median')), ('scale', StandardScaler()), ('model', LogisticRegression(max_iter=3000, solver='lbfgs', random_state=seed))])
    if name == 'Random Forest':
        m = RandomForestClassifier(n_estimators=180, max_depth=14, min_samples_leaf=20, max_features='sqrt', n_jobs=1, random_state=seed)
    elif name == 'XGBoost':
        m = XGBClassifier(n_estimators=180, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=10, reg_lambda=1.0, objective='binary:logistic', eval_metric='logloss', n_jobs=1, random_state=seed)
    elif name == 'LightGBM':
        m = LGBMClassifier(n_estimators=180, learning_rate=0.05, num_leaves=31, min_child_samples=40, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, n_jobs=1, random_state=seed, verbosity=-1)
    else:
        raise KeyError(name)
    return Pipeline([('imputer', SimpleImputer(strategy='median')), ('model', m)])
