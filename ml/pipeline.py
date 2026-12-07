"""Identical wavelength ordering and transformations in training and inference."""

import re
import time

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from backend.schema import BANDS, W

NAMES = BANDS[:-1] + ["810/680", "ND(810,680)", "705–730 slope"]


def synthetic(rng, stressed, noise):
    w = np.array(W)
    red_edge = 1 / (1 + np.exp(-(w - 713) / 15))
    severity = np.clip(rng.normal(0.65 if stressed else 0.25, 0.21), 0, 1)
    signal = (
        0.08
        + 0.08 * np.exp(-(((w - 550) / 36) ** 2))
        + (0.49 - 0.18 * severity) * red_edge
        + 0.10 * severity * np.exp(-(((w - 670) / 52) ** 2))
    )
    return np.clip(
        signal * rng.uniform(0.9, 1.08) + rng.normal(0, noise, len(w)), 0.001, 0.99
    )


def demo_data(n=320):
    rng = np.random.default_rng(241)
    return pd.DataFrame(
        [
            dict(
                plant_id=f"TRAIN-{i}",
                label=int(i % 2),
                **dict(zip(BANDS, synthetic(rng, i % 2, 0.016))),
            )
            for i in range(n)
        ]
    )


def resample(df, plant, label):
    if (label and label not in df) or (plant and plant not in df):
        raise ValueError("Check plant and label column mapping")
    bands = {}
    for name in df.columns:
        m = re.fullmatch(
            r"(?:wl[_ -]?)?(\d{3}(?:\.\d+)?)(?:\s*nm)?", str(name).strip(), re.I
        )
        if m:
            bands[name] = float(m[1])
    out = pd.DataFrame(index=df.index)
    for w in W[:-1]:
        cols = [k for k, v in bands.items() if abs(v - w) <= 10]
        if not cols or w < min(bands.values()) or w > max(bands.values()):
            raise ValueError(f"Missing wavelength coverage at {w} nm")
        vals = df[cols].apply(pd.to_numeric, errors="coerce")
        out[str(w)] = vals.mean(axis=1, skipna=False)
    exact_940 = [name for name, value in bands.items() if value == 940]
    if exact_940:
        out["940"] = (
            df[exact_940]
            .apply(pd.to_numeric, errors="coerce")
            .mean(axis=1, skipna=False)
        )
    out["plant_id"] = (
        df[plant].astype(str) if plant else ["row-" + str(i) for i in range(len(df))]
    )
    if plant and (df[plant].isna().any() or (out.plant_id.str.strip() == "").any()):
        raise ValueError("Missing plant identifiers")
    raw_labels = df[label] if label else pd.Series(None, index=df.index, dtype=object)
    labels = (
        raw_labels.astype(str)
        .str.strip()
        .str.lower()
        .map({"control": 0, "water-deficit": 1, "0": 0, "1": 1, "0.0": 0, "1.0": 1})
    )
    if (labels.isna() & raw_labels.notna()).any():
        raise ValueError("Map labels to Control / Water-Deficit or 0 / 1")
    out["label"] = labels
    for column in (
        "field_id",
        "zone_id",
        "timestamp",
        "latitude",
        "longitude",
        "gps_fix",
    ):
        if column in df:
            out[column] = df[column]
    arr = out[[k for k in BANDS if k in out]].to_numpy()
    if not np.isfinite(arr).all() or arr.min() < 0 or arr.max() > 1:
        raise ValueError(
            "Expected finite fractional reflectance. Calibrate raw counts before training."
        )
    return out


class Features(TransformerMixin, BaseEstimator):
    def __init__(self, smooth=True):
        self.smooth = smooth

    def fit(self, X, y=None):
        self.transform(X)
        return self

    def transform(self, X):
        x = np.asarray(X, dtype=float)
        if x.ndim != 2 or x.shape[1] != 17 or not np.isfinite(x).all():
            raise ValueError("Expected 17 ordered finite channels")
        a = savgol_filter(x, 5, 2, axis=1) if self.smooth else x
        snv = (a - a.mean(1, keepdims=True)) / np.maximum(a.std(1, keepdims=True), 1e-8)
        red, nir = x[:, 10], x[:, 14]
        return np.column_stack(
            (
                snv,
                nir / np.maximum(red, 0.001),
                (nir - red) / np.maximum(red + nir, 0.001),
                (x[:, 12] - x[:, 11]) / 25,
            )
        )


def metrics(y, s, t=0.5):
    tn, fp, fn, tp = map(
        int, confusion_matrix(y, np.asarray(s) >= t, labels=[0, 1]).ravel()
    )

    def div(a, b):
        return a / b if b else 0.0

    return dict(
        accuracy=div(tp + tn, len(y)),
        precision=div(tp, tp + fp),
        recall=div(tp, tp + fn),
        f1=div(2 * tp, 2 * tp + fp + fn),
        f2=div(5 * tp, 5 * tp + 4 * fn + fp),
        confusion=[[tn, fp], [fn, tp]],
    )


def splits(y, g, n, seed):
    for a in range(12):
        folds = [
            te
            for tr, te in StratifiedGroupKFold(
                n, shuffle=True, random_state=seed + a
            ).split(np.zeros(len(y)), y, g)
        ]
        if all(len(set(y[f])) == 2 for f in folds):
            return folds
    raise ValueError("More independent plant groups of both classes are needed")


def train_models(df, cfg):
    df = df.dropna(subset=["label"]).reset_index(drop=True)
    x = df[BANDS[:-1]].to_numpy()
    y = df.label.to_numpy()
    g = df.plant_id.to_numpy()
    if len(np.unique(g)) < 16:
        raise ValueError("Supply at least 16 independent plants for grouped evaluation")
    folds = splits(y, g, 5, cfg.seed)
    tr = np.concatenate(folds[:3])
    learn, te = folds[3:]
    cvfolds = splits(y[tr], g[tr], 3, cfg.seed)
    cv = [(np.setdiff1d(np.arange(len(tr)), v), v) for v in cvfolds]
    algorithms = {
        "SVM": SVC(C=cfg.svm_c, probability=True, random_state=cfg.seed),
        "Random Forest": RandomForestClassifier(
            n_estimators=cfg.trees, max_depth=cfg.depth, random_state=cfg.seed, n_jobs=1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=cfg.trees,
            max_depth=cfg.depth,
            learning_rate=cfg.learning_rate,
            random_state=cfg.seed,
            n_jobs=1,
        ),
    }
    for name, est in algorithms.items():
        pipe = make_pipeline(
            Features(cfg.smooth),
            SelectKBest(f_classif, k=cfg.selected),
            StandardScaler(),
            est,
        )
        cvscores = cross_val_score(pipe, x[tr], y[tr], cv=cv, scoring="f1")
        pipe.fit(x[tr], y[tr])
        start = time.perf_counter()
        scores = pipe.predict_proba(x[te])[:, 1]
        prediction_ms = (time.perf_counter() - start) * 1000 / len(te)
        m = metrics(y[te], scores)
        m["ms_per_record"] = prediction_ms
        fpr, tpr, _ = roc_curve(y[te], scores)
        p, r, _ = precision_recall_curve(y[te], scores)
        selected = np.array(NAMES)[pipe[1].get_support()].tolist()
        m.update(
            roc=[fpr.tolist(), tpr.tolist()],
            pr=[r.tolist(), p.tolist()],
            auc=float(roc_auc_score(y[te], scores)),
            group_cv_f1=cvscores.tolist(),
            features=selected,
            importance=dict(
                zip(selected, map(float, getattr(est, "feature_importances_", [])))
            ),
            train_rows=len(tr),
            evaluation_rows=len(te),
            learning_rows=len(learn),
        )
        yield name, pipe, m, learn, sorted(set(g[tr]) | set(g[te]))
