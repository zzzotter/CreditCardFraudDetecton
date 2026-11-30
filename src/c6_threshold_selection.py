# -*- coding: utf-8 -*-
"""C·DAY6 阈值对照：在验证集比较候选模型、特征与阈值，确定最终方案。

- 候选配置 = 模型(RF/LightGBM) × 特征(全 30 / MI Top-20 / MI Top-10) ×
  采样(无 / Borderline / Conservative)，仅取表现较好的组合，避免穷举。
- 复用 DAY3—DAY5 已保存的验证集预测概率做阈值扫描（不重复训练）；
  特征子集 × 采样组合的少数新配置在验证集上补齐训练并保存概率。
- 统一用 src/evaluation.py 口径；阈值在验证集上扫描，测试集不读取。

输出：
    results/tables/c6_threshold_comparison.csv     （阈值对照长表）
    results/tables/c6_best_operating_points.csv    （各配置关键工作点）
    results/tables/{key}_valid_predictions.csv     （新训练配置的概率）
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

SCRIPT_PATH = os.path.abspath(__file__)
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_PATH))
SRC_DIR = os.path.dirname(SCRIPT_PATH)
sys.path.insert(0, SRC_DIR)

from evaluation import save_validation_predictions  # noqa: E402

DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
TABLES_DIR = os.path.join(PROJECT_ROOT, "results", "tables")
CONSERVATIVE_SYNTH = os.path.join(
    PROJECT_ROOT, "results", "conservative_smote", "final_synthetic_samples.csv"
)

SEED = 42
FEATURE_ORDER = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
MI_TOP10 = ["V17", "V14", "V12", "V10", "V11", "V16", "V4", "V3", "V9", "V18"]
MI_TOP20 = MI_TOP10 + ["V7", "V2", "V21", "V5", "V27", "V6", "V1", "V8", "Time", "V28"]

RF_PARAMS = dict(n_estimators=100, random_state=SEED, n_jobs=-1)
LGB_PARAMS = dict(
    n_estimators=500,
    learning_rate=0.05,
    num_leaves=31,
    min_child_samples=20,
    subsample=0.9,
    subsample_freq=1,
    colsample_bytree=0.9,
    random_state=SEED,
    n_jobs=-1,
    deterministic=True,
    force_col_wise=True,
    verbose=-1,
)

# 粗阈值网格（用于对照表）
COARSE_GRID = [0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99]
# 细网格（用于找最优 F1）
FINE_GRID = np.concatenate([np.arange(0.01, 1.0, 0.01), [0.995, 0.999]])


# ---------------------------------------------------------------
# 配置定义
# ---------------------------------------------------------------
def build_model(family: str, class_weight: str | None):
    if family == "RandomForest":
        from sklearn.ensemble import RandomForestClassifier
        kw = dict(RF_PARAMS)
        if class_weight == "balanced":
            kw["class_weight"] = "balanced"
        return RandomForestClassifier(**kw)
    if family == "LightGBM":
        from lightgbm import LGBMClassifier
        kw = dict(LGB_PARAMS)
        if class_weight == "balanced":
            kw["class_weight"] = "balanced"
        return LGBMClassifier(**kw)
    raise ValueError(family)


def load_full() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    X_train = pd.read_csv(os.path.join(DATA_DIR, "X_train.csv"))
    y_train = pd.read_csv(os.path.join(DATA_DIR, "y_train.csv"))["Class"].astype(int)
    X_valid = pd.read_csv(os.path.join(DATA_DIR, "X_valid.csv"))
    y_valid = pd.read_csv(os.path.join(DATA_DIR, "y_valid.csv"))["Class"].astype(int)
    return X_train, y_train, X_valid, y_valid


def conservative_augmented(X_train: pd.DataFrame, y_train: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    syn = pd.read_csv(CONSERVATIVE_SYNTH)
    X = pd.concat([X_train, syn], ignore_index=True)
    y = pd.concat([y_train.reset_index(drop=True), pd.Series([1] * len(syn))], ignore_index=True)
    return X, y


def select_features(X: pd.DataFrame, feats: list[str] | None) -> pd.DataFrame:
    if feats is None:
        return X
    return X.loc[:, feats]


# 每个配置：key, family, features, sampling, class_weight, source(CSV 或 None)
CONFIGS = [
    # —— 全特征（已保存概率）——
    dict(key="rf_none_full30", family="RandomForest", features=None,
         sampling="none", class_weight=None, csv="rf_none_valid_predictions.csv"),
    dict(key="rf_borderline_full30", family="RandomForest", features=None,
         sampling="borderline", class_weight=None,
         csv="randomforest_borderline_smote_valid_predictions.csv"),
    dict(key="lgbm_balanced_full30", family="LightGBM", features=None,
         sampling="none", class_weight="balanced", csv="lgbm_balanced_valid_predictions.csv"),
    dict(key="lgbm_conservative_full30", family="LightGBM", features=None,
         sampling="conservative", class_weight=None,
         csv="lightgbm_conservative_smote_valid_predictions.csv"),
    # —— 特征子集（需补齐训练）——
    dict(key="rf_none_top20", family="RandomForest", features=MI_TOP20,
         sampling="none", class_weight=None, csv=None),
    dict(key="rf_none_top10", family="RandomForest", features=MI_TOP10,
         sampling="none", class_weight=None, csv=None),
    dict(key="lgbm_balanced_top20", family="LightGBM", features=MI_TOP20,
         sampling="none", class_weight="balanced", csv=None),
    dict(key="lgbm_conservative_top20", family="LightGBM", features=MI_TOP20,
         sampling="conservative", class_weight=None, csv=None),
]


def get_scores(cfg: dict, X_train, y_train, X_valid, y_valid) -> np.ndarray:
    """返回某配置在验证集上的欺诈概率 y_score。"""
    if cfg["csv"] is not None:
        df = pd.read_csv(os.path.join(TABLES_DIR, cfg["csv"]))
        return df["y_score"].to_numpy(dtype=float)

    # 训练集（含采样）
    if cfg["sampling"] == "conservative":
        X_tr, y_tr = conservative_augmented(X_train, y_train)
    else:
        X_tr, y_tr = X_train, y_train
    X_tr = select_features(X_tr, cfg["features"])
    X_va = select_features(X_valid, cfg["features"])

    model = build_model(cfg["family"], cfg["class_weight"])
    model.fit(X_tr, y_tr)
    y_score = model.predict_proba(X_va)[:, 1]
    save_validation_predictions(y_valid, y_score, 0.5, cfg["key"], TABLES_DIR)
    return y_score


def metrics_at(y_true: np.ndarray, y_score: np.ndarray, t: float) -> dict:
    y_pred = (y_score >= t).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    denom = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = float((tp * tn - fp * fn) / denom) if denom > 0 else np.nan
    return dict(threshold=t, TP=tp, FP=fp, FN=fn, TN=tn,
                Recall=recall, Precision=precision, F1=f1, MCC=mcc)


def main() -> int:
    os.makedirs(TABLES_DIR, exist_ok=True)
    X_train, y_train, X_valid, y_valid = load_full()
    y_true = y_valid.to_numpy(dtype=int)

    print("=" * 92)
    print("C·DAY6 阈值对照：比较候选模型、特征与阈值（验证集）")
    print("=" * 92)

    long_rows = []
    best_rows = []
    for cfg in CONFIGS:
        t0 = time.time()
        y_score = get_scores(cfg, X_train, y_train, X_valid, y_valid)
        sec = time.time() - t0
        print(f"[{cfg['key']:<28}] 得分就绪（{sec:.1f}s），正例得分范围 "
              f"{y_score[y_true == 1].min():.4f}~{y_score[y_true == 1].max():.4f}")

        # 细网格扫描，找各工作点
        fine = [metrics_at(y_true, y_score, t) for t in FINE_GRID]
        fdf = pd.DataFrame(fine)

        best_f1 = fdf.loc[fdf["F1"].idxmax()]
        best_mcc = fdf.loc[fdf["MCC"].idxmax()]
        # 召回 >= 0.80 且误报最少的点
        r80 = fdf[fdf["Recall"] >= 0.80]
        r80_minfp = r80.loc[r80["FP"].idxmin()] if len(r80) else None
        # 误报 <= 5 且召回最高的点
        fp5 = fdf[fdf["FP"] <= 5]
        fp5_maxr = fp5.loc[fp5["Recall"].idxmax()] if len(fp5) else None
        # 误报 <= 10 且召回最高的点
        fp10 = fdf[fdf["FP"] <= 10]
        fp10_maxr = fp10.loc[fp10["Recall"].idxmax()] if len(fp10) else None

        def row_of(point, tag):
            if point is None:
                return None
            r = dict(key=cfg["key"], family=cfg["family"],
                     sampling=cfg["sampling"], class_weight=cfg["class_weight"] or "",
                     features="full30" if cfg["features"] is None else f"top{len(cfg['features'])}",
                     operating_point=tag)
            r.update({k: point[k] for k in ["threshold", "TP", "FP", "FN", "Recall", "Precision", "F1", "MCC"]})
            return r

        best_rows.append(row_of(best_f1, "best_f1"))
        if r80_minfp is not None:
            best_rows.append(row_of(r80_minfp, "recall>=0.8_minFP"))
        if fp5_maxr is not None:
            best_rows.append(row_of(fp5_maxr, "FP<=5_maxRecall"))

        # 粗网格（对照表）
        for t in COARSE_GRID:
            m = metrics_at(y_true, y_score, t)
            r = dict(key=cfg["key"], family=cfg["family"],
                     sampling=cfg["sampling"], class_weight=cfg["class_weight"] or "",
                     features="full30" if cfg["features"] is None else f"top{len(cfg['features'])}")
            r.update(m)
            long_rows.append(r)

    long_df = pd.DataFrame(long_rows)
    long_df.to_csv(os.path.join(TABLES_DIR, "c6_threshold_comparison.csv"), index=False)

    best_df = pd.DataFrame(best_rows)
    best_df.to_csv(os.path.join(TABLES_DIR, "c6_best_operating_points.csv"), index=False)

    print("\n--- 各配置关键工作点 ---")
    show = best_df.copy()
    for c in ["Recall", "Precision", "F1", "MCC"]:
        show[c] = show[c].map(lambda v: f"{v:.4f}")
    print(show.to_string(index=False))
    print("\n已写出：")
    print("  results/tables/c6_threshold_comparison.csv")
    print("  results/tables/c6_best_operating_points.csv")
    print("=" * 92)
    return 0


if __name__ == "__main__":
    sys.exit(main())
