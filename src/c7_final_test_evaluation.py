# -*- coding: utf-8 -*-
"""C·DAY7 最终测试集评价（一次性）。

冻结 DAY6 确定的最终方案，**仅在测试集上评价一次**：

    模型   : RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)，无类别权重
    特征   : MI Top-10 = V17,V14,V12,V10,V11,V16,V4,V3,V9,V18
    采样   : 无（不重采样）
    阈值   : 0.41（DAY6 在验证集上确定，测试集不再调整）
    评价   : src/evaluation.py 统一口径（AP、Recall、Precision、F1、MCC、FP、FN + TP/TN）

训练只使用训练集；测试集仅用于这一次最终评价。
输出：
    results/tables/c7_final_test_metrics.csv
    results/tables/rf_top10_test_predictions.csv
"""
from __future__ import annotations

import os
import sys
import time

import pandas as pd

SCRIPT_PATH = os.path.abspath(__file__)
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_PATH))
SRC_DIR = os.path.dirname(SCRIPT_PATH)
sys.path.insert(0, SRC_DIR)

from evaluation import evaluate  # noqa: E402

DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
TABLES_DIR = os.path.join(PROJECT_ROOT, "results", "tables")

SEED = 42
THRESHOLD = 0.41  # 冻结阈值（DAY6 验证集最优 F1）
FEATURE_ORDER = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
MI_TOP10 = ["V17", "V14", "V12", "V10", "V11", "V16", "V4", "V3", "V9", "V18"]

OUT_METRICS = os.path.join(TABLES_DIR, "c7_final_test_metrics.csv")
OUT_PREDS = os.path.join(TABLES_DIR, "rf_top10_test_predictions.csv")


def main() -> int:
    os.makedirs(TABLES_DIR, exist_ok=True)

    X_train = pd.read_csv(os.path.join(DATA_DIR, "X_train.csv"))
    y_train = pd.read_csv(os.path.join(DATA_DIR, "y_train.csv"))["Class"].astype(int)
    X_test = pd.read_csv(os.path.join(DATA_DIR, "X_test.csv"))
    y_test = pd.read_csv(os.path.join(DATA_DIR, "y_test.csv"))["Class"].astype(int)

    # 校验
    assert list(X_train.columns) == FEATURE_ORDER, "训练集列序与冻结口径不一致"
    assert list(X_test.columns) == FEATURE_ORDER, "测试集列序与冻结口径不一致"
    assert len(X_train) == len(y_train) and len(X_test) == len(y_test)
    assert set(MI_TOP10) <= set(FEATURE_ORDER)
    assert "Class" not in X_train.columns and "Class" not in X_test.columns

    print("=" * 80)
    print("C·DAY7 最终测试集评价（一次性，配置已冻结）")
    print("=" * 80)
    print(f"训练集 {X_train.shape[0]:,} 行（欺诈 {int(y_train.sum())}）；"
          f"测试集 {X_test.shape[0]:,} 行（欺诈 {int(y_test.sum())}）")
    print(f"特征：MI Top-10（{len(MI_TOP10)} 个）")
    print(f"阈值：{THRESHOLD}（冻结）\n")

    # 训练（只在训练集）
    from sklearn.ensemble import RandomForestClassifier
    model = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1)
    t0 = time.time()
    model.fit(X_train[MI_TOP10], y_train)
    fit_seconds = time.time() - t0
    print(f"训练完成（{fit_seconds:.1f}s）")

    # 测试集预测概率（只评一次）
    y_score = model.predict_proba(X_test[MI_TOP10])[:, 1]

    # 统一评价
    metrics = evaluate(y_test, y_score, threshold=THRESHOLD, model="RF Top-10 最终方案")
    metrics["features"] = "MI Top-10"
    metrics["sampling"] = "none"
    metrics["fit_seconds"] = round(fit_seconds, 1)

    df = pd.DataFrame([metrics])
    df.to_csv(OUT_METRICS, index=False)

    # 保存测试集预测
    y_pred = (y_score >= THRESHOLD).astype(int)
    pd.DataFrame({
        "y_true": y_test.to_numpy(int),
        "y_score": y_score,
        "y_pred": y_pred,
        "threshold": THRESHOLD,
    }).to_csv(OUT_PREDS, index=False)

    print("\n--- 最终测试集指标（threshold=0.41）---")
    for k in ["AP", "Recall", "Precision", "F1", "MCC", "ROC_AUC"]:
        print(f"{k:<12}: {metrics[k]:.4f}")
    print(f"TP          : {metrics['TP']}")
    print(f"FP（误报）  : {metrics['FP']}")
    print(f"FN（漏报）  : {metrics['FN']}")
    print(f"TN          : {metrics['TN']}")
    print(f"n_fraud     : {metrics['n_fraud']}")

    print("\n已写出：")
    print(f"  {os.path.relpath(OUT_METRICS, PROJECT_ROOT)}")
    print(f"  {os.path.relpath(OUT_PREDS, PROJECT_ROOT)}")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    sys.exit(main())
