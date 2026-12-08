"""Generate evaluation charts in reports/ from models/multi_commodity_metrics.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
METRICS_PATH = BASE_DIR / "models" / "multi_commodity_metrics.json"
REPORTS_DIR = BASE_DIR / "reports"


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    commodities = list(metrics.keys())
    lgbm_mae = [metrics[c]["one_step_test_metrics"]["lgbm_mae"] for c in commodities]
    naive_mae = [metrics[c]["one_step_test_metrics"]["naive_mae"] for c in commodities]
    lgbm_mape = [metrics[c]["one_step_test_metrics"]["lgbm_mape_pct"] for c in commodities]
    passed = [metrics[c]["beats_naive_1step_mae"] for c in commodities]

    x = np.arange(len(commodities))
    width = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    bars1 = ax1.bar(x - width / 2, lgbm_mae, width, label="LightGBM MAE", color="#218c4b")
    bars2 = ax1.bar(x + width / 2, naive_mae, width, label="Naive Baseline MAE", color="#9bb5a3")
    ax1.set_title("Out-of-Time Test MAE (2025–2026): LightGBM vs Naive", fontweight="bold")
    ax1.set_ylabel("MAE (Rs / Quintal)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(
        [f"{c}\n({'ML' if p else 'Demo'})" for c, p in zip(commodities, passed)],
        fontsize=9,
    )
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)

    for b in bars1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 2, f"{b.get_height():.0f}", ha="center", fontsize=8)
    for b in bars2:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 2, f"{b.get_height():.0f}", ha="center", fontsize=8)

    colors = ["#218c4b" if p else "#d9822b" for p in passed]
    bars3 = ax2.bar(x, lgbm_mape, color=colors)
    ax2.set_title("LightGBM Test MAPE (%) — Green: Validated, Amber: Demo Fallback", fontweight="bold")
    ax2.set_ylabel("MAPE (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(commodities, rotation=20, fontsize=9)
    ax2.grid(axis="y", alpha=0.3)
    for b in bars3:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.15, f"{b.get_height():.2f}%", ha="center", fontsize=8)

    plt.tight_layout()
    eval_path = REPORTS_DIR / "model_evaluation_comparison.png"
    plt.savefig(eval_path, dpi=160)
    plt.close(fig)

    # Feature importance chart across validated models
    validated = [c for c in commodities if metrics[c]["beats_naive_1step_mae"]]
    feat_names = list(metrics[validated[0]]["feature_importance"].keys())
    norm_imps = np.zeros(len(feat_names))
    for c in validated:
        vals = np.array([metrics[c]["feature_importance"][f] for f in feat_names], dtype=float)
        norm_imps += vals / max(vals.sum(), 1.0)
    norm_imps = (norm_imps / len(validated)) * 100.0

    order = np.argsort(norm_imps)
    fig2, ax = plt.subplots(figsize=(9, 6))
    ax.barh([feat_names[i] for i in order], norm_imps[order], color="#176b38")
    ax.set_title("Average Feature Importance (%) Across 5 Validated LightGBM Models", fontweight="bold")
    ax.set_xlabel("Relative Importance (%)")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    imp_path = REPORTS_DIR / "feature_importance_summary.png"
    plt.savefig(imp_path, dpi=160)
    plt.close(fig2)

    print(f"Saved: {eval_path}")
    print(f"Saved: {imp_path}")


if __name__ == "__main__":
    main()
