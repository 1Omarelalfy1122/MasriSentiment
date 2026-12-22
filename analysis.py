"""Regenerate the report figures and demo classroom examples from saved outputs.

Run from the project root:
    python analysis.py
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from corpus import OUT
from predict import load_model, predict

# Carefully chosen classroom sentences that show strengths AND real limitations:
# - negation contrast: "المكان ده حلو" vs "المكان ده مش حلو"
# - real failure on negation: "أنا مش مبسوط"
# - sarcasm: "يا سلام على الخدمة استنيت ساعتين"
# - neutral sentence forced into binary: "الطلب وصل الساعة خمسة"
# - unsupported non-Arabic text: "hello 123"
EXAMPLES = [
    "المكان ده حلو",
    "المكان ده مش حلو",
    "أنا مبسوط أوي النهارده",
    "الأكل وحش جدا",
    "يا سلام على الخدمة استنيت ساعتين",
    "أنا مش مبسوط",
    "الطلب وصل الساعة خمسة",
    "hello 123",
]


def examples(model):
    """Run prediction + feature breakdown on EXAMPLES and save outputs/examples.json."""
    feature_names = model["encoder"].get_feature_names_out()
    rows = [predict(sentence, model, feature_names) for sentence in EXAMPLES]
    (OUT / "examples.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return pd.DataFrame(rows)[["text", "normalized", "label", "positive_score"]]


def figures():
    """Generate outputs/validation.png and outputs/test.png from saved CSV/JSON results."""
    plt.rcParams.update(
        {
            "font.size": 11,
            "font.family": "DejaVu Sans",
            "text.color": "#122C43",
            "axes.labelcolor": "#122C43",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "xtick.color": "#3B5267",
            "ytick.color": "#3B5267",
        }
    )

    counts = pd.read_csv(OUT / "class_counts.csv", index_col=0)
    validation = pd.read_csv(OUT / "validation.csv")
    test_preds = pd.read_csv(OUT / "test_predictions.csv")
    info = json.loads((OUT / "metrics.json").read_text())

    # --- Figure 1: Partition sizes + Validation Macro-F1 heatmap ---
    fig, (ax_counts, ax_heatmap) = plt.subplots(1, 2, figsize=(11.5, 3.7), layout="constrained")

    counts.rename(columns=str.title).plot.barh(
        ax=ax_counts, color=["#21466B", "#129486"], width=0.72
    )
    ax_counts.set_ylabel("")
    ax_counts.set_title("Tweets per partition", loc="left", weight="bold")
    ax_counts.set_xlim(0, 17500)
    for bars in ax_counts.containers:
        labels = [f"{v:,.0f}" for v in bars.datavalues]
        ax_counts.bar_label(bars, labels=labels, padding=4, fontsize=10)
    ax_counts.legend(loc="lower right", frameon=False, fontsize=9)
    ax_counts.invert_yaxis()

    # Best macro-F1 for each (model, feature representation) group
    pivot = validation[validation["model"].ne("majority")].pivot_table(
        values="macro_f1", index="model", columns="features", aggfunc="max"
    )
    pivot = pivot.loc[["NB", "LR", "SVM"], ["word", "char", "both"]]
    ax_heatmap.set_title("Best validation macro-F1 in each group", loc="left", weight="bold")
    ax_heatmap.imshow(pivot, cmap="GnBu", vmin=0.78, vmax=0.845, aspect="auto")
    for (row_idx, col_idx), value in np.ndenumerate(pivot.values):
        text_color = "white" if value >= 0.82 else "#0C3146"
        ax_heatmap.text(
            col_idx, row_idx, f"{value:.4f}",
            ha="center", va="center", color=text_color, weight="bold",
        )
    ax_heatmap.set_xticks(range(3), ["Words", "Characters", "Both"])
    ax_heatmap.set_yticks(range(3), ["Naive Bayes", "Logistic", "Linear SVM"])

    fig.savefig(OUT / "validation.png", dpi=180, facecolor="white")
    plt.close(fig)

    # --- Figure 2: Held-out Test Confusion Matrix + ROC Curve ---
    fig, (ax_cm, ax_roc) = plt.subplots(
        1, 2, figsize=(10, 3.6), layout="constrained", gridspec_kw={"wspace": 0.08}
    )

    cm = np.array(info["test"]["matrix"])
    ax_cm.imshow(cm, cmap="Blues", vmin=0, vmax=3000, aspect="auto")
    ax_cm.set_title("Held-out confusion matrix", loc="left", weight="bold")
    for (row_idx, col_idx), value in np.ndenumerate(cm):
        text_color = "white" if row_idx == col_idx else "#122C43"
        ax_cm.text(
            col_idx, row_idx, f"{value:,}",
            ha="center", va="center", weight="bold", size=16, color=text_color,
        )
    ax_cm.set_xlabel("Predicted class")
    ax_cm.set_ylabel("True class")
    ax_cm.set_xticks([0, 1], ["Negative", "Positive"])
    ax_cm.set_yticks([0, 1], ["Negative", "Positive"])

    is_positive = test_preds["label"].eq("positive")
    fpr, tpr, _ = roc_curve(is_positive, test_preds["score"])
    auc_score = roc_auc_score(is_positive, test_preds["score"])
    ax_roc.plot(fpr, tpr, lw=2.6, color="#008577")
    ax_roc.plot([0, 1], [0, 1], ls="--", color="#7A8F9E")
    ax_roc.set(
        xlim=(0, 1),
        ylim=(0, 1.02),
        xlabel="False positive rate",
        ylabel="True positive rate",
    )
    ax_roc.set_title(f"ROC curve   AUC = {auc_score:.4f}", loc="left", weight="bold")
    ax_roc.grid(axis="both", alpha=0.15)

    fig.savefig(OUT / "test.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    figures()
    print(examples(load_model()).to_string(index=False))
