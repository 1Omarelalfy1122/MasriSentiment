"""Main training, model selection, evaluation, and export pipeline.

Run from the project root:
    python train.py

Pipeline stages:
1. Load & clean the 40k Egyptian tweets dataset (corpus.primary).
2. Split into stratified 70% train / 15% validation / 15% test (corpus.partition).
3. Tune 27 model configs (3 feature types x 3 models x 3 hyperparameters) + majority baseline
   using ONLY train -> validation. Test rows are never touched during selection.
4. Pick the winner by validation macro-F1 (ties keep stable order).
5. Refit a fresh vectorizer + model on combined (train + validation).
6. Evaluate once on the held-out test set (with Wilson 95% CI and negation slice analysis).
7. Evaluate once on the external ArSarcasm-v2 ("egypt", POS/NEG) transfer set
   (with sarcasm slice analysis).
8. Save model, CSV audits, top weighted features, and metrics.json into outputs/.
"""

import json
import platform

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from threadpoolctl import threadpool_limits

from corpus import NEGATORS, OUT, SEED, external, partition, primary
from learners import fit_linear, score_labels, vectorizer

ORDER = ["negative", "positive"]

# Hyperparameter grid:
# - NB: alpha (add-alpha smoothing)
# - LR / SVM: C (inverse L2 regularization strength)
GRID = {
    "NB": [0.1, 0.5, 1.0],
    "LR": [0.5, 2.0, 8.0],
    "SVM": [0.1, 0.5, 2.0],
}


def metrics(y, p):
    """Compute standard binary classification metrics and confusion matrix."""
    return dict(
        n=len(y),
        accuracy=accuracy_score(y, p),
        macro_f1=f1_score(y, p, labels=ORDER, average="macro", zero_division=0),
        balanced_accuracy=balanced_accuracy_score(y, p),
        matrix=confusion_matrix(y, p, labels=ORDER).tolist(),
        by_class=classification_report(y, p, labels=ORDER, zero_division=0, output_dict=True),
    )


def tune(train, dev):
    """Evaluate the majority baseline and all 27 (features, model, hyperparameter) configs.

    Crucial anti-leakage rule:
    - Each TF-IDF vectorizer is fit ONLY on `train.text`, then used to transform `dev.text`.
    - `test` is not passed into this function at all.
    """
    majority_label = train["label"].mode()[0]
    rows = []

    def record(feature_kind, model_name, param_value, predicted):
        rows.append(
            dict(
                features=feature_kind,
                model=model_name,
                value=param_value,
                accuracy=accuracy_score(dev["label"], predicted),
                macro_f1=f1_score(dev["label"], predicted, average="macro"),
            )
        )

    # Always compare against a naive majority-class baseline.
    record("none", "majority", 0.0, np.repeat(majority_label, len(dev)))

    for feature_kind in ["word", "char", "both"]:
        encoder = vectorizer(feature_kind)
        X_train = encoder.fit_transform(train["text"])
        X_dev = encoder.transform(dev["text"])
        print("Training", feature_kind, X_train.shape, flush=True)

        for model_name, param_grid in GRID.items():
            for param_value in param_grid:
                weights, bias = fit_linear(X_train, train["label"], model_name, param_value)
                predicted = score_labels(X_dev @ weights + bias)
                record(feature_kind, model_name, param_value, predicted)

    results = pd.DataFrame(rows).sort_values("macro_f1", ascending=False, kind="stable")
    return results.reset_index(drop=True)


def refit(dev_pool, best):
    """Refit a fresh TF-IDF vectorizer and model on combined train + validation data."""
    encoder = vectorizer(best["features"])
    X_pool = encoder.fit_transform(dev_pool["text"])
    weights, bias = fit_linear(X_pool, dev_pool["label"], best["model"], float(best["value"]))
    return dict(
        encoder=encoder,
        w=weights,
        b=bias,
        model=best["model"],
        parameter=float(best["value"]),
        features=best["features"],
    )


def evaluate(model, frame):
    """Run a fitted model on an evaluation DataFrame and return predictions + metrics."""
    X = model["encoder"].transform(frame["text"])
    scores = X @ model["w"] + model["b"]

    predictions = frame.copy()
    predictions["score"] = scores
    predictions["predicted"] = score_labels(scores)
    predictions["correct"] = predictions["label"].eq(predictions["predicted"])
    # Flag rows where zero vocabulary features matched (out-of-vocabulary inputs).
    predictions["no_features"] = X.getnnz(axis=1) == 0

    result = metrics(frame["label"], predictions["predicted"])
    result["auc"] = roc_auc_score(frame["label"].eq("positive"), scores)
    result["no_features"] = int(predictions["no_features"].sum())
    return predictions, result


def wilson(k, n, z=1.95996398454):
    """Compute the Wilson 95% confidence interval for accuracy (k correct out of n)."""
    p_hat = k / n
    denom = 1 + z * z / n
    center = (p_hat + z * z / (2 * n)) / denom
    radius = z * np.sqrt(p_hat * (1 - p_hat) / n + z * z / (4 * n * n)) / denom
    return [center - radius, center + radius]


def breakdown(frame, flag):
    """Compute metrics separately for each value of a boolean slice column (e.g., negator)."""
    return {
        str(value): metrics(part["label"], part["predicted"])
        for value, part in frame.groupby(flag)
    }


def study():
    """Execute the full experiment and save all outputs to outputs/."""
    OUT.mkdir(exist_ok=True)

    # 1. Load & clean primary corpus
    df, audit = primary()
    parts = partition(df)
    train, dev, test = [parts[split] for split in ("train", "validation", "test")]

    # Save dataset partition audits so reviewers can trace every row back to Excel.
    split_table = pd.DataFrame({k: v["label"].value_counts() for k, v in parts.items()}).T
    print(audit, split_table, sep="\n")
    split_table.to_csv(OUT / "class_counts.csv", index_label="partition")

    split_rows = pd.concat(
        [part[["row", "label"]].assign(partition=split_name) for split_name, part in parts.items()]
    ).sort_values("row")
    split_rows.to_csv(OUT / "split_rows.csv", index=False)

    # 2. Validation tuning (27 configs + majority baseline)
    results = tune(train, dev)
    results.to_csv(OUT / "validation.csv", index=False)
    best = results[results["model"].ne("majority")].iloc[0]
    print(results.to_string(index=False), flush=True)

    # 3. Refit winner on train + validation and save model bundle
    pool = pd.concat([train, dev])
    model = refit(pool, best)
    joblib.dump(model, OUT / "sentiment.joblib", compress=3)

    # 4. Held-out test evaluation (+ negation slice analysis)
    test_rows, test_result = evaluate(model, test)
    test_rows["negator"] = test_rows["text"].map(lambda t: bool(set(t.split()) & NEGATORS))
    test_cols = ["row", "text", "label", "predicted", "score", "correct", "negator", "no_features"]
    test_rows[test_cols].to_csv(OUT / "test_predictions.csv", index=False, encoding="utf-8-sig")

    test_result["accuracy_wilson95"] = wilson(int(test_rows["correct"].sum()), len(test_rows))
    test_result["negator_slices"] = breakdown(test_rows, "negator")

    # 5. External ArSarcasm-v2 transfer evaluation (+ sarcasm slice analysis)
    ext, audit_ext = external(set(df["key"]))
    ext_rows, ext_result = evaluate(model, ext)
    ext_cols = ["source", "row", "label", "predicted", "score", "correct", "sarcasm", "no_features"]
    ext_rows[ext_cols].to_csv(OUT / "external_predictions.csv", index=False)
    ext_result["sarcasm_slices"] = breakdown(ext_rows, "sarcasm")

    # Compare both evaluation sets against the majority class rule from train+val.
    majority_label = pool["label"].mode()[0]
    for source_name, frame, stats in [("Test", test, test_result), ("External", ext, ext_result)]:
        stats["majority"] = metrics(frame["label"], np.repeat(majority_label, len(frame)))
        print(source_name, {k: stats[k] for k in ("n", "accuracy", "macro_f1", "auc", "matrix")})

    # 6. Export top 30 most negative and top 30 most positive learned features
    vocab_sizes = {name: len(enc.vocabulary_) for name, enc in model["encoder"].transformer_list}
    feature_names = model["encoder"].get_feature_names_out()
    sorted_idx = np.argsort(model["w"])
    top_ids = np.r_[sorted_idx[:30], sorted_idx[:-31:-1]]
    pd.DataFrame({"feature": feature_names[top_ids], "weight": model["w"][top_ids]}).to_csv(
        OUT / "top_features.csv", index=False, encoding="utf-8-sig"
    )

    # 7. Save full structured report + package versions for reproducibility
    report = dict(
        seed=SEED,
        source_audit=audit,
        splits=split_table.to_dict("index"),
        validation_winner=best.to_dict(),
        vocabulary=vocab_sizes,
        test=test_result,
        external_audit=audit_ext,
        external=ext_result,
        versions={
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
        },
    )
    (OUT / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    return report


if __name__ == "__main__":
    # Limit BLAS thread pools to 1 for deterministic floating-point results.
    with threadpool_limits(limits=1):
        study()
