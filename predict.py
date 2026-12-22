"""Run local sentiment predictions and show the top contributing features.

Example:
    python predict.py "المكان ده مش حلو"
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.special import expit

from corpus import OUT, normalize


def load_model():
    """Load the saved model bundle (TF-IDF encoder, weights, bias, metadata)."""
    # Security note: joblib uses pickle internally, so only load trusted files.
    model_path = Path(__file__).resolve().parent / OUT / "sentiment.joblib"
    return joblib.load(model_path)


def predict(text, model, names=None, top=5):
    """Predict sentiment for one text and explain the decision using feature weights.

    How the explanation works:
    - For a linear model: score = sum(tfidf_i * weight_i) + bias.
    - Each feature's contribution is simply `tfidf_i * weight_i`.
    - Positive contribution pushes toward "positive"; negative pushes toward "negative".
    - If no Arabic characters remain or zero features match the vocabulary, we abstain
      and return label="unsupported" instead of guessing blindly.
    """
    clean = normalize(text)
    encoder = model["encoder"]
    x = encoder.transform([clean]).tocsr()

    if not clean or not x.nnz:
        return dict(
            text=text,
            normalized=clean,
            label="unsupported",
            score=None,
            positive_score=None,
            contributions=[],
        )

    score = float((x @ model["w"])[0] + model["b"])
    contributions = x.data * model["w"][x.indices]
    feature_names = encoder.get_feature_names_out() if names is None else names

    # Rank active features by absolute impact (largest push positive or negative).
    strongest_idx = np.argsort(-np.abs(contributions))[:top]
    top_features = [
        (str(feature_names[x.indices[i]]), float(contributions[i]))
        for i in strongest_idx
    ]

    # expit(score) turns the raw log-odds into a probability ONLY for Logistic Regression.
    positive_prob = float(expit(score)) if model["model"] == "LR" else None

    return dict(
        text=text,
        normalized=clean,
        label="positive" if score > 0 else "negative",
        score=score,
        positive_score=positive_prob,
        contributions=top_features,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("texts", nargs="*", help="One or more quoted Arabic texts")
    args = parser.parse_args()

    model = load_model()
    feature_names = model["encoder"].get_feature_names_out()
    inputs = args.texts or [input("Arabic text > ")]

    for raw_text in inputs:
        result = predict(raw_text, model, feature_names)
        print(json.dumps(result, ensure_ascii=False, indent=2))
