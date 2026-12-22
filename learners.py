"""Feature extraction (TF-IDF) and interpretable linear binary classifiers.

We compare three linear models on the same sparse TF-IDF representations:
1. Multinomial Naive Bayes (NB) - written explicitly using class log-odds.
2. Logistic Regression (LR)     - custom binary log-loss + L2 gradient solved with L-BFGS-B.
3. Linear SVM (SVM)             - scikit-learn LinearSVC.

Why linear models on TF-IDF?
- Fast on CPU (no GPU needed).
- Easy to interpret: every word/character n-gram has one weight showing whether it pushes
  the sentence toward positive (> 0) or negative (< 0).
- Strong baseline for short Arabic social-media text.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

from corpus import SEED


def vectorizer(kind):
    """Build a TF-IDF feature extractor for 'word', 'char', or 'both'.

    - Word n-grams (1, 2): captures single words ("حلو") and short phrases ("مش حلو").
    - Char n-grams (3, 5) with 'char_wb': stays inside word boundaries, so it handles
      Egyptian Arabic prefixes/suffixes (e.g., "ال-", "ب-", "-تش") and spelling variations.
    - sublinear_tf=True: uses 1 + log(tf) so a word repeated 10 times doesn't dominate 10x.
    - min_df: drops very rare typos/noise that appear in only 1-2 tweets.
    - lowercase=False: Arabic has no uppercase/lowercase distinction.
    """
    word_tfidf = TfidfVectorizer(
        token_pattern=r"(?u)\b\w+\b",
        ngram_range=(1, 2),
        lowercase=False,
        min_df=2,
        sublinear_tf=True,
    )
    char_tfidf = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        lowercase=False,
        min_df=3,
        sublinear_tf=True,
    )

    transformers = [
        (name, enc)
        for name, enc in [("word", word_tfidf), ("char", char_tfidf)]
        if kind in (name, "both")
    ]
    return FeatureUnion(transformers)


def logistic_loss(params, X, y, C):
    """Compute summed binary cross-entropy loss with L2 penalty and its exact gradient.

    Args:
        params: 1D array holding [weights (w), bias (b)].
        X: Sparse TF-IDF matrix of shape (n_samples, n_features).
        y: Binary targets (1.0 for positive, 0.0 for negative).
        C: Inverse L2 regularization strength (larger C = weaker penalty on w).

    Math notes:
    - np.logaddexp(0, z) computes log(1 + exp(z)) safely without overflow.
    - Only weights w are regularized; bias b is NOT penalized.
    - expit(z) is the sigmoid function P(y=1 | x) = 1 / (1 + exp(-z)).
    """
    weights = params[:-1]
    bias = params[-1]

    # Linear score: z = Xw + b
    scores = X @ weights + bias

    # Objective: sum(log(1 + e^z) - y*z) + ||w||^2 / (2C)
    loss = np.logaddexp(0.0, scores).sum() - y @ scores + (weights @ weights) / (2.0 * C)

    # Exact gradient with respect to w and b (verified by scipy check_grad in tests).
    residual = expit(scores) - y
    grad_w = X.T @ residual + weights / C
    grad_b = residual.sum()
    return loss, np.r_[grad_w, grad_b]


def fit_linear(X, labels, model, value):
    """Fit one linear classifier and return its weight vector (w) and bias (b).

    Args:
        X: Training TF-IDF sparse matrix.
        labels: String labels ("positive" or "negative").
        model: "NB", "LR", or "SVM".
        value: Hyperparameter (alpha smoothing for NB, or C for LR/SVM).
    """
    y = (np.asarray(labels) == "positive").astype(float)

    if model == "NB":
        # Multinomial Naive Bayes with add-alpha smoothing.
        # Writing it in log-odds form gives one linear weight per feature:
        #   score = x @ (log P(f|pos) - log P(f|neg)) + log(P(pos) / P(neg))
        class_feature_counts = np.stack([X.T @ (1 - y), X.T @ y]) + value
        log_probs = np.log(class_feature_counts / class_feature_counts.sum(axis=1, keepdims=True))
        weights = log_probs[1] - log_probs[0]
        bias = float(np.log(y.sum() / (len(y) - y.sum())))
        return weights, bias

    if model == "LR":
        # Solve convex L2-regularized Logistic Regression using L-BFGS-B.
        initial_params = np.zeros(X.shape[1] + 1)
        result = minimize(
            logistic_loss,
            initial_params,
            args=(X, y, value),
            method="L-BFGS-B",
            jac=True,  # logistic_loss returns (loss, gradient)
            options={"maxiter": 400, "ftol": 1e-9},
        )
        if not result.success:
            raise RuntimeError(result.message)
        return result.x[:-1], float(result.x[-1])

    if model == "SVM":
        # Maximum-margin linear classifier (squared hinge loss via scikit-learn).
        svm = LinearSVC(C=value, dual=True, random_state=SEED, max_iter=6000)
        svm.fit(X, y)
        return svm.coef_[0], float(svm.intercept_[0])

    raise ValueError(f"Unknown model type: {model}")


def score_labels(scores):
    """Convert raw signed decision scores into class labels (threshold at 0)."""
    return np.where(scores > 0, "positive", "negative")
