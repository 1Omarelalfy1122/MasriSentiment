"""Interpretable binary models. The NB rule and logistic loss are written explicitly."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC
from corpus import SEED

def vectorizer(kind):
    word = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", ngram_range=(1,2),
                           lowercase=False, min_df=2, sublinear_tf=True)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3,5),
                           lowercase=False, min_df=3, sublinear_tf=True)
    return FeatureUnion([(k,v) for k,v in [("word",word),("char",char)]
                         if kind in (k, "both")])

def logistic_loss(params, X, y, C):
    """Summed binary log loss with an L2 penalty on weights only."""
    w, b = params[:-1], params[-1]
    z = X @ w + b
    loss = np.logaddexp(0., z).sum() - y @ z + (w @ w)/(2*C)
    residual = expit(z) - y
    grad = np.r_[X.T @ residual + w/C, residual.sum()]
    return loss, grad

def fit_linear(X, labels, model, value):
    y = (np.asarray(labels) == "positive").astype(float)
    if model == "NB":
        # Add-alpha smoothing. Class log odds give one weight per feature.
        counts = np.stack([X.T @ (1-y), X.T @ y]) + value
        logp = np.log(counts / counts.sum(axis=1, keepdims=True))
        return logp[1]-logp[0], float(np.log(y.sum()/(len(y)-y.sum())))
    if model == "LR":
        fit = minimize(logistic_loss, np.zeros(X.shape[1]+1), args=(X,y,value),
                       method="L-BFGS-B", jac=True, options={"maxiter":400, "ftol":1e-9})
        if not fit.success:
            raise RuntimeError(fit.message)
        return fit.x[:-1], float(fit.x[-1])
    if model == "SVM":
        svm = LinearSVC(C=value, dual=True, random_state=SEED, max_iter=6000)
        svm.fit(X, y)
        return svm.coef_[0], float(svm.intercept_[0])
    raise ValueError(model)

def score_labels(scores):
    return np.where(scores > 0, "positive", "negative")
