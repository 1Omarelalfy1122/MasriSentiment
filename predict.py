"""Local predictions and a decomposition of the signed decision score."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
from scipy.special import expit
from corpus import normalize, OUT

def load_model():
    # joblib uses pickle internally. Load only the bundled file or one you trained.
    return joblib.load(Path(__file__).resolve().parent / OUT / "sentiment.joblib")

def predict(text, model, names=None, top=5):
    clean = normalize(text)
    vec = model["encoder"]
    x = vec.transform([clean]).tocsr()
    if not clean or not x.nnz:
        return dict(text=text, normalized=clean, label="unsupported", score=None,
                    positive_score=None, contributions=[])
    score = float((x @ model["w"])[0]+model["b"])
    weights = x.data * model["w"][x.indices]
    names = vec.get_feature_names_out() if names is None else names
    strongest = np.argsort(-np.abs(weights))[:top]
    return dict(text=text,normalized=clean,label="positive" if score>0 else "negative",
                score=score, positive_score=float(expit(score)) if model["model"]=="LR" else None,
                contributions=[(str(names[x.indices[i]]),float(weights[i])) for i in strongest])

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("texts",nargs="*",help="One or more quoted Arabic texts")
    args = parser.parse_args()
    m = load_model()
    features = m["encoder"].get_feature_names_out()
    for raw in args.texts or [input("Arabic text > ")]:
        print(json.dumps(predict(raw,m,features),ensure_ascii=False,indent=2))
