"""Run from the project folder with python train.py. No GPU or API needed."""
import json
import platform
import joblib, sklearn, scipy
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
                             classification_report, roc_auc_score, balanced_accuracy_score)
from corpus import OUT, SEED, NEGATORS, primary, external, partition, normalize
from learners import vectorizer, fit_linear, score_labels

ORDER = ["negative", "positive"]
GRID = {"NB":[.1,.5,1.], "LR":[.5,2.,8.], "SVM":[.1,.5,2.]}

def metrics(y,p):
    return dict(n=len(y), accuracy=accuracy_score(y,p),
                macro_f1=f1_score(y,p,labels=ORDER,average="macro",zero_division=0),
                balanced_accuracy=balanced_accuracy_score(y,p),
                matrix=confusion_matrix(y,p,labels=ORDER).tolist(),
                by_class=classification_report(y,p,labels=ORDER,zero_division=0,output_dict=True))

def tune(train, dev):
    # All candidates share the same validation rows. No test rows enter here.
    majority = train.label.mode()[0]
    rows = []
    def add(kind,name,value,p):
        rows.append(dict(features=kind,model=name,value=value,
                         accuracy=accuracy_score(dev.label,p),
                         macro_f1=f1_score(dev.label,p,average="macro")))
    add("none","majority",0.,np.repeat(majority,len(dev)))
    for kind in ["word","char","both"]:
        encoder = vectorizer(kind)
        X = encoder.fit_transform(train.text)
        D = encoder.transform(dev.text)
        print("Training", kind, X.shape, flush=True)
        for name,grid in GRID.items():
            for value in grid:
                w,b = fit_linear(X,train.label,name,value)
                add(kind,name,value,score_labels(D @ w + b))
    results = pd.DataFrame(rows).sort_values("macro_f1",ascending=False,kind="stable")
    return results.reset_index(drop=True)

def refit(dev_pool, best):
    v = vectorizer(best.features)
    X = v.fit_transform(dev_pool.text)
    w,b = fit_linear(X,dev_pool.label,best.model,float(best.value))
    return dict(encoder=v, w=w, b=b, model=best.model, parameter=float(best.value),
                features=best.features)

def evaluate(model, frame):
    X = model["encoder"].transform(frame.text)
    score = X @ model["w"] + model["b"]
    predictions = frame.copy()
    predictions["score"] = score
    predictions["predicted"] = score_labels(score)
    predictions["correct"] = predictions.label.eq(predictions.predicted)
    predictions["no_features"] = X.getnnz(axis=1)==0
    result = metrics(frame.label,predictions.predicted)
    result["auc"] = roc_auc_score(frame.label.eq("positive"), score)
    result["no_features"] = int(predictions.no_features.sum())
    return predictions, result

def wilson(k,n,z=1.95996398454):
    p = k/n
    mid = (p+z*z/(2*n))/(1+z*z/n)
    radius = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/(1+z*z/n)
    return [mid-radius,mid+radius]

def breakdown(frame, flag):
    return {str(value):metrics(part.label,part.predicted) for value,part in frame.groupby(flag)}

def study():
    OUT.mkdir(exist_ok=True)
    df,audit = primary()
    parts = partition(df)
    train,dev,test = [parts[s] for s in ("train","validation","test")]
    split_table = pd.DataFrame({k:v.label.value_counts() for k,v in parts.items()}).T
    print(audit, split_table, sep="\n")
    split_table.to_csv(OUT/"class_counts.csv",index_label="partition")
    pd.concat([v[["row","label"]].assign(partition=k) for k,v in parts.items()]).sort_values(
        "row").to_csv(OUT/"split_rows.csv",index=False)
    results = tune(train,dev)
    results.to_csv(OUT/"validation.csv",index=False)
    best = results[results.model.ne("majority")].iloc[0]
    print(results.to_string(index=False),flush=True)
    pool = pd.concat([train,dev])
    model = refit(pool, best)
    joblib.dump(model, OUT/"sentiment.joblib", compress=3)
    test_rows,test_result = evaluate(model,test)
    test_rows["negator"] = test_rows.text.map(lambda t: bool(set(t.split()) & NEGATORS))
    test_rows[["row","text","label","predicted","score","correct","negator","no_features"]].to_csv(
        OUT/"test_predictions.csv",index=False,encoding="utf-8-sig")
    test_result["accuracy_wilson95"] = wilson(int(test_rows.correct.sum()),len(test_rows))
    test_result["negator_slices"] = breakdown(test_rows,"negator")
    ext, audit_ext = external(set(df.key))
    ext_rows,ext_result = evaluate(model,ext)
    ext_rows[["source","row","label","predicted","score","correct","sarcasm","no_features"]].to_csv(
        OUT/"external_predictions.csv",index=False)
    ext_result["sarcasm_slices"] = breakdown(ext_rows,"sarcasm")
    for source,frame,stats in [("Test",test,test_result),("External",ext,ext_result)]:
        stats["majority"] = metrics(frame.label,np.repeat(pool.label.mode()[0],len(frame)))
        print(source,{k:stats[k] for k in ("n","accuracy","macro_f1","auc","matrix")})
    vocab = {name:len(v.vocabulary_) for name,v in model["encoder"].transformer_list}
    features = model["encoder"].get_feature_names_out()
    order = np.argsort(model["w"])
    ids = np.r_[order[:30],order[:-31:-1]]
    pd.DataFrame({"feature":features[ids],"weight":model["w"][ids]}).to_csv(
        OUT/"top_features.csv",index=False,encoding="utf-8-sig")
    report = dict(seed=SEED, source_audit=audit, splits=split_table.to_dict("index"),
                  validation_winner=best.to_dict(), vocabulary=vocab, test=test_result,
                  external_audit=audit_ext, external=ext_result,
                  versions={"python":platform.python_version(),"sklearn":sklearn.__version__,
                            "numpy":np.__version__,"scipy":scipy.__version__,"pandas":pd.__version__})
    (OUT/"metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),encoding="utf8")
    return report

if __name__ == "__main__":
    with threadpool_limits(limits=1):
        study()
