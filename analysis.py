"""Recreate the figures and sample predictions used in the discussion."""
import json
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
import pandas as pd
import numpy as np
from corpus import OUT
from predict import predict, load_model

EXAMPLES = ["المكان ده حلو","المكان ده مش حلو","أنا مبسوط أوي النهارده","الأكل وحش جدا",
            "يا سلام على الخدمة استنيت ساعتين","أنا مش مبسوط","الطلب وصل الساعة خمسة","hello 123"]

def examples(m):
    names = m["encoder"].get_feature_names_out()
    rows = [predict(s,m,names) for s in EXAMPLES]
    (OUT/"examples.json").write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding="utf-8")
    return pd.DataFrame(rows)[["text","normalized","label","positive_score"]]

def figures():
    plt.rcParams.update({"font.size":11, "font.family":"DejaVu Sans",
                         "text.color":"#122C43","axes.labelcolor":"#122C43",
                         "axes.spines.top":False, "axes.spines.right":False,
                         "axes.spines.left":False,"axes.spines.bottom":False,
                         "xtick.color":"#3B5267","ytick.color":"#3B5267"})
    counts = pd.read_csv(OUT/"class_counts.csv",index_col=0)
    val = pd.read_csv(OUT/"validation.csv")
    test = pd.read_csv(OUT/"test_predictions.csv")
    info = json.loads((OUT/"metrics.json").read_text())
    fig,(a,b)=plt.subplots(1,2,figsize=(11.5,3.7),layout="constrained")
    counts.rename(columns=str.title).plot.barh(ax=a,color=["#21466B","#129486"],width=.72)
    a.set_ylabel("")
    a.set_title("Tweets per partition",loc="left",weight="bold")
    a.set_xlim(0,17500)
    for bars in a.containers: a.bar_label(bars,labels=[f"{v:,.0f}" for v in bars.datavalues],padding=4,fontsize=10)
    a.legend(loc="lower right",frameon=False,fontsize=9)
    a.invert_yaxis()
    p=val[val.model.ne("majority")].pivot_table(values="macro_f1",index="model",columns="features",aggfunc="max")
    p=p.loc[["NB","LR","SVM"],["word","char","both"]]
    b.set_title("Best validation macro-F1 in each group",loc="left",weight="bold")
    b.imshow(p,cmap="GnBu",vmin=.78,vmax=.845,aspect="auto")
    for (i,j),val in np.ndenumerate(p.values):
        b.text(j,i,f"{val:.4f}",ha="center",va="center",color="white" if val>=.82 else "#0C3146",weight="bold")
    b.set_xticks(range(3),["Words","Characters","Both"])
    b.set_yticks(range(3),["Naive Bayes","Logistic","Linear SVM"])
    fig.savefig(OUT/"validation.png",dpi=180,facecolor="white")
    plt.close(fig)
    fig,(a,b)=plt.subplots(1,2,figsize=(10,3.6),layout="constrained",gridspec_kw={"wspace":.08})
    cm=np.array(info["test"]["matrix"])
    a.imshow(cm,cmap="Blues",vmin=0,vmax=3000,aspect="auto")
    a.set_title("Held-out confusion matrix",loc="left",weight="bold")
    for (i,j),v in np.ndenumerate(cm):
        a.text(j,i,f"{v:,}",ha="center",va="center",weight="bold",size=16,color="white" if i==j else "#122C43")
    a.set_xlabel("Predicted class")
    a.set_ylabel("True class")
    a.set_xticks([0,1],["Negative","Positive"])
    a.set_yticks([0,1],["Negative","Positive"])
    actual=test.label.eq("positive")
    fpr,tpr,_=roc_curve(actual,test.score)
    b.plot(fpr,tpr,lw=2.6,color="#008577")
    b.plot([0,1],[0,1],ls="--",color="#7A8F9E")
    b.set(xlim=(0,1),ylim=(0,1.02),xlabel="False positive rate",ylabel="True positive rate")
    b.set_title(f"ROC curve   AUC = {roc_auc_score(actual,test.score):.4f}",loc="left",weight="bold")
    b.grid(axis="both",alpha=.15)
    fig.savefig(OUT/"test.png",dpi=180,facecolor="white")
    plt.close(fig)

if __name__ == "__main__":
    figures()
    print(examples(load_model()).to_string(index=False))
