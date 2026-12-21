"""Bundle TF-IDF statistics and the selected logistic model into one offline HTML file."""
from pathlib import Path
import json
from predict import load_model

def export():
    m = load_model()
    if m["model"] != "LR" or m["features"] != "both":
        raise ValueError("The browser template expects the two-block logistic model.")
    start=0
    book={"bias":m["b"]}
    for kind,enc in m["encoder"].transformer_list:
        idf=enc.idf_
        book[kind]={key:[float(idf[i]),float(m["w"][i+start])] for key,i in enc.vocabulary_.items()}
        start+=len(idf)
    assert start == len(m["w"])
    payload=json.dumps(book, ensure_ascii=False,separators=(",",":")).replace("<", r"\u003c")
    html=Path("demo_template.html").read_text(encoding="utf-8")
    Path("Sentiment_Demo.html").write_text(html.replace("/*WEIGHTS*/null",payload),encoding="utf-8")
if __name__=="__main__":
    export()
