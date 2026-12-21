"""Run from the project folder with python -m unittest discover -s tests -v."""
import json
import unittest
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.optimize import check_grad
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import confusion_matrix, f1_score
from corpus import normalize, primary, partition, external, OUT
from learners import logistic_loss, fit_linear, vectorizer
from predict import predict, load_model

class TextAndModels(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(normalize("@ab أَنــا مبسووووط! https://example.org"),"انا مبسوط")
        self.assertEqual(normalize("ده مش حلو"),"ده مش حلو")
        self.assertEqual(normalize("123 !!! hello"),"")
        self.assertEqual(normalize(None),"")

    def test_gradient(self):
        x=csr_matrix([[1.,0.],[0.,1.],[1.,1.],[2.,3.]])
        y=np.array([1.,0.,0.,1.])
        fun=lambda v:logistic_loss(v,x,y,2.)
        err=check_grad(lambda v:fun(v)[0],lambda v:fun(v)[1],np.array([.3,-.2,.1]))
        self.assertLess(err,1e-6)

    def test_naive_bayes_matches_reference(self):
        x=csr_matrix([[2.,0.],[0.,2.],[.4,.9],[1.,.25],[.1,.7]])
        y=np.array(["positive","negative","negative","positive","negative"])
        w,b=fit_linear(x,y,"NB",.5)
        logp=MultinomialNB(alpha=.5).fit(x,y).predict_log_proba(x)
        np.testing.assert_allclose(x @ w+b,logp[:,1]-logp[:,0],atol=1e-10)

    def test_vocabulary(self):
        v=vectorizer("word").fit(["مش حلو","مش حلو","ممتاز"])
        self.assertIn("word__مش حلو",v.get_feature_names_out())
        self.assertEqual(v.transform(["ممتاز"]).nnz,0)

class Experiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df,cls.audit=primary()
        cls.ext,cls.extaudit=external(cls.df.key)
        cls.report=json.loads((OUT/"metrics.json").read_text(encoding="utf8"))
        cls.m=load_model()

    def test_audit_and_splits(self):
        self.assertEqual(self.audit,self.report["source_audit"])
        self.assertTrue(self.df.key.is_unique)
        split=pd.read_csv(OUT/"split_rows.csv")
        for k,part in partition(self.df).items():
            self.assertEqual(set(part.row),set(split[split.partition==k].row))
        self.assertEqual(self.extaudit,self.report["external_audit"])
        self.assertFalse(self.ext.key.isin(self.df.key).any())

    def test_winner(self):
        val=pd.read_csv(OUT/"validation.csv")
        self.assertEqual(len(val),28)
        top=val.loc[val.macro_f1.idxmax()]
        self.assertEqual((top.model,top.features,top.value),
                         (self.m["model"],self.m["features"],self.m["parameter"]))

    def test_saved_model_and_metrics(self):
        for name,data in [("test",partition(self.df)["test"]),("external",self.ext)]:
            out=pd.read_csv(OUT/f"{name}_predictions.csv")
            np.testing.assert_array_equal(out.row,data.row)
            np.testing.assert_array_equal(out.label,data.label)
            score=self.m["encoder"].transform(data.text) @ self.m["w"]+self.m["b"]
            np.testing.assert_allclose(out.score,score,atol=1e-10)
            np.testing.assert_array_equal(out.predicted,np.where(score>0,"positive","negative"))
            self.assertEqual(self.report[name]["matrix"],confusion_matrix(out.label,out.predicted).tolist())
            self.assertAlmostEqual(self.report[name]["macro_f1"],f1_score(out.label,out.predicted,average="macro"))

    def test_inference(self):
        self.assertEqual(predict("hello",self.m)["label"],"unsupported")
        self.assertEqual(predict("المكان ده حلو",self.m)["label"],"positive")
        r=predict("المكان ده مش حلو",self.m,top=1000)
        self.assertEqual(r["label"],"negative")
        self.assertAlmostEqual(sum(t[1] for t in r["contributions"])+self.m["b"],r["score"])

if __name__=="__main__":
    unittest.main()
