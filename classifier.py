"""Scenario-grouped text classification; no external services or customer data."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.dummy import DummyClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.metrics import accuracy_score, f1_score

ROOT=Path(__file__).parent
SEED=42
TEAMS={"Payments":"Billing and payments","Delivery":"Logistics","Refunds_Returns":"Returns desk","Technical_Issues":"Technical support","Account_Support":"Account support"}
LABELS=sorted(TEAMS)

def load_data(path=ROOT/"data"/"tickets.csv"):
    df=pd.read_csv(path)
    assert set(df.category)==set(LABELS)
    assert df.message.notna().all() and df.message.is_unique
    assert df.groupby("scenario_id").category.nunique().eq(1).all()
    return df

def split(df):
    """Hold out three complete issue families from each category."""
    rng=np.random.default_rng(SEED)
    test_groups=[]
    for label in LABELS:
        groups=sorted(df.loc[df.category==label,"scenario_id"].unique())
        test_groups.extend(rng.choice(groups,3,replace=False))
    test=df[df.scenario_id.isin(test_groups)].copy()
    train=df[~df.scenario_id.isin(test_groups)].copy()
    assert set(train.scenario_id).isdisjoint(test.scenario_id)
    return train,test

def make_models():
    def model(est):
        return Pipeline([("features",FeatureUnion([
            ("word",TfidfVectorizer(lowercase=True,strip_accents="unicode",ngram_range=(1,2),sublinear_tf=True)),
            ("char",TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),sublinear_tf=True,min_df=2))
        ])),("classifier",est)])
    return {"Majority baseline":model(DummyClassifier(strategy="most_frequent")),
            "Multinomial Naive Bayes":model(MultinomialNB(alpha=.25)),
            "Logistic Regression":model(LogisticRegression(C=5,max_iter=1500,random_state=SEED))}

def compare(train):
    cv=StratifiedGroupKFold(n_splits=4,shuffle=True,random_state=SEED)
    results=[]
    for name,model in make_models().items():
        metrics=cross_validate(model,train.message,train.category,groups=train.scenario_id,cv=cv,
                               scoring={"f1":"f1_macro","accuracy":"accuracy"},n_jobs=1)
        results.append({"model":name,"cv_macro_f1":metrics["test_f1"].mean(),"cv_f1_std":metrics["test_f1"].std(),
                        "cv_accuracy":metrics["test_accuracy"].mean()})
    return pd.DataFrame(results).sort_values("cv_macro_f1",ascending=False).reset_index(drop=True)

def fit_selected(train):
    table=compare(train)
    best=table.iloc[0]["model"]
    model=make_models()[best].fit(train.message,train.category)
    return model,best,table

def classify(model,text,threshold=.55):
    if not isinstance(text,str) or len(text.strip())<3 or len(text)>2000:
        raise ValueError("Enter a ticket of 3–2000 characters.")
    scores=model.predict_proba([text])[0]
    classes=model.classes_
    # If the message has no known terms/features, do not route it automatically.
    known=model.named_steps["features"].transform([text]).nnz>0
    best=int(np.argmax(scores))
    label=str(classes[best])
    score=float(scores[best])
    route=TEAMS[label] if known and score>=threshold else "Manual review"
    return {"predicted_category":label,"model_score":round(score,4),"suggested_queue":route,
            "score_is_calibrated":False}

if __name__=="__main__":
    parser=argparse.ArgumentParser(description="Classify a fictional support ticket.")
    parser.add_argument("message",nargs="?",help="Ticket text")
    args=parser.parse_args()
    model,name,_=fit_selected(split(load_data())[0])
    print("Model:",name)
    if args.message:
        print(classify(model,args.message))
    else:
        for text in ["UPI debit happened but checkout says unpaid.","My parcel hasn't reached Pune.","Please help with my question."]:
            print(text,"=>",classify(model,text))
