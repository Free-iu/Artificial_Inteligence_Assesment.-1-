"""
Simple rule-based income classification on the UCI Adult dataset.
Algorithm 1: OneR (Holte, 1993) - the single best attribute, one rule per value/bin.
Algorithm 2: Expert-authored forward-chaining rule base (ordered IF-THEN rules, any rule fires -> >50K).
AI assistance disclosure: the OneR loop and evaluation helpers were drafted with Claude (Anthropic),
then reviewed, modified and tested by the author.
"""
import numpy as np, pandas as pd, json
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             balanced_accuracy_score, matthews_corrcoef, confusion_matrix)
COLS = ["age","workclass","fnlwgt","education","education_num","marital_status","occupation","relationship",
        "race","sex","capital_gain","capital_loss","hours_per_week","native_country","income"]
NUM = ["age","education_num","capital_gain","capital_loss","hours_per_week"]

def load(path="adult-all.csv"):
    df = pd.read_csv(path, header=None, names=COLS, skipinitialspace=True)
    df = df.replace("?", "Unknown").drop_duplicates().reset_index(drop=True)
    df["y"] = df["income"].str.startswith(">50K").astype(int)
    return df.drop(columns=["fnlwgt","education","income"])

class OneR:
    def __init__(self, n_bins=10): self.n_bins = n_bins
    def _key(self, d, c):
        if c in NUM:
            return pd.cut(d[c], self.edges[c], include_lowest=True, labels=False)
        return d[c]
    def fit(self, d):
        self.edges, best = {}, None
        for c in d.columns.drop("y"):
            if c in NUM:
                q = np.unique(np.quantile(d[c], np.linspace(0, 1, self.n_bins + 1)))
                q[0], q[-1] = -np.inf, np.inf
                if c.startswith("capital"): q = np.unique(np.r_[-np.inf, 0, np.quantile(d[c][d[c] > 0], [.5]), np.inf])
                self.edges[c] = q
            k = self._key(d, c)
            tab = d.groupby(k, observed=True).y.agg(["sum", "count"])
            pred = (tab["sum"] / tab["count"] > 0.5).astype(int)            # majority class per value/bin
            err = (np.where(pred == 1, tab["count"] - tab["sum"], tab["sum"])).sum() / len(d)
            if best is None or err < best[1]: best = (c, err, pred.to_dict(), tab.assign(rate=tab["sum"]/tab["count"]))
        self.attr, self.train_err, self.map, self.table = best
        return self
    def predict(self, d):
        return self._key(d, self.attr).map(self.map).fillna(0).astype(int).values

MANAGE = {"Exec-managerial", "Prof-specialty"}
EXPERT = [
 ("R1", "capital_gain > 5000",                                    lambda d: d.capital_gain > 5000),
 ("R2", "married AND education_num >= 13",                        lambda d: (d.marital_status=="Married-civ-spouse") & (d.education_num>=13)),
 ("R3", "managerial/professional AND education_num >= 13 AND age >= 30", lambda d: d.occupation.isin(MANAGE) & (d.education_num>=13) & (d.age>=30)),
 ("R4", "married AND education_num >= 10 AND hours >= 45",        lambda d: (d.marital_status=="Married-civ-spouse") & (d.education_num>=10) & (d.hours_per_week>=45)),
 ("R5", "married AND managerial/professional",                    lambda d: (d.marital_status=="Married-civ-spouse") & d.occupation.isin(MANAGE)),
]
def expert_predict(d, skip=None):
    p = np.zeros(len(d), int)
    for n, _, c in EXPERT:
        if n != skip: p |= c(d).values.astype(int)
    return p

def metrics(y, p):
    return dict(accuracy=accuracy_score(y,p), precision=precision_score(y,p,zero_division=0), recall=recall_score(y,p),
                f1=f1_score(y,p), bal_acc=balanced_accuracy_score(y,p), mcc=matthews_corrcoef(y,p))

if __name__ == "__main__":
    df = load(); res = {"Majority": [], "OneR": [], "Expert": []}; abl = {n: [] for n,_,_ in EXPERT}; attrs = []
    for seed in range(10):
        tr, te = train_test_split(df, test_size=0.3, stratify=df.y, random_state=seed); y = te.y.values
        res["Majority"].append(metrics(y, np.zeros(len(te), int)))
        o = OneR().fit(tr); attrs.append(o.attr); res["OneR"].append(metrics(y, o.predict(te)))
        res["Expert"].append(metrics(y, expert_predict(te)))
        full = f1_score(y, expert_predict(te))
        for n,_,_ in EXPERT: abl[n].append(full - f1_score(y, expert_predict(te, skip=n)))   # F1 lost when rule removed
        if seed == 0:
            tr0, te0 = tr, te
            cm = {"OneR": confusion_matrix(y, o.predict(te)).tolist(), "Expert": confusion_matrix(y, expert_predict(te)).tolist()}
            o0 = o; table0 = o.table.reset_index().astype(str).values.tolist()
            cov = {n: float(c(te).mean()) for n,_,c in EXPERT}; prec = {n: float(te.y[c(te)].mean()) for n,_,c in EXPERT}
    # single-attribute OneR training error for every attribute (seed 0) to show why one was chosen
    summ = {k: {m: (float(np.mean([r[m] for r in v])), float(np.std([r[m] for r in v]))) for m in v[0]} for k, v in res.items()}
    paired = {m: [float(np.mean(np.array([r[m] for r in res["Expert"]]) - np.array([r[m] for r in res["OneR"]]))),
                  int(sum(np.array([r[m] for r in res["Expert"]]) > np.array([r[m] for r in res["OneR"]])))] for m in ["accuracy","f1","mcc","recall","precision"]}
    out = dict(summary=summ, paired=paired, attrs=attrs, ablation={k:(float(np.mean(v)), float(np.std(v))) for k,v in abl.items()},
               cm=cm, oner_table=table0, oner_attr=o0.attr, oner_train_err=float(o0.train_err), cov=cov, prec=prec,
               n=len(df), prevalence=float(df.y.mean()), ntrain=len(tr0), ntest=len(te0))
    json.dump(out, open("results_simple.json", "w"), indent=1)
    for k, v in summ.items(): print(f"{k:9s}", " ".join(f"{m}={a:.3f}±{s:.3f}" for m,(a,s) in v.items()))
    print(paired); print(set(attrs), attrs); print(out["ablation"]); print(cm); print(o0.attr, o0.train_err); print(table0); print(cov, prec)
