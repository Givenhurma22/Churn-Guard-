import sys, json, warnings
import numpy as np, pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, roc_auc_score, recall_score, precision_score,
                             f1_score, accuracy_score, confusion_matrix, brier_score_loss)
from sklearn.model_selection import (train_test_split, StratifiedKFold, RepeatedStratifiedKFold,
                                     GridSearchCV, RandomizedSearchCV, cross_validate, cross_val_predict)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import joblib
warnings.filterwarnings("ignore")
SEED = 42
NUM = ["tenure", "MonthlyCharges", "TotalCharges"]
ADDON = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
R = {}

def log(*a): print(*a, flush=True)

df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "Telco-Customer-Churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
df = df.drop(columns="customerID")
df = df.replace({"No internet service": "No", "No phone service": "No"})
df["SeniorCitizen"] = df["SeniorCitizen"].astype(str)
y = (df.pop("Churn") == "Yes").astype(int)
X = df.copy()
CAT = [c for c in X.columns if c not in NUM]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
log("train/test:", Xtr.shape, Xte.shape, "churn uji:", int(yte.sum()))

def add_eng(d):
    d = d.copy()
    d["n_services"] = (d[ADDON] == "Yes").sum(axis=1)
    d["tenure_group"] = pd.cut(d["tenure"], [-1, 12, 24, 48, 72], labels=["0-12", "13-24", "25-48", "49-72"]).astype(str)
    d["is_autopay"] = d["PaymentMethod"].str.contains("automatic").map({True: "Yes", False: "No"})
    return d

def prep(cols_num, cols_cat, scale=True):
    return ColumnTransformer([("n", StandardScaler() if scale else "passthrough", cols_num),
                              ("c", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), cols_cat)])

def metrics(yt, p, thr=0.5):
    yh = (p >= thr).astype(int)
    return dict(accuracy=accuracy_score(yt, yh), precision=precision_score(yt, yh), recall=recall_score(yt, yh),
                f1=f1_score(yt, yh), roc_auc=roc_auc_score(yt, p), pr_auc=average_precision_score(yt, p))

SC = {"pr": "average_precision", "roc": "roc_auc", "rec": "recall", "f1": "f1", "prec": "precision"}
cv5x3 = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
cv5 = StratifiedKFold(5, shuffle=True, random_state=SEED)

def cv_report(pipe, Xd):
    r = cross_validate(pipe, Xd, ytr, cv=cv5x3, scoring=SC, n_jobs=1)
    return {k: (float(r["test_" + k].mean()), float(r["test_" + k].std())) for k in SC}, r["test_pr"]

log("== E1 baseline")
base_lr = Pipeline([("p", prep(NUM, CAT)), ("m", LogisticRegression(max_iter=2000, class_weight="balanced"))])
R["E1_LR_balanced"] = cv_report(base_lr, Xtr)[0]

log("== E4 set fitur")
def lr_pipe(num, cat, C=1.0, cw=None):
    return Pipeline([("p", prep(num, cat)), ("m", LogisticRegression(C=C, max_iter=3000, class_weight=cw))])
sets = {"a_semua": [c for c in X.columns],
        "b_tanpa_gender": [c for c in X.columns if c != "gender"],
        "c_tanpa_gender_senior": [c for c in X.columns if c not in ("gender", "SeniorCitizen")]}
E4 = {}
for k, cols in sets.items():
    E4[k], _ = cv_report(lr_pipe([c for c in NUM if c in cols], [c for c in cols if c not in NUM]), Xtr[cols])
Xtr_e, Xte_e = add_eng(Xtr), add_eng(Xte)
cols_d = [c for c in Xtr_e.columns if c != "gender"]
E4["d_b_plus_rekayasa"], _ = cv_report(lr_pipe([c for c in NUM + ["n_services"] if c in cols_d],
                                                [c for c in cols_d if c not in NUM + ["n_services"]]), Xtr_e[cols_d])
R["E4"] = E4
for k, v in E4.items(): log(k, "PR-AUC %.4f recall %.3f" % (v["pr"][0], v["rec"][0]))
best_set = max(E4, key=lambda k: E4[k]["pr"][0])
log("set fitur terbaik (PR-AUC):", best_set)

FEAT = sets["b_tanpa_gender"]
FN = [c for c in FEAT if c in NUM]; FC = [c for c in FEAT if c not in NUM]
log("== E2/E3 algoritma & imbalance")
searches = {}
lr_gs = GridSearchCV(Pipeline([("p", prep(FN, FC)), ("m", LogisticRegression(max_iter=3000))]),
                     {"m__C": [0.01, 0.1, 1, 10], "m__class_weight": [None, "balanced"]},
                     scoring="average_precision", cv=cv5x3, n_jobs=1).fit(Xtr[FEAT], ytr)
searches["LogisticRegression"] = lr_gs
rf_rs = RandomizedSearchCV(Pipeline([("p", prep(FN, FC, scale=False)), ("m", RandomForestClassifier(random_state=SEED, n_jobs=1))]),
                           {"m__n_estimators": [200, 400], "m__max_depth": [None, 8, 12], "m__min_samples_leaf": [1, 5, 10],
                            "m__max_features": ["sqrt", 0.5], "m__class_weight": [None, "balanced"]},
                           n_iter=12, scoring="average_precision", cv=cv5, random_state=SEED, n_jobs=1).fit(Xtr[FEAT], ytr)
searches["RandomForest"] = rf_rs
hgb_rs = RandomizedSearchCV(Pipeline([("p", prep(FN, FC, scale=False)), ("m", HistGradientBoostingClassifier(random_state=SEED))]),
                            {"m__max_iter": [100, 200, 400], "m__max_depth": [3, 4, 6], "m__learning_rate": [0.03, 0.1],
                             "m__l2_regularization": [0, 1.0], "m__class_weight": [None, "balanced"]},
                            n_iter=12, scoring="average_precision", cv=cv5, random_state=SEED, n_jobs=1).fit(Xtr[FEAT], ytr)
searches["HistGradientBoosting"] = hgb_rs
E2 = {}
fold_scores = {}
for name, s in searches.items():
    m, f = cv_report(s.best_estimator_, Xtr[FEAT])
    E2[name] = dict(params={k: (v if not isinstance(v, np.generic) else v.item()) for k, v in s.best_params_.items()}, cv=m)
    fold_scores[name] = f
    log(name, "PR-AUC %.4f ROC %.4f rec %.3f" % (m["pr"][0], m["roc"][0], m["rec"][0]), s.best_params_)
R["E2"] = E2
from sklearn.dummy import DummyClassifier
R["E1_dummy_pr"] = float(ytr.mean())

from scipy.stats import wilcoxon
_, base_f = cv_report(base_lr, Xtr)
R["wilcoxon_vs_baselineLR"] = {n: float(wilcoxon(f, base_f).pvalue) if np.any(f != base_f) else 1.0 for n, f in fold_scores.items()}

best_name = max(E2, key=lambda n: E2[n]["cv"]["pr"][0])
log("model terbaik berdasar PR-AUC CV:", best_name)
R["model_terbaik_cv"] = best_name
final = searches["LogisticRegression"].best_estimator_
R["model_aplikasi"] = "LogisticRegression"

oof = cross_val_predict(final, Xtr[FEAT], ytr, cv=cv5, method="predict_proba")[:, 1]
grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
def cost(t, yt, p, cfn=5, cfp=1):
    yh = (p >= t); return cfn * ((yt == 1) & ~yh).sum() + cfp * ((yt == 0) & yh).sum()
thr = float(grid[np.argmin([cost(t, ytr.values, oof) for t in grid])])
log("threshold biaya 5:1 =", thr)
R["E5_threshold"] = thr

final.fit(Xtr[FEAT], ytr)
pte = final.predict_proba(Xte[FEAT])[:, 1]
R["test_thr_050"] = metrics(yte, pte, 0.5)
R["test_thr_cost"] = metrics(yte, pte, thr)
R["test_cm_cost"] = confusion_matrix(yte, (pte >= thr).astype(int)).tolist()
R["test_brier"] = float(brier_score_loss(yte, pte))
R["test_cost_050"] = int(cost(0.5, yte.values, pte)); R["test_cost_thr"] = int(cost(thr, yte.values, pte))
rng = np.random.RandomState(SEED); bs = {k: [] for k in ("pr_auc", "roc_auc")}
for _ in range(1000):
    i = rng.randint(0, len(yte), len(yte))
    if yte.values[i].sum() == 0: continue
    bs["pr_auc"].append(average_precision_score(yte.values[i], pte[i])); bs["roc_auc"].append(roc_auc_score(yte.values[i], pte[i]))
R["test_ci95"] = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in bs.items()}
cmp = {}
for n in ("RandomForest", "HistGradientBoosting"):
    m = searches[n].best_estimator_.fit(Xtr[FEAT], ytr); p = m.predict_proba(Xte[FEAT])[:, 1]
    cmp[n] = {"pr_auc": float(average_precision_score(yte, p)), "roc_auc": float(roc_auc_score(yte, p))}
R["test_pembanding"] = cmp
fair = {}
for g in ("0", "1"):
    m = (Xte["SeniorCitizen"] == g).values
    yh = (pte[m] >= thr).astype(int)
    fair[g] = dict(n=int(m.sum()), recall=float(recall_score(yte[m], yh)), ppr=float(yh.mean()),
                   fpr=float(((yh == 1) & (yte[m] == 0)).sum() / max((yte[m] == 0).sum(), 1)))
R["E6_fairness"] = fair; R["E6_selisih_recall"] = abs(fair["0"]["recall"] - fair["1"]["recall"])
fe = [c for c in FEAT if c != "SeniorCitizen"]
ab = lr_pipe([c for c in fe if c in NUM], [c for c in fe if c not in NUM], C=final.named_steps["m"].C,
             cw=final.named_steps["m"].class_weight).fit(Xtr[fe], ytr)
pa = ab.predict_proba(Xte[fe])[:, 1]; R["E6_tanpa_senior"] = metrics(yte, pa, thr)

final_full = lr_pipe(FN, FC, C=final.named_steps["m"].C, cw=final.named_steps["m"].class_weight).fit(X[FEAT], y)
pre, lr = final_full.named_steps["p"], final_full.named_steps["m"]
Z = pre.transform(X[FEAT]); mu = np.asarray(Z.mean(axis=0)).ravel()
names = pre.get_feature_names_out()
coef = lr.coef_.ravel()
sc = pre.named_transformers_["n"]
M = {"intercept": float(lr.intercept_[0]), "threshold": thr, "num": {}, "cat": {}, "exp": {}}
for j, n in enumerate(FN):
    w = float(coef[j] / sc.scale_[j]); M["num"][n] = {"w": w, "mean": float(sc.mean_[j])}
oh = pre.named_transformers_["c"]
for c, cats in zip(FC, oh.categories_):
    d = {}
    for v in cats:
        key = "c__%s_%s" % (c, v)
        d[str(v)] = float(coef[list(names).index(key)]) if key in names else 0.0
    M["cat"][c] = d
    cnt = X[c].astype(str).value_counts(normalize=True)
    M["exp"][c] = float(sum(d[k] * cnt.get(k, 0) for k in d))
M["base_logit"] = float(M["intercept"] + sum(M["exp"].values()))
def js_predict(row):
    z = M["intercept"]
    for n, v in M["num"].items(): z += v["w"] * (float(row[n]) - v["mean"])
    for c, d in M["cat"].items(): z += d[str(row[c])]
    return 1 / (1 + np.exp(-z))
chk = np.array([js_predict(r) for _, r in X[FEAT].head(300).iterrows()])
ref = final_full.predict_proba(X[FEAT].head(300))[:, 1]
log("selisih maks JSON vs sklearn:", float(np.abs(chk - ref).max()))
assert np.abs(chk - ref).max() < 1e-6
M["rata2_populasi"] = float(ref.mean())
M["fitur"] = FEAT
json.dump(M, open("model.json", "w"), indent=1)
joblib.dump(final_full, "model.joblib")
R["koefisien_terbesar"] = sorted(((names[i], float(coef[i])) for i in range(len(coef))), key=lambda t: -abs(t[1]))[:10]
json.dump(R, open("hasil_eksperimen.json", "w"), indent=1, default=float)
log("SELESAI")
