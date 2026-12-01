import sys, json, warnings
import numpy as np, pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from sklearn.model_selection import train_test_split, StratifiedKFold, RepeatedStratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.calibration import calibration_curve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
SEED = 42
NUM = ["tenure", "MonthlyCharges", "TotalCharges"]
path = sys.argv[1] if len(sys.argv) > 1 else "data/Telco-Customer-Churn.csv"
HASIL = json.load(open("model/hasil_eksperimen.json"))
THR = float(HASIL["E5_threshold"])
OUT = {"ambang_dipakai": THR}

df = pd.read_csv(path)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
df = df.drop(columns="customerID").replace({"No internet service": "No", "No phone service": "No"})
df["SeniorCitizen"] = df["SeniorCitizen"].astype(str)
y = (df.pop("Churn") == "Yes").astype(int)
X = df.copy()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
FEAT = [c for c in X.columns if c != "gender"]
FN = [c for c in FEAT if c in NUM]; FC = [c for c in FEAT if c not in NUM]
P = HASIL["E2"]["LogisticRegression"]["params"]

def prep(num, cat, scale=True):
    return ColumnTransformer([("n", StandardScaler() if scale else "passthrough", num),
                              ("c", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), cat)])

def lr_pipe(num=FN, cat=FC):
    return Pipeline([("p", prep(num, cat)), ("m", LogisticRegression(C=P["m__C"], class_weight=P["m__class_weight"], max_iter=3000))])

final = lr_pipe().fit(Xtr[FEAT], ytr)
pte = final.predict_proba(Xte[FEAT])[:, 1]
cv5 = StratifiedKFold(5, shuffle=True, random_state=SEED)
oof = cross_val_predict(lr_pipe(), Xtr[FEAT], ytr, cv=cv5, method="predict_proba")[:, 1]
OUT["verifikasi_replikasi"] = {"pr_auc_uji": float(average_precision_score(yte, pte)), "roc_auc_uji": float(roc_auc_score(yte, pte)),
                               "pr_auc_laporan": HASIL["test_thr_cost"]["pr_auc"], "roc_auc_laporan": HASIL["test_thr_cost"]["roc_auc"]}
assert abs(OUT["verifikasi_replikasi"]["pr_auc_uji"] - OUT["verifikasi_replikasi"]["pr_auc_laporan"]) < 1e-6, "replikasi tidak identik dengan train_model.py"
yt = yte.values

def konfusi(p, thr, ytrue):
    yh = p >= thr
    tp = int((yh & (ytrue == 1)).sum()); fp = int((yh & (ytrue == 0)).sum())
    fn = int((~yh & (ytrue == 1)).sum()); tn = int((~yh & (ytrue == 0)).sum())
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, recall=tp / max(tp + fn, 1), presisi=tp / max(tp + fp, 1),
                fpr=fp / max(fp + tn, 1), ditandai=float(yh.mean()), akurasi=(tp + tn) / len(ytrue))

grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
A = []
for r in (1, 2, 3, 5, 10, 20):
    costs = [r * ((ytr.values == 1) & (oof < t)).sum() + ((ytr.values == 0) & (oof >= t)).sum() for t in grid]
    t = float(grid[int(np.argmin(costs))])
    k = konfusi(pte, t, yt)
    k.update(rasio_biaya=f"{r}:1", ambang=t, biaya_uji=int(r * k["fn"] + k["fp"]),
             biaya_uji_ambang_050=int(r * konfusi(pte, 0.5, yt)["fn"] + konfusi(pte, 0.5, yt)["fp"]))
    A.append(k)
OUT["A_sensitivitas_biaya"] = A
cap = []
for frac in (0.10, 0.20, 0.30, 0.40, 0.50):
    t = float(np.quantile(pte, 1 - frac)); k = konfusi(pte, t, yt)
    k.update(kapasitas=f"{int(frac*100)}%", ambang=round(t, 3), lift=k["presisi"] / yt.mean())
    cap.append(k)
OUT["A_kapasitas_kampanye"] = cap
OUT["A_prevalensi_churn_uji"] = float(yt.mean())

def ece(ytrue, p, bins=10):
    q = np.quantile(p, np.linspace(0, 1, bins + 1)); q[-1] += 1e-9; tot = 0.0
    for a, b in zip(q[:-1], q[1:]):
        m = (p >= a) & (p < b)
        if m.any(): tot += m.mean() * abs(p[m].mean() - ytrue[m].mean())
    return float(tot)
fr, mp = calibration_curve(yt, pte, n_bins=10, strategy="quantile")
OUT["B_kalibrasi"] = {"brier": float(brier_score_loss(yte, pte)), "brier_prevalensi_saja": float(brier_score_loss(yte, np.full(len(yte), ytr.mean()))),
                      "ece": ece(yt, pte), "rata2_prediksi": float(pte.mean()), "rata2_aktual": float(yt.mean()),
                      "bin": [{"prediksi": float(a), "aktual": float(b)} for a, b in zip(mp, fr)]}

def kelompok(col, vals):
    out = {}
    for v in vals:
        m = (Xte[col] == v).values
        k = konfusi(pte[m], THR, yt[m]); k["n"] = int(m.sum()); k["churn_aktual"] = float(yt[m].mean())
        out[v] = k
    return out
C = {"SeniorCitizen": kelompok("SeniorCitizen", ["0", "1"]), "gender_hanya_pemantauan": kelompok("gender", ["Female", "Male"])}
ref = C["SeniorCitizen"]["0"]["fpr"]
neg = (Xte["SeniorCitizen"] == "1").values & (yt == 0)
t_s = float(np.quantile(pte[neg], 1 - ref)) if neg.any() else THR
ms = (Xte["SeniorCitizen"] == "1").values
C["SeniorCitizen"]["1_dengan_ambang_FPR_setara"] = {**konfusi(pte[ms], t_s, yt[ms]), "ambang": round(t_s, 3), "n": int(ms.sum())}
C["catatan"] = ("Ambang terpisah per kelompok bersifat opsional dan perlu keputusan kebijakan/hukum; ditampilkan hanya untuk "
                "menunjukkan besarnya trade-off, bukan sebagai rekomendasi baku.")
OUT["C_disparitas"] = C

D = {"tebak_semua_tidak_churn": {"akurasi": float(1 - yt.mean()), "recall": 0.0, "pr_auc": float(yt.mean())}}
rule = (Xte["Contract"] == "Month-to-month").values.astype(int)
k = konfusi(rule.astype(float), 0.5, yt); k["pr_auc"] = float(average_precision_score(yte, rule)); k["roc_auc"] = float(roc_auc_score(yte, rule))
D["aturan_kontrak_bulanan"] = k
for nama, cols in {"model_1_fitur_Contract": ["Contract"], "model_3_fitur_Contract_tenure_MonthlyCharges": ["Contract", "tenure", "MonthlyCharges"]}.items():
    n_ = [c for c in cols if c in NUM]; c_ = [c for c in cols if c not in NUM]
    m = lr_pipe(n_, c_).fit(Xtr[cols], ytr); p = m.predict_proba(Xte[cols])[:, 1]
    D[nama] = {"pr_auc": float(average_precision_score(yte, p)), "roc_auc": float(roc_auc_score(yte, p))}
D["model_aplikasi_semua_fitur"] = {"pr_auc": OUT["verifikasi_replikasi"]["pr_auc_uji"], "roc_auc": OUT["verifikasi_replikasi"]["roc_auc_uji"]}
OUT["D_pembanding"] = D

cv5x3 = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
def clean(d): return {k.replace("m__", ""): v for k, v in d.items()}
rf = Pipeline([("p", prep(FN, FC, scale=False)), ("m", RandomForestClassifier(random_state=SEED, n_jobs=1, **clean(HASIL["E2"]["RandomForest"]["params"])))])
hgb = Pipeline([("p", prep(FN, FC, scale=False)), ("m", HistGradientBoostingClassifier(random_state=SEED, **clean(HASIL["E2"]["HistGradientBoosting"]["params"])))])
fold = {n: cross_validate(m, Xtr[FEAT], ytr, cv=cv5x3, scoring="average_precision", n_jobs=1)["test_score"]
        for n, m in {"LR": lr_pipe(), "RandomForest": rf, "HistGradientBoosting": hgb}.items()}
E = {}
for n in ("RandomForest", "HistGradientBoosting"):
    d = fold[n] - fold["LR"]; k = len(d)
    var = d.var(ddof=1); n_te_n_tr = 1 / 4
    t = d.mean() / np.sqrt((1 / k + n_te_n_tr) * var) if var > 0 else 0.0
    E[n + "_vs_LR"] = {"selisih_pr_auc_cv": float(d.mean()), "t": float(t), "p_terkoreksi": float(2 * stats.t.sf(abs(t), k - 1)),
                       "p_wilcoxon_tanpa_koreksi": float(stats.wilcoxon(fold[n], fold["LR"]).pvalue)}
OUT["E_uji_statistik"] = E

json.dump(OUT, open("model/analisis_tambahan.json", "w"), indent=1, ensure_ascii=False, default=float)

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
rs = [a["rasio_biaya"] for a in A]
ax[0].plot(rs, [a["recall"] for a in A], "o-", label="Recall"); ax[0].plot(rs, [a["presisi"] for a in A], "s-", label="Presisi")
ax[0].plot(rs, [a["ditandai"] for a in A], "^-", label="% pelanggan ditandai")
ax[0].set_xlabel("Rasio biaya FN:FP"); ax[0].set_ylim(0, 1.02); ax[0].set_title("Sensitivitas ambang terhadap rasio biaya"); ax[0].legend(frameon=False)
for a in A: ax[0].annotate(f"{a['ambang']:.2f}", (a["rasio_biaya"], a["recall"]), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
ax[1].plot([c["kapasitas"] for c in cap], [c["recall"] for c in cap], "o-", label="Recall")
ax[1].plot([c["kapasitas"] for c in cap], [c["presisi"] for c in cap], "s-", label="Presisi")
ax[1].axhline(yt.mean(), color="grey", ls="--", lw=1, label="Prevalensi churn"); ax[1].set_ylim(0, 1.02)
ax[1].set_xlabel("Kapasitas kampanye (% pelanggan teratas)"); ax[1].set_title("Jika kapasitas retensi terbatas"); ax[1].legend(frameon=False)
fig.tight_layout(); fig.savefig("model/sensitivitas_ambang.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(4.8, 4.4))
ax.plot([0, 1], [0, 1], "--", color="grey", lw=1, label="Kalibrasi sempurna"); ax.plot(mp, fr, "o-", label="Model aplikasi (data uji)")
ax.set_xlabel("Probabilitas prediksi"); ax.set_ylabel("Proporsi churn aktual"); ax.set_title(f"Kurva kalibrasi (ECE = {OUT['B_kalibrasi']['ece']:.3f})")
ax.legend(frameon=False); fig.tight_layout(); fig.savefig("model/kalibrasi.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.4, 4))
w = 0.35; lab = ["Ditandai berisiko", "Recall", "FPR (tidak churn, ditandai)"]
s0, s1 = C["SeniorCitizen"]["0"], C["SeniorCitizen"]["1"]
ax.bar(np.arange(3) - w/2, [s0["ditandai"], s0["recall"], s0["fpr"]], w, label=f"Non-senior (n={s0['n']})")
ax.bar(np.arange(3) + w/2, [s1["ditandai"], s1["recall"], s1["fpr"]], w, label=f"Senior (n={s1['n']})")
ax.set_xticks(range(3)); ax.set_xticklabels(lab); ax.set_ylim(0, 1.05); ax.set_title(f"Disparitas kelompok pada ambang {THR}"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig("model/disparitas_senior.png", dpi=150); plt.close(fig)
print("SELESAI")
