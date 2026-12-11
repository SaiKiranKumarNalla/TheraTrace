"""(a) Redundancy reduction + volume adjustment, (c) disease classification (FDG only, patient-grouped CV).
Input: radiomics.csv (lesions >=100 native voxels, E13). Output: printed tables + docs/radiomics_results.json."""
import json, sys, numpy as np, pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, "src"); from petct.split import patient_id

R = pd.read_csv("/tmp/claude-501/radiomics_ok.csv")
feats = [c for c in R.columns if c.startswith("original_") and R[c].dtype != object]
X = R[feats].astype(float)
X = X.loc[:, X.std() > 1e-9]                                   # drop constant features
X = X.loc[:, X.isna().mean() < 0.01].fillna(X.median())

# ---------- (a1) redundancy: cluster features on |Spearman rho|, cut at rho = 0.9 ----------
C = X.corr("spearman").abs().fillna(0).values
D = 1 - C; np.fill_diagonal(D, 0)
cl = fcluster(linkage(squareform(D, checks=False), "average"), t=0.1, criterion="distance")
vol = R.volume_ml
reps = []
for k in np.unique(cl):                                        # representative = member least correlated with volume
    members = X.columns[cl == k]
    r = X[members].corrwith(vol, method="spearman").abs()
    reps.append(r.idxmin())
print(f"(a1) features: {X.shape[1]} -> {len(reps)} clusters at |rho|<=0.9")

# ---------- (a2) volume adjustment: residual of rank(feature) ~ log(volume) (+ PSMA flag kept separate) ----------
logv = np.log(vol)
def resid(y):
    yr = stats.rankdata(y); b = np.polyfit(logv, yr, 1); return yr - np.polyval(b, logv)
res = pd.DataFrame({f: resid(X[f]) for f in reps}, index=X.index)
fdg = R.tracer == "fdg"
rows = []
for f in reps:
    raw_rho = abs(stats.spearmanr(X[f], vol).correlation)
    g = [res.loc[fdg & (R.group == d), f] for d in ["Lung Cancer", "Lymphoma", "Melanoma"]]
    H, p = stats.kruskal(*g); n = sum(len(x) for x in g); eps2 = (H - 2) / (n - 3)   # epsilon^2 effect size
    rows.append((f.replace("original_", ""), round(raw_rho, 2), round(eps2, 3), p))
T = pd.DataFrame(rows, columns=["feature", "|rho| vol", "eps2 (FDG diseases, vol-adjusted)", "p"]).sort_values("eps2 (FDG diseases, vol-adjusted)", ascending=False)
q = T.p.rank(method="first") / len(T)
T["p_fdr<0.05"] = (T.p.sort_values().values <= 0.05 * np.arange(1, len(T) + 1) / len(T)).any() and (T.p <= 0.05 * T.p.rank() / len(T))
print("\n(a2) top volume-adjusted differences between FDG diseases:"); print(T.head(10).to_string(index=False))
print("features with eps2 >= 0.06 (medium effect):", int((T.iloc[:, 2] >= 0.06).sum()), "of", len(T))

# ---------- (c) classification: FDG lung vs lymphoma vs melanoma ----------
F = R[fdg].reset_index(drop=True); y = F.group.values; groups = F.case_id.map(patient_id).values
sets = {"SUVmax + volume": ["original_firstorder_Maximum", "original_shape_MeshVolume"],
        "reduced radiomics": reps}
models = {"logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.3, class_weight="balanced")),
          "random forest": lambda: RandomForestClassifier(400, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=42)}
cv = StratifiedGroupKFold(5, shuffle=True, random_state=42)
out = {}
for sname, cols in sets.items():
    Xs = F[cols].astype(float).fillna(F[cols].median())
    Xs = np.log1p(Xs.clip(lower=0)) if sname == "SUVmax + volume" else Xs
    for mname, mk in models.items():
        P = np.zeros((len(F), 3)); classes = None
        for tr, te in cv.split(Xs, y, groups):
            m = mk().fit(Xs.iloc[tr], y[tr]); P[te] = m.predict_proba(Xs.iloc[te]); classes = m.classes_
        pred = classes[P.argmax(1)]
        les = (balanced_accuracy_score(y, pred), roc_auc_score(y, P, multi_class="ovr", average="macro"))
        # study level: average lesion probabilities per study
        S = pd.DataFrame(P, columns=classes).assign(case=F.case_id, y=y).groupby("case").agg({**{c: "mean" for c in classes}, "y": "first"})
        sp = S[classes].values.argmax(1)
        st = (balanced_accuracy_score(S.y, classes[sp]), roc_auc_score(S.y, S[classes].values, multi_class="ovr", average="macro"))
        out[f"{sname} | {mname}"] = {"lesion_bacc": round(les[0], 3), "lesion_auc": round(les[1], 3), "study_bacc": round(st[0], 3), "study_auc": round(st[1], 3), "n_studies": len(S)}
        if sname == "reduced radiomics" and mname == "random forest":
            cm = pd.DataFrame(confusion_matrix(S.y, classes[sp], labels=classes), index=classes, columns=classes)
print("\n(c) FDG disease classification, 5-fold patient-grouped CV (chance bAcc = 0.333, AUC = 0.5):")
print(pd.DataFrame(out).T.to_string())
print("\nStudy-level confusion (reduced radiomics, RF; rows = truth):"); print(cm.to_string())
json.dump({"n_features_in": int(X.shape[1]), "n_reps": len(reps), "reps": reps, "adjusted": T.head(15).to_dict("records"), "classification": out}, open("docs/radiomics_results.json", "w"), indent=1, default=str)
