"""Y_ctv (v1, 2026-12-04) - Y analizlerinin ortak modülü (tanım: analysis_definitions, "Y TANIMLARI", commit f8dd968).

İçerik
  make_search(kind, seed_inner)  : pipeline + iç GridSearchCV. "svc" = M7.nested'deki P'nin aynısı.
  ctv(...)                       : her dış katta P'yi eğitir; held-out kaynak kişilerini ve hedef kohortun bütün kişilerini skorlar.
                                   Dış StratifiedGroupKFold(5, shuffle, seed); iç StratifiedGroupKFold(5, shuffle, seed + 17 f)
                                   (M7.nested / M7C.transfer ile aynı katlama). Kişi skoru = satır karar değerlerinin ortalaması.
  ctv_table(...)                 : kat no, kişi kimliği, grup, rol (kaynak/hedef), skor tablosu.
  subj_auc, fold_auc, wauc       : AUC yardımcıları (wauc: 07g'deki ağırlıklı Mann-Whitney AUC formülü).
  boot_rep_mean_auc(...)         : sınıf içi tabakalı kişi bootstrap'ı; her yinelemede 20 tekrarın AUC'si aynı yeniden örneklemle.
  extra_metrics(...)             : dengeli doğruluk, duyarlılık, özgüllük, F1, GD (eşik 0; pozitif = suçlu).
Bu modül hiçbir dosya yazmaz.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from pathlib import Path
import importlib, json, sys, warnings
import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent; ROOT = OUT.parent; DS = ROOT / "v1.0.0"
sys.path.insert(0, str(OUT)); sys.dont_write_bytecode = True
os.environ["PYTHONPATH"] = str(OUT) + os.pathsep + os.environ.get("PYTHONPATH", "")
M7 = importlib.import_module("07_amplitude_decomp_v1_2026-10-02")
from metrics_gd import gd_from_predictions  # noqa: E402

DATE = "2026-12-04"
LR_C = [0.01, 0.1, 1, 10]
N_COV = 3
PERM_BASE = 900000            # permütasyon tohumu: M7.SEED + 900000 + 50 i + r
BOOT_SEED, N_BOOT = 20261204, 2000


# ---------------------------------------------------------------- dönüştürücüler
class Residualizer(BaseEstimator, TransformerMixin):
    """Y4c: son n_cov sütun karıştırıcıdır. fit: eğitim verisindeki kontrollerde (y == 0) her öznitelik için
    öznitelik ~ 1 + karıştırıcılar OLS; transform: katsayılar bütün satırlara uygulanır, artıklar döner (karıştırıcılar düşer)."""
    def __init__(self, n_cov=N_COV):
        self.n_cov = n_cov

    def fit(self, X, y):
        m = np.asarray(y) == 0
        F, C = X[m, :-self.n_cov], X[m, -self.n_cov:]
        self.beta_ = np.linalg.lstsq(np.c_[np.ones(len(C)), C], F, rcond=None)[0]
        return self

    def transform(self, X):
        F, C = X[:, :-self.n_cov], X[:, -self.n_cov:]
        return F - np.c_[np.ones(len(C)), C] @ self.beta_


class EEGSelect(BaseEstimator, TransformerMixin):
    """Y4b: SelectKBest(f_classif, k) yalnız EEG sütunlarında; son n_cov sütun (karıştırıcılar) her zaman modele girer."""
    def __init__(self, k=10, n_cov=N_COV):
        self.k, self.n_cov = k, n_cov

    def fit(self, X, y):
        self.sel_ = SelectKBest(f_classif, k=self.k).fit(X[:, :-self.n_cov], y)
        return self

    def transform(self, X):
        return np.c_[self.sel_.transform(X[:, :-self.n_cov]), X[:, -self.n_cov:]]


def _svc():
    return SVC(kernel="rbf", gamma="scale")


def _lr():
    return LogisticRegression(C=1.0, max_iter=10000)          # L2 (varsayılan ceza)


def make_search(kind, seed_inner):
    """kind: svc (P), svc_imp, lr, lr_imp, lr_only (Y4a), svc_cov (Y4b), svc_res (Y4c), lr_imp_ref (Y6 referans)."""
    imp = [("imp", SimpleImputer(strategy="median"))]
    sk = {"sel__k": M7.K_GRID}
    if kind == "svc":
        steps, grid = [("sc", StandardScaler()), ("sel", SelectKBest(f_classif)), ("m", _svc())], {"sel__k": M7.K_GRID, "m__C": M7.C_GRID}
    elif kind == "svc_imp":
        steps, grid = imp + [("sc", StandardScaler()), ("sel", SelectKBest(f_classif)), ("m", _svc())], {**sk, "m__C": M7.C_GRID}
    elif kind == "lr":
        steps, grid = [("sc", StandardScaler()), ("sel", SelectKBest(f_classif)), ("m", _lr())], {**sk, "m__C": LR_C}
    elif kind in ("lr_imp", "lr_imp_ref"):
        steps, grid = imp + [("sc", StandardScaler()), ("sel", SelectKBest(f_classif)), ("m", _lr())], {**sk, "m__C": LR_C}
    elif kind == "lr_only":
        steps, grid = [("sc", StandardScaler()), ("m", _lr())], {"m__C": LR_C}
    elif kind == "svc_cov":
        steps, grid = [("sc", StandardScaler()), ("sel", EEGSelect()), ("m", _svc())], {**sk, "m__C": M7.C_GRID}
    elif kind == "svc_res":
        steps, grid = [("res", Residualizer()), ("sc", StandardScaler()), ("sel", SelectKBest(f_classif)), ("m", _svc())], \
                      {**sk, "m__C": M7.C_GRID}
    else:
        raise ValueError(kind)
    return GridSearchCV(Pipeline(steps), grid, scoring="roc_auc", n_jobs=1,
                        cv=StratifiedGroupKFold(5, shuffle=True, random_state=seed_inner))


# ---------------------------------------------------------------- CTV
def ctv(X, y, groups, seed, kind="svc", Xt=None, gt=None):
    """groups: kaynak satırlarının kişi indeksi (tam sayı). Xt/gt: hedef kohort satırları ve kişi indeksleri (yoksa None).
    Döner: kat listesi; her kat dict(fold, src, s_src, tgt, s_tgt, best). src/tgt artan kişi indeksleri."""
    folds = []
    for f, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups)):
        gs = make_search(kind, seed + 17 * f).fit(X[tr], y[tr], groups=groups[tr])
        s = pd.Series(gs.decision_function(X[te])).groupby(groups[te]).mean()
        d = dict(fold=f, src=s.index.values.astype(int), s_src=s.values, best=json.dumps(gs.best_params_))
        if Xt is not None:
            st = pd.Series(gs.decision_function(Xt)).groupby(gt).mean()
            d.update(tgt=st.index.values.astype(int), s_tgt=st.values)
        folds.append(d)
    return folds


def ctv_table(folds, src_ids, src_grp, tgt_ids=None, tgt_grp=None, rep=None):
    rows = []
    for d in folds:
        for i, s in zip(d["src"], d["s_src"]):
            rows.append(dict(rep=rep, fold=d["fold"], role="kaynak", subject=src_ids[i], group=src_grp[i], score=s))
        if "tgt" in d:
            for i, s in zip(d["tgt"], d["s_tgt"]):
                rows.append(dict(rep=rep, fold=d["fold"], role="hedef", subject=tgt_ids[i], group=tgt_grp[i], score=s))
    return pd.DataFrame(rows)


def rep_scores(folds, n_subj):
    """Bir tekrarın bütün dış katlarından kişi skoru vektörü (kaynak)."""
    s = np.full(n_subj, np.nan)
    for d in folds:
        s[d["src"]] = d["s_src"]
    assert np.isfinite(s).all()
    return s


def subj_auc(folds, y_subj):
    return roc_auc_score(y_subj, rep_scores(folds, len(y_subj)))


def fold_auc(d, neg_mask_subj, pos_scores):
    """Kat AUC'si: held-out kaynak kişilerinden neg_mask'takiler (negatif) vs pos_scores (pozitif)."""
    m = neg_mask_subj[d["src"]]
    s_neg = d["s_src"][m]
    return roc_auc_score(np.r_[np.zeros(len(s_neg)), np.ones(len(pos_scores))], np.r_[s_neg, pos_scores])


def wauc(s_neg, w_neg, s_pos, w_pos):
    """07g ağırlıklı Mann-Whitney AUC: ΣΣ w_i w_j [1(s_j > s_i) + ½ 1(s_j = s_i)] / (Σw_i Σw_j)."""
    W = w_neg.sum() * w_pos.sum()
    if W == 0:
        return np.nan
    gt = (s_pos[None, :] > s_neg[:, None]) + 0.5 * (s_pos[None, :] == s_neg[:, None])
    return float(w_neg @ gt @ w_pos) / W


# ---------------------------------------------------------------- bootstrap ve metrikler
def _cmp(S, ip, ineg):
    """S: (R, n) -> (R, n_pos, n_neg) karşılaştırma tensörü."""
    sp, sn = S[:, ip], S[:, ineg]
    return (sp[:, :, None] > sn[:, None, :]) + 0.5 * (sp[:, :, None] == sn[:, None, :])


def boot_rep_mean_auc(S, y, n_boot=N_BOOT, seed=BOOT_SEED):
    """S: (R, n) tekrar başına kişi skorları; y: (n,). Sınıf içi tabakalı kişi bootstrap'ı (rng.choice, önce pozitif sonra negatif).
    Döner: (n_boot,) tekrar ortalaması AUC dağılımı."""
    rng = np.random.default_rng(seed)
    ip, ineg = np.where(y == 1)[0], np.where(y == 0)[0]
    G = _cmp(S, ip, ineg)
    out = np.empty(n_boot)
    for b in range(n_boot):
        wp = np.bincount(rng.choice(len(ip), len(ip)), minlength=len(ip)).astype(float)
        wn = np.bincount(rng.choice(len(ineg), len(ineg)), minlength=len(ineg)).astype(float)
        out[b] = np.mean(np.einsum("i,rij,j->r", wp, G, wn)) / (len(ip) * len(ineg))
    return out


def boot_paired_diff(S1, y1, S2, y2, n_boot=N_BOOT, seed=BOOT_SEED):
    """Aynı kişiler (aynı sıra) üzerinde iki modelin tekrar ortalaması AUC'si; aynı yeniden örneklemle fark (S1 - S2)."""
    assert (y1 == y2).all()
    rng = np.random.default_rng(seed)
    ip, ineg = np.where(y1 == 1)[0], np.where(y1 == 0)[0]
    G1, G2 = _cmp(S1, ip, ineg), _cmp(S2, ip, ineg)
    out = np.empty(n_boot)
    for b in range(n_boot):
        wp = np.bincount(rng.choice(len(ip), len(ip)), minlength=len(ip)).astype(float)
        wn = np.bincount(rng.choice(len(ineg), len(ineg)), minlength=len(ineg)).astype(float)
        a1 = np.mean(np.einsum("i,rij,j->r", wp, G1, wn)); a2 = np.mean(np.einsum("i,rij,j->r", wp, G2, wn))
        out[b] = (a1 - a2) / (len(ip) * len(ineg))
    return out


def extra_metrics(S, y):
    """S: (R, n). Tekrar başına eşik 0 metrikleri, ortalaması; ayrıca ortalama skordan AUC."""
    rows = []
    for s in S:
        g = gd_from_predictions(y, (s > 0).astype(int))
        rows.append(dict(BA=balanced_accuracy_score(y, s > 0), Sensitivity=g["Sensitivity"], Specificity=g["Specificity"],
                         F1=g["F1"], ACC=g["ACC"], GD=g["gd_gd"]))
    m = pd.DataFrame(rows).mean().to_dict()
    m["auc_meanscore"] = roc_auc_score(y, S.mean(0))
    return m


def p_perm(null, obs):
    null = np.asarray(null)
    return (np.sum(null >= obs) + 1) / (len(null) + 1)
