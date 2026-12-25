"""Z_ctv (v1, 2026-12-24) - Z duyarlılık analizlerinin ortak fonksiyonları (tanım: analysis_definitions, "Z TANIMLARI").

İçerik
  outer_new(ys, seed)                 : YENİ KATLAMA dış katları (kişi listesinden StratifiedKFold).
  ctv_core(...) / ctv_new(...)        : verilen dış katlarla (kişi indeksleri) her katta modeli eğitir; held-out kaynak kişilerini ve
                                        hedef kohortun bütün kişilerini skorlar. İç katlar dış eğitim kişilerinden
                                        StratifiedKFold(5, shuffle, seed + 17 f); GridSearchCV'ye satır indeksi listesi olarak verilir.
                                        Çıktı biçimi Y_ctv.ctv ile aynı (fold, src, s_src, tgt, s_tgt, best).
  search_eeg(kind)                    : Y_ctv.make_search(kind, .) (cv'si sonradan set_params ile değiştirilir).
  search_timing(model, ...)           : Z1 zamanlama modelleri (SVM / L2 LR; öznitelik seçimi yok).
  joint4(...)                         : Z3b dört AUC (A00, A10, A01, A11) ve ortak çok terimli bootstrap.
  loo_ctv(...)                        : tek kişi değerlendirmeden çıkarılınca S̄, T̄, Δ.
  thr0(...)                           : eşik 0 ölçütleri ve hedefte eşik üstü pay; bootstrap GA.
  gd_block(...)                       : Golden Distance (kaynak, hedef, fark) ve rastgele atama karşılaştırma değeri.
Ortak tanımlar Y_ctv (YC), 07 (M7), Y_rapor (YRP) ve metrics_gd'den içe aktarılır. Bu modül hiçbir dosya yazmaz.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from pathlib import Path
import importlib, json, sys, warnings
import numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, GridSearchCV

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT)); sys.dont_write_bytecode = True
os.environ["PYTHONPATH"] = str(OUT) + os.pathsep + os.environ.get("PYTHONPATH", "")
M7 = importlib.import_module("07_amplitude_decomp_v1_2026-10-02")
YC = importlib.import_module("Y_ctv_v1_2026-12-04")
from metrics_gd import confusion_metrics, golden_distance, GD_METRICS, gd_from_predictions  # noqa: E402

BOOT_SEED, N_BOOT = YC.BOOT_SEED, YC.N_BOOT
LR_C = [0.01, 0.1, 1, 10]


# ---------------------------------------------------------------- katlama
def subj_labels(y, groups):
    """Kişi etiketleri, artan kişi indeksi sırasıyla."""
    return pd.Series(y, index=groups).groupby(level=0).first().sort_index().values


def outer_new(ys, seed):
    """YENİ KATLAMA dış katları: [(eğitim kişileri, test kişileri)], kişi indeksleri artan sırada."""
    n = len(ys)
    return [(np.sort(tr), np.sort(te)) for tr, te in
            StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros((n, 1)), ys)]


def inner_rows(groups_tr, subj_tr, ys_tr, seed_inner):
    """Dış eğitim kişilerinden (artan indeks) iç katlar; X[tr] içindeki satır konumları olarak (eğitim, test) listesi."""
    out = []
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed_inner).split(np.zeros((len(subj_tr), 1)), ys_tr):
        out.append((np.where(np.isin(groups_tr, subj_tr[a]))[0], np.where(np.isin(groups_tr, subj_tr[b]))[0]))
    return out


def search_eeg(kind):
    """P (ve Y'deki diğer türler): Y_ctv.make_search; cv sonradan set_params(cv=...) ile kişi listesinden kurulan iç katlarla değiştirilir."""
    return lambda seed_inner: YC.make_search(kind, seed_inner)


def search_timing(model, n_feat=None):
    """Z1: SimpleImputer(medyan) -> StandardScaler -> SVC(RBF, gamma='scale') C ∈ {0,1; 1; 10}
    ya da -> LogisticRegression(max_iter=10000) C ∈ {0,01; 0,1; 1; 10}. Öznitelik seçimi yok; puanlama AUC."""
    def make(seed_inner):
        if model == "svm":
            pipe, grid = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                                   ("m", SVC(kernel="rbf", gamma="scale"))]), {"m__C": M7.C_GRID}
        elif model == "lr":
            pipe, grid = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                                   ("m", LogisticRegression(max_iter=10000))]), {"m__C": LR_C}
        else:
            raise ValueError(model)
        return GridSearchCV(pipe, grid, scoring="roc_auc", n_jobs=1, cv=None)
    return make


def ctv_core(X, y, groups, outer, seed, make, Xt=None, gt=None):
    """outer: [(eğitim kişileri, test kişileri)] (kişi indeksleri). seed: tekrarın tohumu (iç katlar seed + 17 f).
    make(seed_inner) -> GridSearchCV; cv'si kişi listesinden kurulan iç katlarla değiştirilir."""
    ys = subj_labels(y, groups)
    folds = []
    for f, (tr_s, te_s) in enumerate(outer):
        tr = np.where(np.isin(groups, tr_s))[0]; te = np.where(np.isin(groups, te_s))[0]
        cv = inner_rows(groups[tr], tr_s, ys[tr_s], seed + 17 * f)
        gs = make(seed + 17 * f).set_params(cv=cv).fit(X[tr], y[tr])
        s = pd.Series(gs.decision_function(X[te])).groupby(groups[te]).mean()
        d = dict(fold=f, src=s.index.values.astype(int), s_src=s.values, best=json.dumps(gs.best_params_))
        if Xt is not None:
            st = pd.Series(gs.decision_function(Xt)).groupby(gt).mean()
            d.update(tgt=st.index.values.astype(int), s_tgt=st.values)
        folds.append(d)
    return folds


def ctv_new(X, y, groups, seed, kind="svc", Xt=None, gt=None, make=None):
    """YENİ KATLAMA ile CTV (P için kind = 'svc')."""
    return ctv_core(X, y, groups, outer_new(subj_labels(y, groups), seed), seed, make or search_eeg(kind), Xt, gt)


def outer_from_saved(folds, n_subj, keep=None):
    """Kayıtlı bir tekrarın dış kat üyeliklerinden [(eğitim, test)]; keep verilirse yalnız o kişiler (yeni indekslerle)."""
    te_all = [np.array(d["src"]) for d in sorted(folds, key=lambda d: d["fold"])]
    if keep is None:
        keep = np.arange(n_subj)
    pos = {k: i for i, k in enumerate(keep)}
    out = []
    for te in te_all:
        te2 = np.array(sorted(pos[i] for i in te if i in pos))
        tr2 = np.setdiff1d(np.arange(len(keep)), te2)
        out.append((tr2, te2))
    return out


# ---------------------------------------------------------------- kayıtlı skorlar
def S_of(folds_by_rep, n):
    """(R, n) kaynak kişi skorları."""
    R = len(folds_by_rep)
    S = np.full((R, n), np.nan)
    for r in range(R):
        for d in folds_by_rep[r]:
            S[r, np.array(d["src"])] = d["s_src"]
    assert np.isfinite(S).all()
    return S


def rep_auc(folds_by_rep, ys):
    from sklearn.metrics import roc_auc_score
    S = S_of(folds_by_rep, len(ys))
    return np.array([roc_auc_score(ys, s) for s in S]), S


def auc_ci(S, ys):
    from sklearn.metrics import roc_auc_score
    a = np.array([roc_auc_score(ys, s) for s in S])
    b = YC.boot_rep_mean_auc(S, ys)
    return dict(auc=a.mean(), lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5), rep_min=a.min(), rep_max=a.max(),
                n_pos=int(ys.sum()), n_neg=int((ys == 0).sum()))


# ---------------------------------------------------------------- dört AUC (Z3b)
def _gmat(sn, sp):
    return (sp[None, :] > sn[:, None]) + 0.5 * (sp[None, :] == sn[:, None])


def joint4(folds_by_rep, ys, tlab, n_boot=N_BOOT, seed=BOOT_SEED):
    """ys: kaynak kişi etiketleri (1 = sg, 0 = geç kontrol); tlab: hedef etiketleri (1 = sg2, 0 = erken kontrol), hedef sırası.
    A00: held-out sg vs held-out geç; A10: bütün sg2 vs held-out geç; A01: held-out sg vs bütün erken; A11: bütün sg2 vs bütün erken.
    Bootstrap: her yinelemede sırayla sg, geç kontrol, sg2, erken kontrol için rng.multinomial(n, 1/n); aynı ağırlıklar bütün katlarda;
    dört AUC'den biri hesaplanamayan kat o yinelemede dördünde de dışarıda kalır."""
    pos, neg = np.where(ys == 1)[0], np.where(ys == 0)[0]
    tp, tn = np.where(tlab == 1)[0], np.where(tlab == 0)[0]
    pp, pn = {s: i for i, s in enumerate(pos)}, {s: i for i, s in enumerate(neg)}
    F = []
    for r in sorted(folds_by_rep):
        for d in folds_by_rep[r]:
            src = np.array(d["src"]); s = np.array(d["s_src"]); st = np.array(d["s_tgt"])
            assert list(d["tgt"]) == list(range(len(tlab)))
            mp, mn = ys[src] == 1, ys[src] == 0
            F.append(dict(ip=np.array([pp[i] for i in src[mp]], int), sp=s[mp], ineg=np.array([pn[i] for i in src[mn]], int), sn=s[mn],
                          stp=st[tp], stn=st[tn]))
    for e in F:
        e["G"] = dict(A00=_gmat(e["sn"], e["sp"]), A10=_gmat(e["sn"], e["stp"]), A01=_gmat(e["stn"], e["sp"]), A11=_gmat(e["stn"], e["stp"]))
    keys = ["A00", "A10", "A01", "A11"]
    pt = {k: np.mean([e["G"][k].mean() for e in F]) for k in keys}
    rng = np.random.default_rng(seed)
    B = np.empty((n_boot, 4)); skipped = 0
    for b in range(n_boot):
        wp = rng.multinomial(len(pos), np.full(len(pos), 1 / len(pos))).astype(float)
        wn = rng.multinomial(len(neg), np.full(len(neg), 1 / len(neg))).astype(float)
        wtp = rng.multinomial(len(tp), np.full(len(tp), 1 / len(tp))).astype(float)
        wtn = rng.multinomial(len(tn), np.full(len(tn), 1 / len(tn))).astype(float)
        vals = []
        for e in F:
            a, c = wn[e["ineg"]], wp[e["ip"]]
            pairs = dict(A00=(a, c), A10=(a, wtp), A01=(wtn, c), A11=(wtn, wtp))
            v = []
            for k in keys:
                u, w = pairs[k]; den = u.sum() * w.sum()
                v.append(u @ e["G"][k] @ w / den if den > 0 else np.nan)
            if np.isnan(v).any():
                skipped += 1; continue
            vals.append(v)
        B[b] = np.mean(vals, axis=0)
    out = {}
    for j, k in enumerate(keys):
        out[k] = (pt[k], *np.percentile(B[:, j], [2.5, 97.5]))
    for k in ["A10", "A01", "A11"]:
        j = keys.index(k); d = B[:, 0] - B[:, j]
        out[f"A00-{k}"] = (pt["A00"] - pt[k], *np.percentile(d, [2.5, 97.5]))
    out["n_folds"] = len(F); out["boot_skipped_folds"] = skipped
    return out


# ---------------------------------------------------------------- tek kişi çıkarma (Z5a)
def _folds_ctv(folds_by_rep, ys):
    pos, neg = np.where(ys == 1)[0], np.where(ys == 0)[0]
    pp, pn = {s: i for i, s in enumerate(pos)}, {s: i for i, s in enumerate(neg)}
    F = []
    for r in sorted(folds_by_rep):
        for d in folds_by_rep[r]:
            src = np.array(d["src"]); s = np.array(d["s_src"]); tg = np.array(d["s_tgt"])
            mp, mn = ys[src] == 1, ys[src] == 0
            F.append((np.array([pn[i] for i in src[mn]], int), s[mn], np.array([pp[i] for i in src[mp]], int), s[mp], tg))
    return F, pos, neg


def ctv_point(F, wn, wp, wt):
    """Ağırlıklı S̄ ve T̄ (ağırlık toplamı 0 olan kat dışarıda kalır)."""
    sv, tv = [], []
    for ni, sn, pi, sp, tg in F:
        a, c = wn[ni], wp[pi]
        ds, dt = a.sum() * c.sum(), a.sum() * wt.sum()
        sv.append(a @ _gmat(sn, sp) @ c / ds if ds > 0 else np.nan)
        tv.append(a @ _gmat(sn, tg) @ wt / dt if dt > 0 else np.nan)
    return np.nanmean(sv), np.nanmean(tv)


def loo_ctv(folds_by_rep, ys, nt):
    """Her kişi (kaynak: indeks 0..n-1; hedef: 0..nt-1) tek tek değerlendirmeden çıkarılır (ağırlık 0). Döner: DataFrame."""
    F, pos, neg = _folds_ctv(folds_by_rep, ys)
    rows = []
    for role, n in [("kaynak", len(ys)), ("hedef", nt)]:
        for i in range(n):
            wn, wp, wt = np.ones(len(neg)), np.ones(len(pos)), np.ones(nt)
            if role == "kaynak":
                if ys[i] == 1: wp[list(pos).index(i)] = 0
                else: wn[list(neg).index(i)] = 0
            else:
                wt[i] = 0
            S, T = ctv_point(F, wn, wp, wt)
            rows.append(dict(role=role, index=i, S_bar=S, T_bar=T, Delta=S - T))
    return pd.DataFrame(rows)


def loo_summary(df, roles=("kaynak", "hedef")):
    d = df[df.role.isin(roles)]
    out = {}
    for k in ["S_bar", "T_bar", "Delta"]:
        i, j = d[k].idxmin(), d[k].idxmax()
        out[k] = dict(min=d.loc[i, k], min_role=d.loc[i, "role"], min_index=int(d.loc[i, "index"]),
                      max=d.loc[j, k], max_role=d.loc[j, "role"], max_index=int(d.loc[j, "index"]))
    return out


# ---------------------------------------------------------------- eşik 0 (Z5b) ve GD (Z5c)
def _wcm(s_pos, w_pos, s_neg, w_neg):
    """Ağırlıklı karışıklık sayıları (eşik 0; pozitif tahmin = skor > 0)."""
    tp = float(w_pos @ (s_pos > 0)); fn = float(w_pos.sum() - tp)
    tn = float(w_neg @ (s_neg <= 0)); fp = float(w_neg.sum() - tn)
    return tp, fp, tn, fn


def _gd(tp, fp, tn, fn):
    m = confusion_metrics(tp, fp, tn, fn)
    return golden_distance([m[k] for k in GD_METRICS])["gd"]


def thr0_gd(S, ys, folds_by_rep, nt, n_boot=N_BOOT, seed=BOOT_SEED):
    """S: (R, n) Y1a kaynak skorları; ys kişi etiketleri; folds_by_rep: hedef skorlu katlar (nt hedef kişi, hepsi pozitif sayılır).
    Z5b: duyarlılık, özgüllük, BA, yanlış sınıflanan kişi sayısı (tekrar ortalaması); hedefte eşik üstü pay (kat ortalaması).
    Z5c: GD kaynak (tekrar ortalaması), GD hedef (tekrar r: duyarlılık = katların hedef eşik üstü paylarının ortalaması;
         özgüllük = aynı tekrarın kaynak negatiflerinden; TP, FN, TN, FP nt ve n_neg kişi üzerinden), fark (hedef − kaynak).
    GA: rng = default_rng(seed); her yinelemede rng.choice önce pozitif sonra negatif; hedef için ayrı, yeniden başlatılan rng."""
    ip, ineg = np.where(ys == 1)[0], np.where(ys == 0)[0]
    R = S.shape[0]; npos, nneg = len(ip), len(ineg)
    T = [np.array([np.array(d["s_tgt"]) for d in sorted(folds_by_rep[r], key=lambda d: d["fold"])]) for r in sorted(folds_by_rep)]  # R x (5, nt)

    def stats(wp, wn, wt):
        sen = np.array([(wp @ (S[r, ip] > 0)) / wp.sum() for r in range(R)])
        spe = np.array([(wn @ (S[r, ineg] <= 0)) / wn.sum() for r in range(R)])
        mis = np.array([wp @ (S[r, ip] <= 0) + wn @ (S[r, ineg] > 0) for r in range(R)])
        tsh_rep = np.array([np.mean([(wt @ (Tr[f] > 0)) / wt.sum() for f in range(Tr.shape[0])]) for Tr in T])
        tsh_fold = np.concatenate([[(wt @ (Tr[f] > 0)) / wt.sum() for f in range(Tr.shape[0])] for Tr in T])
        gd_s = np.mean([_gd(*_wcm(S[r, ip], wp, S[r, ineg], wn)) for r in range(R)])
        gd_t = []
        for r in range(R):
            TP = tsh_rep[r] * wt.sum(); FN = wt.sum() - TP
            TN = spe[r] * wn.sum(); FP = wn.sum() - TN
            gd_t.append(_gd(TP, FP, TN, FN))
        gd_t = np.mean(gd_t)
        return dict(Sensitivity=sen.mean(), Specificity=spe.mean(), BA=np.mean((sen + spe) / 2), n_misclassified=mis.mean(),
                    tgt_above0=tsh_fold.mean(), GD_src=gd_s, GD_tgt=gd_t, GD_diff=gd_t - gd_s)

    pt = stats(np.ones(npos), np.ones(nneg), np.ones(nt))
    rng = np.random.default_rng(seed); rng_t = np.random.default_rng(seed)
    B = []
    for b in range(n_boot):
        wp = np.bincount(rng.choice(npos, npos), minlength=npos).astype(float)
        wn = np.bincount(rng.choice(nneg, nneg), minlength=nneg).astype(float)
        wt = np.bincount(rng_t.choice(nt, nt), minlength=nt).astype(float)
        B.append(stats(wp, wn, wt))
    B = pd.DataFrame(B)
    out = {k: (pt[k], *np.percentile(B[k], [2.5, 97.5])) for k in pt}
    # nokta değer denetimi: Y_ctv.extra_metrics ile aynı tanım
    em = YC.extra_metrics(S, ys)
    out["_check_extra_metrics"] = max(abs(em["Sensitivity"] - pt["Sensitivity"]), abs(em["Specificity"] - pt["Specificity"]),
                                      abs(em["BA"] - pt["BA"]), abs(em["GD"] - pt["GD_src"]))
    return out


def gd_random(n_pos, n_neg):
    """Herkese yarı yarıya rastgele etiket: beklenen TP = n_pos/2, FN = n_pos/2, TN = n_neg/2, FP = n_neg/2."""
    return _gd(n_pos / 2, n_neg / 2, n_neg / 2, n_pos / 2)
