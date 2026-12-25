"""Z çalıştırıcı (v1, 2026-12-24) - Z duyarlılık analizlerinin model eğitimleri ve permütasyonları (tanım: analysis_definitions, "Z TANIMLARI").
Ortak fonksiyonlar: Z_ctv_v1_2026-12-24.py (yeni katlama), Y_ctv (eski katlama, P), Y_calistir (veri, ortak değişkenler), 07 (tohum, permütasyon).

Kullanım:
  python Z_calistir_v1_2026-12-24.py --stage katlama       Z0a: eski katlamanın kat bileşimi (eğitim yok)
  python Z_calistir_v1_2026-12-24.py --stage gercek        Z0b, Z0c, Z2b, Z3a, Z3b, Z4 (20 tekrar) ve Z1 zamanlama modelleri
  python Z_calistir_v1_2026-12-24.py --stage altorneklem   Z2c ve Z6 (100 çekiliş × 20 tekrar)
  python Z_calistir_v1_2026-12-24.py --stage sure          Z3a, Z2b, Z0b permütasyon i = 0 süresi (sonuç saklanmaz)
  python Z_calistir_v1_2026-12-24.py --stage perm [--only Z3a] [--n_z0b 1000]   permütasyonlar (kaldığı yerden sürer)
Tekrar r tohumu M7.SEED + r; permütasyon i: y_p = M7.perm_labels(y, g, i), tekrar tohumu M7.SEED + 900000 + 50 i + r.
Okur:  analysis/YF_ozellik_v1_2026-12-04_features.npz, Y_gercek_ckpt_v1_2026-12-04.jsonl, Z1_zamanlama_v1_2026-12-24_kisiler.csv,
       Y_calistir'in okuduğu dosyalar (participants.tsv, 01 denetim, 02 subject_qc) - yalnız okuma
Yazar: analysis/Z_gercek_ckpt_v1_2026-12-24.jsonl, Z_altorneklem_ckpt_v1_2026-12-24.jsonl, Z<ad>_perm_ckpt_v1_2026-12-24.jsonl,
       Z0a_katlama_v1_2026-12-24.csv, Z_sure_olcum_v1_2026-12-24.csv, Z_calistir_v1_2026-12-24_progress.log
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from pathlib import Path
import argparse, importlib, json, sys, time, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT)); sys.dont_write_bytecode = True
os.environ["PYTHONPATH"] = str(OUT) + os.pathsep + os.environ.get("PYTHONPATH", "")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ZC = importlib.import_module("Z_ctv_v1_2026-12-24")
M7, YC = ZC.M7, ZC.YC
YR = importlib.import_module("Y_calistir_v1_2026-12-04")
D = "v1_2026-12-24"
LOG = OUT / f"Z_calistir_{D}_progress.log"
REAL_CK = OUT / f"Z_gercek_ckpt_{D}.jsonl"
SUB_CK = OUT / f"Z_altorneklem_ckpt_{D}.jsonl"
Y_REAL = OUT / "Y_gercek_ckpt_v1_2026-12-04.jsonl"
TIMING = OUT / "Z1_zamanlama_v2_2026-12-25_kisiler.csv"   # v1 ile history_id dışında aynı (sapmalar 13)
N_JOBS = 15
REPS = M7.REPS
PERM_ORDER = ["Z3a", "Z2b", "Z0b"]
N_DRAW = 100
DRAW_SEED = {"Z2c": 20261224, "Z6": 20261225}
T6, T5 = ["t1", "K1", "A1", "K2", "A2", "K3"], ["K1", "A1", "K2", "A2", "K3"]


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"; print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f: f.write(line + "\n")


def perm_ck(name):
    return OUT / f"{name}_perm_ckpt_{D}.jsonl"


# ---------------------------------------------------------------- veri
def base():
    F = np.load(OUT / "YF_ozellik_v1_2026-12-04_features.npz", allow_pickle=False)
    subs = [str(s) for s in F["subjects"]]; grp = np.array([str(g) for g in F["group"]])
    assert subs == sorted(subs), "kişiler alfabetik değil"
    idx = {s: i for i, s in enumerate(subs)}
    g_of = dict(zip(subs, grp))

    def rows(ss, key="LB_B"):
        return np.concatenate([F[key][4 * idx[s] + np.arange(4)] for s in ss])
    return subs, g_of, rows


def timing_table():
    T = pd.read_csv(TIMING).set_index("subject")
    return T


def spec(ss, X, ylab, nrow=4, tss=None, Xt=None, kind="svc", folding="new", stat="auc", tlab=None):
    """ss: kaynak kişileri (sıra = indeks); ylab: kişi etiketi (0/1) dizisi."""
    n = len(ss); ys = np.asarray(ylab, int)
    d = dict(X=X, y=np.repeat(ys, nrow), g=np.repeat(np.arange(n), nrow), ids=list(ss), y_subj=ys, kind=kind, folding=folding,
             stat=stat, Xt=None, gt=None, tids=None, tlab=tlab)
    if tss is not None:
        d.update(Xt=Xt, gt=np.repeat(np.arange(len(tss)), Xt.shape[0] // len(tss)), tids=list(tss))
    assert d["X"].shape[0] == len(d["y"])
    return d


def build_specs(need_timing=True):
    subs, g_of, rows = base()
    SG = [s for s in subs if g_of[s] == "sg"]; SG2 = [s for s in subs if g_of[s] == "sg2"]; CG = [s for s in subs if g_of[s] == "cg"]
    S111 = sorted(SG + CG)
    assert (len(SG), len(SG2), len(CG)) == (45, 24, 66)
    S = {}
    lab = lambda ss, pos: [int(g_of[s] in pos) for s in ss]
    S["Z0b"] = spec(S111, rows(S111), lab(S111, ("sg",)), tss=SG2, Xt=rows(SG2), stat="auc_T")
    S3 = sorted(SG2 + CG)
    S["Z0c"] = spec(S3, rows(S3), lab(S3, ("sg2",)), tss=SG, Xt=rows(SG))
    Cov = np.repeat(YR.covariates(S111), 4, axis=0); Cov2 = np.repeat(YR.covariates(SG2), 4, axis=0)
    S["Z4"] = spec(S111, np.c_[rows(S111), Cov], lab(S111, ("sg",)), tss=SG2, Xt=np.c_[rows(SG2), Cov2], kind="svc_res", folding="old")
    info = {}
    if need_timing:
        T = timing_table()
        P1 = [s for s in subs if T.loc[s, "pattern"] == 1]
        P1sgcg = sorted([s for s in P1 if g_of[s] in ("sg", "cg")])
        early = [s for s in CG if T.loc[s, "wave"] == "erken"]; late = [s for s in CG if T.loc[s, "wave"] == "geç"]
        S["Z2b"] = spec(P1sgcg, rows(P1sgcg), lab(P1sgcg, ("sg",)))
        S["Z3a"] = spec(CG, rows(CG), [int(s in early) for s in CG])
        src3 = sorted(SG + late); tgt3 = SG2 + early
        S["Z3b"] = spec(src3, rows(src3), lab(src3, ("sg",)), tss=tgt3, Xt=rows(tgt3), tlab=np.r_[np.ones(len(SG2), int), np.zeros(len(early), int)])
        info = dict(P1sg=[s for s in P1sgcg if g_of[s] == "sg"], P1cg=[s for s in P1sgcg if g_of[s] == "cg"], early=early, late=late,
                    SG=SG, SG2=SG2, CG=CG, S111=S111, T=T, g_of=g_of)
    return S, info, rows


# ---------------------------------------------------------------- işler
def _pack(folds):
    out = []
    for d in folds:
        e = dict(fold=int(d["fold"]), src=np.asarray(d["src"]).tolist(), s_src=np.asarray(d["s_src"]).tolist(), best=d["best"])
        if "tgt" in d: e.update(tgt=np.asarray(d["tgt"]).tolist(), s_tgt=np.asarray(d["s_tgt"]).tolist())
        out.append(e)
    return out


def run_folds(sp, seed):
    if sp["folding"] == "old":
        return YC.ctv(sp["X"], sp["y"], sp["g"], seed, sp["kind"], sp["Xt"], sp["gt"])
    return ZC.ctv_new(sp["X"], sp["y"], sp["g"], seed, sp["kind"], sp["Xt"], sp["gt"])


def job_real(name, sp, r):
    t0 = time.time()
    folds = _pack(run_folds(sp, M7.SEED + r))
    return dict(name=name, rep=r, sec=time.time() - t0, folds=folds)


def job_perm(name, sp, i):
    t0 = time.time()
    y, g = sp["y"], sp["g"]
    yp = M7.perm_labels(y, g, i)
    ys_true, ys_perm = ZC.subj_labels(y, g), ZC.subj_labels(yp, g)
    aucs, Ts = [], []
    for r in range(REPS):
        folds = ZC.ctv_new(sp["X"], yp, g, M7.SEED + YC.PERM_BASE + 50 * i + r, sp["kind"], sp["Xt"], sp["gt"])
        aucs.append(YC.subj_auc(folds, ys_perm))
        if sp["stat"] == "auc_T":
            Ts.append(np.mean([YC.fold_auc(d, ys_true == 0, d["s_tgt"]) for d in folds]))
    out = dict(name=name, perm=i, auc=float(np.mean(aucs)), sec=time.time() - t0)
    if Ts: out["T"] = float(np.mean(Ts))
    return out


def job_sub(name, j, ids, sp, r):
    t0 = time.time()
    folds = ZC.ctv_new(sp["X"], sp["y"], sp["g"], M7.SEED + r, "svc")
    return dict(name=name, draw=j, rep=r, subjects=ids, sec=time.time() - t0, folds=_pack(folds))


def done_keys(fn, *keys):
    if not fn.exists(): return set()
    out = set()
    for l in fn.read_text(encoding="utf-8").splitlines():
        if l.strip():
            d = json.loads(l); out.add(tuple(d[k] for k in keys))
    return out


def load_y1a():
    R = {}
    for l in Y_REAL.read_text(encoding="utf-8").splitlines():
        d = json.loads(l)
        if d["name"] == "Y1a": R[d["rep"]] = d["folds"]
    assert sorted(R) == list(range(REPS))
    return R


# ---------------------------------------------------------------- aşamalar
EEG_REAL = ["Z0b", "Z0c", "Z2b", "Z3a", "Z3b", "Z4"]


def timing_specs(info):
    """Z1 zamanlama modelleri: ad -> (kaynak kişileri, etiket, öznitelikler, model, katlama, hedef kişileri)."""
    T, g_of = info["T"], info["g_of"]
    S111, SG2 = info["S111"], info["SG2"]
    P1 = sorted(info["P1sg"] + info["P1cg"])
    lab = lambda ss: np.array([int(g_of[s] == "sg") for s in ss])
    M = {}
    for nm, cols, model in [("svm6", T6, "svm"), ("svm5", T5, "svm"), ("lr6", T6, "lr"), ("lr5", T5, "lr")]:
        M[f"Z1_{nm}_sgcg"] = dict(ss=S111, ys=lab(S111), cols=cols, model=model, folding="y1a", tss=SG2)
        if nm != "svm6":
            M[f"Z1_{nm}_p1"] = dict(ss=P1, ys=lab(P1), cols=cols, model=model, folding="y1a", tss=None)
    M["Z1_svm6_p1_yeni"] = dict(ss=P1, ys=lab(P1), cols=T6, model="svm", folding="new", tss=None)
    CG = info["CG"]
    M["Z1_svm6_dalga_yeni"] = dict(ss=CG, ys=np.array([int(s in info["early"]) for s in CG]), cols=T6, model="svm", folding="new", tss=None)
    s2e = sorted(SG2 + info["early"])
    M["Z1_svm6_sg2erken_yeni"] = dict(ss=s2e, ys=np.array([int(g_of[s] == "sg2") for s in s2e]), cols=T6, model="svm", folding="new", tss=None)
    for v in M.values():
        v["X"] = T.loc[v["ss"], v["cols"]].values.astype(float)
        v["Xt"] = T.loc[v["tss"], v["cols"]].values.astype(float) if v["tss"] else None
    return M


def run_timing(info, done):
    M = timing_specs(info)
    Y1a = load_y1a(); S111 = info["S111"]
    for nm, v in M.items():
        todo = [r for r in range(REPS) if (nm, r) not in done]
        if not todo: continue
        n = len(v["ss"]); g = np.arange(n); make = ZC.search_timing(v["model"])
        gt = np.arange(len(v["tss"])) if v["tss"] else None
        for r in todo:
            t0 = time.time()
            if v["folding"] == "y1a":
                keep = np.array([S111.index(s) for s in v["ss"]])
                outer = ZC.outer_from_saved(Y1a[r], len(S111), keep)
            else:
                outer = ZC.outer_new(v["ys"], M7.SEED + r)
            folds = ZC.ctv_core(v["X"], v["ys"], g, outer, M7.SEED + r, make, v["Xt"], gt)
            with open(REAL_CK, "a", encoding="utf-8") as f:
                f.write(json.dumps(dict(name=nm, rep=r, sec=time.time() - t0, folds=_pack(folds))) + "\n")
        log(f"[gerçek] {nm} bitti ({len(todo)} tekrar)")


def stage_gercek():
    S, info, _ = build_specs()
    log(f"[gerçek] kişi sayıları: " + "; ".join(f"{k} {int(S[k]['y_subj'].sum())}/{int((S[k]['y_subj'] == 0).sum())}"
                                              + (f" hedef {len(S[k]['tids'])}" if S[k]['tids'] else "") for k in EEG_REAL))
    done = done_keys(REAL_CK, "name", "rep")
    tasks = [(k, r) for k in EEG_REAL for r in range(REPS) if (k, r) not in done]
    log(f"[gerçek] EEG: toplam {len(EEG_REAL) * REPS}, checkpoint'te {len([1 for k, r in done if k in EEG_REAL])}, kalan {len(tasks)}")
    t0, n = time.time(), 0
    for res in Parallel(n_jobs=N_JOBS, return_as="generator_unordered")(delayed(job_real)(k, S[k], r) for k, r in tasks):
        with open(REAL_CK, "a", encoding="utf-8") as f: f.write(json.dumps(res) + "\n")
        n += 1
        if n % 20 == 0 or n == len(tasks):
            log(f"[gerçek] {n}/{len(tasks)}; geçen {(time.time() - t0) / 60:.1f} dk")
    run_timing(info, done)
    log(f"[gerçek] bitti; {(time.time() - t0) / 60:.1f} dk")


def draws(name, info):
    rng = np.random.default_rng(DRAW_SEED[name])
    out = []
    for j in range(N_DRAW):
        if name == "Z2c":
            m = len(info["P1cg"]); k = np.sort(rng.choice(66, m, replace=False))
            out.append(sorted(info["P1sg"] + [info["CG"][i] for i in k]))
        else:
            k = np.sort(rng.choice(45, 24, replace=False))
            out.append(sorted([info["SG"][i] for i in k] + info["CG"]))
    return out


def stage_altorneklem():
    _, info, rows = build_specs()
    g_of = info["g_of"]
    done = done_keys(SUB_CK, "name", "draw", "rep")
    tasks = []
    for name in ["Z2c", "Z6"]:
        for j, ss in enumerate(draws(name, info)):
            for r in range(REPS):
                if (name, j, r) not in done: tasks.append((name, j, ss, r))
    log(f"[altörneklem] Z2c: sg {len(info['P1sg'])} sabit + {len(info['P1cg'])}/66 kontrol; Z6: 24/45 sg + 66 kontrol; "
        f"toplam {2 * N_DRAW * REPS}, checkpoint'te {len(done)}, kalan {len(tasks)}")
    cache = {}

    def sp_of(ss):
        key = tuple(ss)
        if key not in cache:
            cache.clear(); cache[key] = spec(ss, rows(ss), [int(g_of[s] in ("sg",)) for s in ss])
        return cache[key]
    t0, n = time.time(), 0
    gen = (delayed(job_sub)(name, j, ss, sp_of(ss), r) for name, j, ss, r in tasks)
    for res in Parallel(n_jobs=N_JOBS, return_as="generator_unordered")(gen):
        with open(SUB_CK, "a", encoding="utf-8") as f: f.write(json.dumps(res) + "\n")
        n += 1
        if n % 100 == 0 or n == len(tasks):
            el = time.time() - t0
            log(f"[altörneklem] {n}/{len(tasks)}; geçen {el / 60:.1f} dk, kalan ~{el / n * (len(tasks) - n) / 60:.1f} dk")
    log(f"[altörneklem] bitti; {(time.time() - t0) / 60:.1f} dk")


def stage_sure():
    S, _, _ = build_specs()
    log(f"[süre] {PERM_ORDER} permütasyon i = 0 aynı anda; sonuç saklanmaz")
    t0 = time.time()
    res = Parallel(n_jobs=N_JOBS)(delayed(job_perm)(k, S[k], 0) for k in PERM_ORDER)
    rows = [dict(analysis=o["name"], sec_per_perm=o["sec"]) for o in res]
    pd.DataFrame(rows).to_csv(OUT / f"Z_sure_olcum_{D}.csv", index=False, encoding="utf-8-sig")
    log(f"[süre] duvar {time.time() - t0:.0f} s; " + "; ".join(f"{r['analysis']} {r['sec_per_perm']:.0f} s" for r in rows))


def stage_perm(only, n_z0b):
    S, _, _ = build_specs()
    N = {"Z3a": 1000, "Z2b": 1000, "Z0b": n_z0b}
    tasks = []
    for k in PERM_ORDER:
        if only and k not in only: continue
        done = {i for _, i in done_keys(perm_ck(k), "name", "perm")}
        todo = [i for i in range(N[k]) if i not in done]
        log(f"[perm] {k}: N = {N[k]}, checkpoint'te {len(done)}, kalan {len(todo)}")
        tasks += [(k, i) for i in todo]
    t0, n = time.time(), 0
    for res in Parallel(n_jobs=N_JOBS, return_as="generator_unordered")(delayed(job_perm)(k, S[k], i) for k, i in tasks):
        with open(perm_ck(res["name"]), "a", encoding="utf-8") as fh: fh.write(json.dumps(res) + "\n")
        n += 1
        if n % 25 == 0 or n == len(tasks):
            el = time.time() - t0
            log(f"[perm] {n}/{len(tasks)}; son {res['name']} {res['perm']}; geçen {el / 3600:.2f} sa, kalan ~{el / n * (len(tasks) - n) / 3600:.2f} sa")
    log(f"[perm] bitti; {(time.time() - t0) / 3600:.2f} sa")


# ---------------------------------------------------------------- Z0a (eğitim yok)
def _fold_counts(y, g, seed):
    """Eski katlama: dış kat başına pozitif kişi sayısı, tek sınıflı dış kat sayısı, tek sınıflı iç (test) kat sayısı."""
    z = np.zeros((len(y), 1)); pos, one_out, one_in = [], 0, 0
    for f, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(z, y, g)):
        ys_te = ZC.subj_labels(y[te], g[te]); pos.append(int(ys_te.sum())); one_out += int(len(np.unique(ys_te)) < 2)
        for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=seed + 17 * f).split(z[tr], y[tr], g[tr]):
            one_in += int(len(np.unique(y[tr][b])) < 2)
    return pos, one_out, one_in


def _perm_counts(y, g, i):
    yp = M7.perm_labels(y, g, i)
    res = [_fold_counts(yp, g, M7.SEED + YC.PERM_BASE + 50 * i + r) for r in range(REPS)]
    P = [p for pos, _, _ in res for p in pos]
    return min(P), max(P), sum(o for _, o, _ in res), sum(n for _, _, n in res), len(P)


def stage_katlama():
    SY, _ = YR.build_specs()
    rows = []
    for fam, N in [("Y1a", 1000), ("Y2", 1000), ("Y3b", 200)]:
        t0 = time.time(); sp = SY[fam]
        R = Parallel(n_jobs=N_JOBS)(delayed(_perm_counts)(sp["y"], sp["g"], i) for i in range(N))
        n_out = sum(r[4] for r in R)
        rows.append(dict(analysis=fam, n_perm=N, n_outer=n_out, n_inner=5 * n_out, pos_min=min(r[0] for r in R), pos_max=max(r[1] for r in R),
                         single_class_outer=sum(r[2] for r in R), single_class_inner=sum(r[3] for r in R)))
        log(f"[Z0a] {fam}: {rows[-1]}; {time.time() - t0:.0f} s")
    # ardışık kimlikler: Y1a 20 gerçek tekrar
    Y1a = load_y1a(); ids = SY["Y1a"]["ids"]; n = len(ids)
    same = tot = 0; same_num = tot_num = 0
    num = np.array([int("".join(c for c in s[4:] if c.isdigit())) for s in ids])
    for r in range(REPS):
        f_of = np.empty(n, int)
        for d in Y1a[r]: f_of[np.array(d["src"])] = d["fold"]
        same += int((f_of[1:] == f_of[:-1]).sum()); tot += n - 1
        adj = np.where(np.diff(num) == 1)[0]
        same_num += int((f_of[adj + 1] == f_of[adj]).sum()); tot_num += len(adj)
    rows.append(dict(analysis="Y1a_gercek_ardisik", n_perm=0, n_outer=5 * REPS, consecutive_pairs=tot, consecutive_same_fold=same,
                     consecutive_rate=same / tot, numeric_consecutive_pairs=tot_num, numeric_consecutive_same_fold=same_num,
                     numeric_consecutive_rate=same_num / tot_num))
    log(f"[Z0a] ardışık (alfabetik sıra) {same}/{tot} = {same / tot:.4f}; kimlik numarası ardışık {same_num}/{tot_num} = {same_num / tot_num:.4f}")
    pd.DataFrame(rows).to_csv(OUT / f"Z0a_katlama_{D}.csv", index=False, encoding="utf-8-sig")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["katlama", "gercek", "altorneklem", "sure", "perm"])
    ap.add_argument("--only", default=""); ap.add_argument("--n_z0b", type=int, default=1000)
    a = ap.parse_args()
    log(f"aşama {a.stage}")
    if a.stage == "katlama": stage_katlama()
    elif a.stage == "gercek": stage_gercek()
    elif a.stage == "altorneklem": stage_altorneklem()
    elif a.stage == "sure": stage_sure()
    else: stage_perm([x for x in a.only.split(",") if x], a.n_z0b)


if __name__ == "__main__":
    main()
