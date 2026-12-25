"""Y çalıştırıcı (v1, 2026-12-04) - Y1, Y2, Y3, Y3b, Y4, Y6, Y8 gerçek çalıştırmaları ve permütasyonları (CTV ile).
Tanım: analysis_definitions, "Y TANIMLARI" (commit f8dd968). Ortak fonksiyonlar: analysis/Y_ctv_v1_2026-12-04.py.

Kullanım:
  python Y_calistir_v1_2026-12-04.py --stage real            gerçek çalıştırmalar (20 tekrar, tohum M7.SEED + r)
  python Y_calistir_v1_2026-12-04.py --stage timing          her ailede permütasyon i = 0'ın süresi (sonuç saklanmaz)
  python Y_calistir_v1_2026-12-04.py --stage perm [--only Y1a,Y2]   permütasyonlar (kaldığı yerden sürer)
Permütasyon i: y_p = M7.perm_labels(y, g, i); tekrar r tohumu M7.SEED + 900000 + 50 i + r (r = 0–19).
Hedef kohortlu ailelerde (Y1a -> sg2; Y3b -> sg) aynı modellerle hedef AUC'si (gerçek held-out cg vs bütün hedef; 07c yöntemi) de hesaplanır.
Okur:  analysis/YF_ozellik_v1_2026-12-04_features.npz, 02_features_v2_..._{channels.csv,subject_qc.csv}, 02_features_v3_..._roi.csv,
       01_data_audit_v2_2026-10-01.csv, v1.0.0/participants.tsv (yalnız okuma)
Yazar: analysis/Y_gercek_ckpt_v1_2026-12-04.jsonl, Y<aile>_perm_ckpt_v1_2026-12-04.jsonl, Y_calistir_v1_2026-12-04_progress.log,
       Y_sure_olcum_v1_2026-12-04.csv
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from pathlib import Path
import argparse, importlib, json, sys, time, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent; ROOT = OUT.parent; DS = ROOT / "v1.0.0"
sys.path.insert(0, str(OUT)); sys.dont_write_bytecode = True
os.environ["PYTHONPATH"] = str(OUT) + os.pathsep + os.environ.get("PYTHONPATH", "")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
M7 = importlib.import_module("07_amplitude_decomp_v1_2026-10-02")
YC = importlib.import_module("Y_ctv_v1_2026-12-04")
STEM = "Y_calistir_v1_2026-12-04"
LOG = OUT / f"{STEM}_progress.log"
REAL_CK = OUT / "Y_gercek_ckpt_v1_2026-12-04.jsonl"
N_JOBS = 15
REPS = M7.REPS
N_PERM = {"Y1a": 1000, "Y2": 1000, "Y1b": 200, "Y1c": 200, "Y1d": 200, "Y1e": 200, "Y3b": 200, "Y4c": 200, "Y8a": 200, "Y8b": 200}
PERM_ORDER = ["Y1a", "Y4c", "Y2", "Y1b", "Y1c", "Y1d", "Y1e", "Y3b", "Y8a", "Y8b"]
BLOCKS = ["A", "B", "C", "D"]


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"; print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f: f.write(line + "\n")


def perm_ck(fam):
    return OUT / f"{fam}_perm_ckpt_v1_2026-12-04.jsonl"


# ---------------------------------------------------------------- veri ve analiz tanımları
def covariates(subs):
    part = pd.read_csv(DS / "participants.tsv", sep="\t").set_index("participant_id")
    aud = pd.read_csv(OUT / "01_data_audit_v2_2026-10-01.csv").query("file=='preprocessed'").set_index("subject")
    qc = pd.read_csv(OUT / "02_features_v2_2026-10-01_subject_qc.csv").set_index("subject")
    t = pd.to_datetime(aud.loc[subs, "rec_datetime"])
    C = np.c_[part.loc[subs, "Age"].values.astype(float), (t.dt.hour + t.dt.minute / 60).values,
              qc.loc[subs, "emg_slope_median_all"].values.astype(float)]
    assert np.isfinite(C).all()
    return C


def build_specs():
    F = np.load(OUT / "YF_ozellik_v1_2026-12-04_features.npz", allow_pickle=False)
    subs = [str(s) for s in F["subjects"]]; grp = np.array([str(g) for g in F["group"]]); ch = [str(c) for c in F["channels"]]
    assert F["chan_order_same"].all()
    idx = {s: i for i, s in enumerate(subs)}

    def rows(key, ss, ep=(0, 1, 2, 3)):
        return np.concatenate([F[key][4 * idx[s] + np.array(ep)] for s in ss])

    S111 = [s for s, g in zip(subs, grp) if g != "sg2"]; SG2 = [s for s, g in zip(subs, grp) if g == "sg2"]
    SG = [s for s, g in zip(subs, grp) if g == "sg"]; CG = [s for s, g in zip(subs, grp) if g == "cg"]
    assert (len(S111), len(SG2), len(SG), len(CG)) == (111, 24, 45, 66)
    g_of = dict(zip(subs, grp))

    def mk(ss, X, nrow, kind="svc", pos=("sg",), tss=None, Xt=None, perm=None, stat="auc"):
        n = len(ss); y_s = np.array([int(g_of[s] in pos) for s in ss])
        d = dict(X=X, y=np.repeat(y_s, nrow), g=np.repeat(np.arange(n), nrow), kind=kind, ids=ss,
                 grp=[g_of[s] for s in ss], y_subj=y_s, Xt=None, gt=None, tids=None, tgrp=None, n_perm=perm, stat=stat)
        if tss is not None:
            d.update(Xt=Xt, gt=np.repeat(np.arange(len(tss)), Xt.shape[0] // len(tss)), tids=tss, tgrp=[g_of[s] for s in tss])
        return d

    LB = rows("LB_B", S111)
    nonC = np.array([not c.startswith("C") for c in ch * 4]); onlyA = np.array([c.startswith("A") for c in ch * 4])
    assert nonC.sum() == 384 and onlyA.sum() == 128
    Cov = np.repeat(covariates(S111), 4, axis=0)
    S = {}
    S["Y1a"] = mk(S111, LB, 4, tss=SG2, Xt=rows("LB_B", SG2), perm=N_PERM["Y1a"], stat="auc_T")
    S["Y1b"] = mk(S111, rows("EP_B", S111, (0, 2)), 2, perm=200)
    S["Y1c"] = mk(S111, rows("EP_B", S111, (1, 3)), 2, perm=200)
    S["Y1d"] = mk(S111, rows("EP_B", S111), 4, perm=200)
    S["Y1e"] = mk(S111, rows("LB_A", S111), 4, perm=200)
    S["Y2"] = mk(subs, rows("LB_B", subs), 4, pos=("sg", "sg2"), perm=N_PERM["Y2"])
    S3 = SG2 + CG
    S["Y3b"] = mk(S3, rows("LB_B", S3), 4, pos=("sg2",), tss=SG, Xt=rows("LB_B", SG), perm=200, stat="auc_T")
    S["Y4a"] = mk(S111, Cov.copy(), 4, kind="lr_only")
    S["Y4b"] = mk(S111, np.c_[LB, Cov], 4, kind="svc_cov")
    S["Y4c"] = mk(S111, np.c_[LB, Cov], 4, kind="svc_res", perm=200)
    S["Y8a"] = mk(S111, LB[:, nonC], 4, perm=200)
    S["Y8b"] = mk(S111, LB[:, onlyA], 4, perm=200)

    # Y6: çözünürlük x sınıflandırıcı x kanal eleme
    chdf = pd.read_csv(OUT / "02_features_v2_2026-10-01_channels.csv", usecols=["subject", "segment", "model", "channel", "excluded"])
    chdf = chdf[(chdf.segment == "full") & (chdf.model == "primary")]
    ex = chdf.pivot(index="subject", columns="channel", values="excluded").loc[S111, ch].values.astype(bool)    # (111, 128)
    EX = np.repeat(ex, 4, axis=0)                                                                               # satır düzeyi
    blk = np.array([c[0] for c in ch])
    LB3 = LB.reshape(len(LB), 4, 128)                                                                           # (satır, bant, kanal)

    def region(L3, keep):
        out = []
        for b in range(4):
            for B in BLOCKS:
                m = (blk == B)[None, :] & keep
                out.append(np.where(m, L3[:, b, :], 0).sum(1) / m.sum(1).clip(min=1) + np.where(m.sum(1) == 0, np.nan, 0))
        return np.column_stack(out)

    def glob(L3, keep):
        return np.column_stack([np.where(keep, L3[:, b, :], 0).sum(1) / keep.sum(1).clip(min=1) + np.where(keep.sum(1) == 0, np.nan, 0)
                                for b in range(4)])

    all_keep = np.ones_like(EX)
    Xch_el = LB.copy(); Xch_el[np.tile(EX, (1, 4))] = np.nan
    feats = {("kanal", "yok"): LB, ("kanal", "var"): Xch_el,
             ("bolge", "yok"): region(LB3, all_keep), ("bolge", "var"): region(LB3, ~EX),
             ("global", "yok"): glob(LB3, all_keep), ("global", "var"): glob(LB3, ~EX)}
    y6_info = dict(n_excluded_per_subject=ex.sum(1), nan_cells={k: int(np.isnan(v).sum()) for k, v in feats.items()})
    for (res, el), X in feats.items():
        for clf in ["svc", "lr"]:
            kind = clf + ("_imp" if el == "var" else "")
            S[f"Y6_{res}_{clf}_{el}"] = mk(S111, X, 4, kind=kind)
    roi = pd.read_csv(OUT / "02_features_v3_2026-10-01_roi.csv")
    roi = roi[(roi.segment == "full") & (roi.model == "primary") & roi.roi.isin(["posterior", "global"])]
    FE = ["rel_delta", "rel_theta", "rel_alpha", "rel_beta", "ap_exponent", "ap_offset", "iaf_fooof"]
    w = roi.pivot(index="subject", columns="roi", values=FE); w.columns = [f"{r}_{f}" for f, r in w.columns]
    S["Y6_ref_roi14_lr"] = mk(S111, w.loc[S111].values.astype(float), 1, kind="lr_imp_ref")
    for k, d in S.items():
        assert d["X"].shape[0] == len(d["y"]) == len(d["g"]), k
    return S, y6_info


# ---------------------------------------------------------------- işler
def _pack(folds):
    out = []
    for d in folds:
        e = dict(fold=d["fold"], src=d["src"].tolist(), s_src=d["s_src"].tolist(), best=d["best"])
        if "tgt" in d: e.update(tgt=d["tgt"].tolist(), s_tgt=d["s_tgt"].tolist())
        out.append(e)
    return out


def job_real(name, X, y, g, kind, Xt, gt, r):
    t0 = time.time()
    folds = YC.ctv(X, y, g, M7.SEED + r, kind, Xt, gt)
    return dict(name=name, rep=r, sec=time.time() - t0, folds=_pack(folds))


def job_perm(name, X, y, g, kind, Xt, gt, stat, i):
    t0 = time.time()
    yp = M7.perm_labels(y, g, i)
    ys_true = pd.Series(y, index=g).groupby(level=0).first().sort_index().values
    ys_perm = pd.Series(yp, index=g).groupby(level=0).first().sort_index().values
    aucs, Ts = [], []
    for r in range(REPS):
        folds = YC.ctv(X, yp, g, M7.SEED + YC.PERM_BASE + 50 * i + r, kind, Xt, gt)
        aucs.append(YC.subj_auc(folds, ys_perm))
        if stat == "auc_T":
            Ts.append(np.mean([YC.fold_auc(d, ys_true == 0, d["s_tgt"]) for d in folds]))
    out = dict(name=name, perm=i, auc=float(np.mean(aucs)), sec=time.time() - t0)
    if Ts: out["T"] = float(np.mean(Ts))
    return out


def _args(d):
    return d["X"], d["y"], d["g"], d["kind"], d["Xt"], d["gt"]


def done_keys(fn, key):
    if not fn.exists(): return set()
    return {(json.loads(l)["name"], json.loads(l)[key]) for l in fn.read_text(encoding="utf-8").splitlines() if l.strip()}


def stage_real(S):
    done = done_keys(REAL_CK, "rep")
    tasks = [(k, r) for k in S for r in range(REPS) if (k, r) not in done]
    log(f"[gerçek] toplam {len(S) * REPS}, checkpoint'te {len(done)}, kalan {len(tasks)}")
    t0, n = time.time(), 0
    for res in Parallel(n_jobs=N_JOBS, return_as="generator_unordered")(delayed(job_real)(k, *_args(S[k]), r) for k, r in tasks):
        with open(REAL_CK, "a", encoding="utf-8") as f: f.write(json.dumps(res) + "\n")
        n += 1
        if n % 40 == 0 or n == len(tasks):
            log(f"[gerçek] {len(done) + n}/{len(S) * REPS}; geçen {(time.time() - t0) / 60:.1f} dk")
    log(f"[gerçek] bitti; {(time.time() - t0) / 60:.1f} dk")


def stage_perm(S, only):
    fams = [f for f in PERM_ORDER if (not only or f in only)]
    tasks = []
    for f in fams:
        done = done_keys(perm_ck(f), "perm")
        todo = [i for i in range(N_PERM[f]) if (f, i) not in done]
        log(f"[perm] {f}: N = {N_PERM[f]}, checkpoint'te {len(done)}, kalan {len(todo)}")
        tasks += [(f, i) for i in todo]
    t0, n = time.time(), 0
    for res in Parallel(n_jobs=N_JOBS, return_as="generator_unordered")(
            delayed(job_perm)(f, *_args(S[f]), S[f]["stat"], i) for f, i in tasks):
        with open(perm_ck(res["name"]), "a", encoding="utf-8") as fh: fh.write(json.dumps(res) + "\n")
        n += 1
        if n % 25 == 0 or n == len(tasks):
            el = time.time() - t0
            log(f"[perm] {n}/{len(tasks)} bitti; geçen {el / 3600:.2f} sa, kalan ~{el / n * (len(tasks) - n) / 3600:.2f} sa")
    log(f"[perm] bitti; {(time.time() - t0) / 3600:.2f} sa")


def stage_timing(S):
    """Her ailede permütasyon i = 0 (20 tekrar); bütün aileler aynı anda (yük altında) ölçülür; sonuç saklanmaz.
    Y9 (permütasyon başına 1 tekrar, 4 hücre) Y9 betiğinden içe aktarılır."""
    Y9 = importlib.import_module("Y9_sizinti_v1_2026-12-04")
    fams = PERM_ORDER
    jobs = [delayed(job_perm)(f, *_args(S[f]), S[f]["stat"], 0) for f in fams] + [delayed(Y9.job_perm_timed)(0)]
    log(f"[süre] {len(jobs)} iş aynı anda (15 işçi)")
    t0 = time.time()
    out = Parallel(n_jobs=N_JOBS)(jobs)
    wall = time.time() - t0
    rows = [dict(family=o["name"], sec_per_perm=o["sec"], n_perm=(N_PERM.get(o["name"], 200))) for o in out]
    pd.DataFrame(rows).to_csv(OUT / "Y_sure_olcum_v1_2026-12-04.csv", index=False, encoding="utf-8-sig")
    log(f"[süre] bitti; duvar {wall:.0f} s; " + "; ".join(f"{r['family']} {r['sec_per_perm']:.0f} s" for r in rows))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True, choices=["real", "perm", "timing"])
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    S, info = build_specs()
    log(f"aşama {a.stage}; {len(S)} analiz tanımı; Y6 NaN hücreleri {info['nan_cells']}; "
        f"kişi başına dışlanan kanal medyanı {np.median(info['n_excluded_per_subject']):.0f} (maks {info['n_excluded_per_subject'].max()})")
    if a.stage == "real": stage_real(S)
    elif a.stage == "timing": stage_timing(S)
    else: stage_perm(S, [x for x in a.only.split(",") if x])


if __name__ == "__main__":
    main()
