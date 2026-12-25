"""Y-F (v1, 2026-12-04) - öznitelikler ve doğrulama (tanım: analysis_definitions, "Y TANIMLARI" / Y-F, commit f8dd968).

1) Öznitelikler: S135 uzun blok B (07de.longblock_B, içe aktarılır) ve A (log10 mutlak bant gücü; 07de'de A fonksiyonu yok,
   aynı kesit/Welch/bantlarla bu betikte hesaplanır, formül 07.subject_features'taki A); S111 + sg2 24 epok A ve B
   (07.subject_features, içe aktarılır). Kanal adları her kişinin preprocessed .set dosyasından (Y7 için sıra kontrolü).
2) Öznitelik doğrulaması: kayıtlı npz'lerle ortak kişilerde en büyük |fark| <= 1e-10, değilse betik durur.
3) Yöntem doğrulaması: CTV (Y_ctv.ctv, kind="svc") 07e'nin 100 kişisi (kayıtlı 07de uzun blok npz, 07 sırası) ve hedef 07f'nin
   24 sg2'si (kayıtlı 07f npz) ile, tohum M7.SEED + r. (1) kat transfer AUC = 07f ckpt_tr_real auc_sg2_24 (|fark| <= 1e-12; değilse betik durur);
   (2) tekrar kişi AUC'si = 07de ckpt_real 07e (|fark| <= 1e-12).
Okur:  v1.0.0 (yalnız okuma: preprocessed ve acq-epochs .set, participants.tsv), analysis/02_features_v2_..._psd_full.npz (kişi listesi),
       01_data_audit_v2, 07_..._features.npz, 07de_..._{longblock_features,sg2_features,ckpt_real}, 07f_..._{sg2_longblock_features,ckpt_tr_real}
Yazar: analysis/YF_ozellik_v1_2026-12-04_{features.npz,progress.log,verify_features.csv,verify_method.csv}, analysis/YF_dogrulama_v1_2026-12-04.md
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from pathlib import Path
import importlib, json, sys, time, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.io import loadmat
from scipy.signal import welch

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent; ROOT = OUT.parent; DS = ROOT / "v1.0.0"
sys.path.insert(0, str(OUT)); sys.dont_write_bytecode = True
os.environ["PYTHONPATH"] = str(OUT) + os.pathsep + os.environ.get("PYTHONPATH", "")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
M7 = importlib.import_module("07_amplitude_decomp_v1_2026-10-02")
M2 = importlib.import_module("02_features_v2_2026-10-01")
MDE = importlib.import_module("07de_transfer_longblock_v1_2026-10-02")
YC = importlib.import_module("Y_ctv_v1_2026-12-04")
STEM = "YF_ozellik_v1_2026-12-04"
LOG = OUT / f"{STEM}_progress.log"
FEAT = OUT / f"{STEM}_features.npz"
REPORT = OUT / "YF_dogrulama_v1_2026-12-04.md"
TOL_F, TOL_M = 1e-10, 1e-12
SHORT = ["sub-1009sg", "sub-1013sg", "sub-1020sg", "sub-1021sg", "sub-1084sg2"]


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"; print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f: f.write(line + "\n")


def longblock_A(sub):
    """07de.longblock_B ile aynı kesit ve Welch; A = log10 mutlak bant gücü (07.subject_features formülü). Sütun = bant*128 + kanal."""
    x, sr, labels, meta = M2.load_block(sub)
    n = x.shape[1] // MDE.N_SEG
    assert n * MDE.N_SEG == x.shape[1] == int(round(465 * sr)), (sub, x.shape)
    rows = []
    for s in range(MDE.N_SEG):
        f, P = welch(x[:, s * n:(s + 1) * n], fs=sr, window="hann", nperseg=512, noverlap=256, axis=1)
        df = f[1] - f[0]
        bp = np.stack([P[:, (f >= lo) & (f < hi)].sum(1) * df for lo, hi in M7.BANDS.values()], axis=0)
        rows.append(np.log10(bp).reshape(-1))
    return np.array(rows)


def chan_labels(sub):
    E = loadmat(DS / sub / "eeg" / f"{sub}_task-restingstate_desc-preprocessed_eeg.set", squeeze_me=True,
                struct_as_record=False, simplify_cells=True, variable_names=["chanlocs"])
    return [c["labels"] for c in E["chanlocs"]]


def one_subject(sub):
    LB = MDE.longblock_B(sub); LA = longblock_A(sub); EA, EB = M7.subject_features(sub)
    return sub, LA, LB, EA, EB, chan_labels(sub)


def build():
    if FEAT.exists():
        log(f"öznitelikler kayıtlı dosyadan okundu: {FEAT.name}")
        return dict(np.load(FEAT, allow_pickle=False))
    subs = [str(s) for s in np.load(OUT / "02_features_v2_2026-10-01_psd_full.npz")["subjects"]]
    grp = np.array([("sg2" if s.endswith("sg2") else "sg" if s.endswith("sg") else "cg") for s in subs])
    assert len(subs) == 135 and (grp == "sg").sum() == 45 and (grp == "sg2").sum() == 24 and (grp == "cg").sum() == 66
    assert not set(SHORT) & set(subs) and subs == sorted(subs)
    aud = pd.read_csv(OUT / "01_data_audit_v2_2026-10-01.csv").query("file=='epochs'").set_index("subject")
    assert (aud.loc[subs, "co_seq"] == "COCO").all(), "epok sırası COCO değil"
    t0 = time.time()
    res = Parallel(n_jobs=15)(delayed(one_subject)(s) for s in subs)
    assert [r[0] for r in res] == subs
    labs = [r[5] for r in res]
    d = dict(subjects=np.array(subs), group=grp, channels=np.array(labs[0]),
             LB_A=np.concatenate([r[1] for r in res]), LB_B=np.concatenate([r[2] for r in res]),
             EP_A=np.concatenate([r[3] for r in res]), EP_B=np.concatenate([r[4] for r in res]),
             chan_order_same=np.array([l == labs[0] for l in labs]))
    for k in ["LB_A", "LB_B", "EP_A", "EP_B"]:
        assert d[k].shape == (540, 512) and np.isfinite(d[k]).all(), k
    np.savez_compressed(FEAT, **d)
    log(f"öznitelikler hesaplandı ({(time.time() - t0) / 60:.1f} dk): 135 kişi x 4 satır; kanal sırası aynı: {int(d['chan_order_same'].sum())}/135")
    return d


def rows_of(d, key, subs):
    idx = {s: i for i, s in enumerate(d["subjects"])}
    return np.concatenate([d[key][4 * idx[s]:4 * idx[s] + 4] for s in subs])


def verify_features(d):
    out = []
    z7 = np.load(OUT / "07_amplitude_decomp_v1_2026-10-02_features.npz"); s7 = [str(s) for s in z7["subjects"]]
    zl = np.load(OUT / "07de_transfer_longblock_v1_2026-10-02_longblock_features.npz"); sl = [str(s) for s in zl["subjects"]]
    zf = np.load(OUT / "07f_longblock_transfer_v1_2026-10-02_sg2_longblock_features.npz"); sf = [str(s) for s in zf["subjects"]]
    z2 = np.load(OUT / "07de_transfer_longblock_v1_2026-10-02_sg2_features.npz"); s2 = [str(s) for s in z2["subjects"]]
    mine = set(map(str, d["subjects"]))
    for name, z, ss, pairs in [("07de_longblock_features", zl, sl, [("B", "LB_B")]),
                               ("07f_sg2_longblock_features", zf, sf, [("B", "LB_B")]),
                               ("07_features", z7, s7, [("A", "EP_A"), ("B", "EP_B")]),
                               ("07de_sg2_features", z2, s2, [("A", "EP_A"), ("B", "EP_B")])]:
        common = [s for s in ss if s in mine]
        keep = np.repeat([s in mine for s in ss], 4)
        for k_st, k_me in pairs:
            diff = np.abs(z[k_st][keep] - rows_of(d, k_me, common))
            out.append(dict(file=name, stored_key=k_st, new_key=k_me, n_subjects=len(common), n_stored=len(ss),
                            max_abs_diff=float(diff.max()), n_exact_equal=int((diff == 0).sum()), n_values=diff.size))
    return pd.DataFrame(out)


def job_method(X, y, g, X2, g2, r):
    folds = YC.ctv(X, y, g, M7.SEED + r, "svc", X2, g2)
    ys = y[::4]
    return r, dict(subj_auc=YC.subj_auc(folds, ys),
                   T=[YC.fold_auc(d, ys == 0, d["s_tgt"]) for d in folds])


def verify_method():
    z7 = np.load(OUT / "07_amplitude_decomp_v1_2026-10-02_features.npz"); y7, subs = z7["y"], list(z7["subjects"])
    L = np.load(OUT / "07de_transfer_longblock_v1_2026-10-02_longblock_features.npz"); assert list(L["subjects"]) == subs
    X = L["B"]; y = np.repeat(y7[::4], 4); g = np.repeat(np.arange(len(subs)), 4)
    zf = np.load(OUT / "07f_longblock_transfer_v1_2026-10-02_sg2_longblock_features.npz")
    X2 = zf["B"]; g2 = np.repeat(np.arange(len(zf["subjects"])), 4)
    st_tr = {}
    for l in (OUT / "07f_longblock_transfer_v1_2026-10-02_ckpt_tr_real.jsonl").read_text(encoding="utf-8").splitlines():
        dd = json.loads(l)
        for f in dd["folds"]: st_tr[(dd["rep"], f["fold"])] = f["auc_sg2_24"]
    st_src = {}
    for l in (OUT / "07de_transfer_longblock_v1_2026-10-02_ckpt_real.jsonl").read_text(encoding="utf-8").splitlines():
        dd = json.loads(l)
        if dd["set"] == "07e_longblock": st_src[dd["rep"]] = dd["subj_auc"]
    assert len(st_tr) == 100 and len(st_src) == 20
    t0 = time.time()
    res = dict(Parallel(n_jobs=15)(delayed(job_method)(X, y, g, X2, g2, r) for r in range(M7.REPS)))
    el = time.time() - t0
    rows = []
    for r in range(M7.REPS):
        rows.append(dict(check="(2) kaynak kişi AUC (07e)", rep=r, fold=-1, stored=st_src[r], recomputed=res[r]["subj_auc"]))
        for f, v in enumerate(res[r]["T"]):
            rows.append(dict(check="(1) kat transfer AUC (07f auc_sg2_24)", rep=r, fold=f, stored=st_tr[(r, f)], recomputed=v))
    v = pd.DataFrame(rows); v["absdiff"] = (v.stored - v.recomputed).abs()
    return v, el


def main():
    log("Y-F başladı")
    d = build()
    vf = verify_features(d)
    vf.to_csv(OUT / f"{STEM}_verify_features.csv", index=False, encoding="utf-8-sig")
    feat_ok = bool((vf.max_abs_diff <= TOL_F).all())
    log("öznitelik doğrulaması: " + "; ".join(f"{r.file}/{r.stored_key}: n={r.n_subjects}, maks |fark| {r.max_abs_diff:.2e}" for r in vf.itertuples())
        + f" -> {'GEÇTİ' if feat_ok else 'TUTMADI'}")
    lines = ["# Y-F doğrulama raporu (v1, 2026-12-04)", "",
             "Tanım: analysis_definitions, \"Y TANIMLARI\" / Y-F (commit f8dd968). Betik: analysis/YF_ozellik_v1_2026-12-04.py.", "",
             "## Öznitelikler", "",
             f"- Dosya: analysis/{FEAT.name}; 135 kişi (sg 45, sg2 24, cg 66; 02 psd_full sırası = alfabetik), kişi başına 4 satır.",
             "- LB_B: uzun blok göreli güç (07de.longblock_B içe aktarıldı). LB_A: uzun blok log10 mutlak güç (07de'de A fonksiyonu yok;",
             "  aynı kesit, Welch ve bantlarla bu betikte hesaplandı; formül 07.subject_features'taki A).",
             "- EP_A, EP_B: acq-epochs C1, O1, C2, O2 (07.subject_features içe aktarıldı). Sütun = bant × 128 + kanal.",
             f"- Kanal sırası (preprocessed .set chanlocs) 135 kişide ilk kişiyle aynı: {int(d['chan_order_same'].sum())}/135"
             f" (ilk/son: {d['channels'][0]} … {d['channels'][-1]}).", "",
             "## Öznitelik doğrulaması (eşik maks |fark| ≤ 1e-10)", "",
             "| Kayıtlı dosya | Anahtar | Ortak kişi | Kayıtlı kişi | Maks \\|fark\\| | Birebir eşit değer |", "|---|---|---:|---:|---:|---:|"]
    for r in vf.itertuples():
        lines.append(f"| {r.file} | {r.stored_key} → {r.new_key} | {r.n_subjects} | {r.n_stored} | {r.max_abs_diff:.2e} | {r.n_exact_equal}/{r.n_values} |")
    lines += ["", f"**Sonuç: {'GEÇTİ' if feat_ok else 'TUTMADI'}**", ""]
    if not feat_ok:
        REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8"); log("HATA: öznitelik doğrulaması tutmadı"); sys.exit(1)

    vm, el = verify_method()
    vm.to_csv(OUT / f"{STEM}_verify_method.csv", index=False, encoding="utf-8-sig")
    m1 = vm[vm.fold >= 0]; m2 = vm[vm.fold < 0]
    ok1, ok2 = bool((m1.absdiff <= TOL_M).all()), bool((m2.absdiff <= TOL_M).all())
    log(f"yöntem doğrulaması ({el:.0f} s): (1) {len(m1)} kat, maks |fark| {m1.absdiff.max():.2e} -> {'GEÇTİ' if ok1 else 'TUTMADI'}; "
        f"(2) {len(m2)} tekrar, maks |fark| {m2.absdiff.max():.2e} -> {'GEÇTİ' if ok2 else 'TUTMADI'}")
    lines += ["## Yöntem doğrulaması (CTV)", "",
              "CTV (analysis/Y_ctv_v1_2026-12-04.py, kind = \"svc\" = M7.nested'deki P) 07e'nin 100 kişisiyle (kayıtlı 07de uzun blok",
              "npz'si, 07 kişi sırası, kişi indeksi grup) ve hedef 07f'nin 24 sg2'siyle, tohum M7.SEED + r (r = 0–19) çalıştırıldı.",
              f"Süre: {el:.0f} s (15 işçi).", "",
              "| Kontrol | Karşılaştırılan | Maks \\|fark\\| | Eşik | Sonuç |", "|---|---:|---:|---:|---|",
              f"| (1) kat transfer AUC = 07f ckpt_tr_real auc_sg2_24 | {len(m1)} kat | {m1.absdiff.max():.2e} | 1e-12 | {'GEÇTİ' if ok1 else 'TUTMADI'} |",
              f"| (2) tekrar kişi AUC'si = 07de ckpt_real 07e | {len(m2)} tekrar | {m2.absdiff.max():.2e} | 1e-12 | {'GEÇTİ' if ok2 else 'TUTMADI'} |",
              "", f"Gerçek değerler: kaynak AUC ortalaması {m2.recomputed.mean():.4f} (kayıtlı {m2.stored.mean():.4f}); "
              f"transfer AUC ortalaması {m1.recomputed.mean():.4f} (kayıtlı {m1.stored.mean():.4f}).", ""]
    if not ok1:
        lines.append("**Sonuç: (1) TUTMADI.**")
    elif not ok2:
        lines.append("**Sonuç: (1) geçti, (2) tutmadı → CTV 07abc transfer fonksiyonunun eğitim yolunu izler; kaynak AUC aynı modellerden; çalışma sürer.**")
    else:
        lines.append("**Sonuç: (1) ve (2) GEÇTİ. CTV, M7.nested ve M7C.transfer ile aynı modelleri üretiyor.**")
    lines += ["", "Ek kontrol (Y6 kanal–SVM–elemesiz hücresi = Y1a) Y6 çalıştırmasında yapılır ve Y6 raporuna yazılır.", ""]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"rapor yazıldı: {REPORT.name}")
    if not ok1:
        log("HATA: yöntem doğrulaması (1) tutmadı"); sys.exit(1)


if __name__ == "__main__":
    main()
