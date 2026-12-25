"""Z sınaması (v1, 2026-12-24): Z_ctv fonksiyonlarını yapay veriyle sınar; beklenen değerler dışarıda ayrı kodla hesaplandı.
Ölçüt |fark| ≤ 1e-5. Ek: eski katlamayla Y1a r = 0 yeniden çalıştırılır; kayıtlı kişi skorlarıyla |fark| ≤ 1e-10.
Okur: analysis/YF_ozellik_v1_2026-12-04_features.npz, analysis/Y_gercek_ckpt_v1_2026-12-04.jsonl (yalnız okuma)
Yazar: analysis/Z_sinama_v1_2026-12-24.log
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from pathlib import Path
import importlib, json, sys, time
import numpy as np
from joblib import Parallel, delayed

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT)); sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ZC = importlib.import_module("Z_ctv_v1_2026-12-24")
M7, YC = ZC.M7, ZC.YC
YRP = importlib.import_module("Y_rapor_v1_2026-12-04")
YR = importlib.import_module("Y_calistir_v1_2026-12-04")
LOG = OUT / "Z_sinama_v1_2026-12-24.log"
TOL = 1e-5
lines, fails = [], []


def out(msg):
    print(msg, flush=True); lines.append(msg)


def chk(name, got, exp, tol=TOL):
    d = abs(got - exp); ok = d <= tol
    out(f"{'OK  ' if ok else 'FARK'} {name}: hesap {got:.6f}, beklenen {exp:.6f}, |fark| {d:.2e}")
    if not ok: fails.append(name)


def job(X, y, g, r, Xt, gt):
    return ZC.ctv_new(X, y, g, M7.SEED + r, "svc", Xt, gt)


def main():
    t0 = time.time()
    rng = np.random.default_rng(7)
    ys = np.r_[np.ones(20, int), np.zeros(30, int)]; g = np.repeat(np.arange(50), 4); y = ys[g]
    b = rng.normal(size=(50, 600)); b[ys == 1, :40] += 0.8; X = b[g] + 0.5 * rng.normal(size=(200, 600))
    bt = rng.normal(size=(20, 600)); bt[:12, :40] += 0.4; gt = np.repeat(np.arange(20), 4); Xt = bt[gt] + 0.5 * rng.normal(size=(80, 600))
    out("# Z yapay veri sınaması (Z_sinama_v1_2026-12-24.py)")
    chk("X.sum()", X.sum(), 2255.064868); chk("Xt.sum()", Xt.sum(), 1099.612398)
    exp0 = [[1, 7, 9, 13, 22, 30, 36, 40, 43, 45], [2, 5, 10, 11, 21, 23, 27, 29, 34, 49], [8, 15, 16, 17, 25, 31, 39, 41, 42, 47],
            [3, 6, 14, 19, 26, 28, 32, 35, 37, 44], [0, 4, 12, 18, 20, 24, 33, 38, 46, 48]]
    got0 = [te.tolist() for _, te in ZC.outer_new(ys, M7.SEED)]
    ok = got0 == exp0
    out(f"{'OK  ' if ok else 'FARK'} r = 0 dış kat üyeleri: {got0}")
    if not ok: fails.append("katlar")

    F = Parallel(n_jobs=15)(delayed(job)(X, y, g, r, Xt, gt) for r in range(20))
    R = {r: [dict(fold=d["fold"], src=d["src"].tolist(), s_src=d["s_src"].tolist(), tgt=d["tgt"].tolist(), s_tgt=d["s_tgt"].tolist())
             for d in F[r]] for r in range(20)}
    S = ZC.S_of(R, 50)
    a = ZC.auc_ci(S, ys)
    chk("kişi AUC", a["auc"], 0.750417); chk("kişi AUC GA alt", a["lo"], 0.676238); chk("kişi AUC GA üst", a["hi"], 0.810919)

    spec = dict(y_subj=ys, tids=list(range(20)))
    jt, _, _ = YRP.joint_transfer(spec, R, False, None)
    for k, e in [("S_bar", 0.903333), ("S_lo", 0.841013), ("S_hi", 0.956624), ("T_bar", 0.680333), ("T_lo", 0.548589), ("T_hi", 0.798796),
                 ("Delta", 0.223000), ("D_lo", 0.101600), ("D_hi", 0.352652)]:
        chk(f"CTV {k}", jt[k], e)

    tlab = np.r_[np.ones(12, int), np.zeros(8, int)]
    j4 = ZC.joint4(R, ys, tlab)
    E4 = {"A00": (0.903333, 0.841282, 0.954106), "A10": (0.773889, 0.637920, 0.884569), "A01": (0.827500, 0.640291, 0.962411),
          "A11": (0.726979, 0.508366, 0.892619), "A00-A10": (0.129444, 0.020932, 0.264457), "A00-A01": (0.075833, -0.060317, 0.254715),
          "A00-A11": (0.176354, 0.001732, 0.398495)}
    for k, e in E4.items():
        for nm, gv, ev in zip(["", " GA alt", " GA üst"], j4[k], e):
            chk(f"{k}{nm}", gv, ev)
    out(f"     dört AUC: bootstrap'ta dışarıda kalan kat değerlendirmesi {j4['boot_skipped_folds']}")

    lo = ZC.loo_ctv(R, ys, 20); sm = ZC.loo_summary(lo)["Delta"]
    chk("tek kişi çıkarma Δ en küçük", sm["min"], 0.197632); chk("tek kişi çıkarma Δ en büyük", sm["max"], 0.239123)
    ok = (sm["min_role"], sm["min_index"], sm["max_role"], sm["max_index"]) == ("hedef", 12, "hedef", 11)
    out(f"{'OK  ' if ok else 'FARK'} tek kişi çıkarma kişileri: en küçük {sm['min_role']} {sm['min_index']}, en büyük {sm['max_role']} {sm['max_index']}")
    if not ok: fails.append("loo kişi")

    t = ZC.thr0_gd(S, ys, R, 20)
    for k, e in [("Sensitivity", (0.160000, 0.095000, 0.227500)), ("Specificity", (0.980000, 0.961667, 0.995000)),
                 ("BA", (0.570000, 0.537500, 0.603333)), ("tgt_above0", (0.088500, 0.052988, 0.125000)),
                 ("GD_src", (0.804178, 0.743974, 0.860210)), ("GD_tgt", (0.869547, 0.836082, 0.901072)), ("GD_diff", (0.065369, -0.001139, 0.132299))]:
        for nm, gv, ev in zip(["", " GA alt", " GA üst"], t[k], e):
            chk(f"{k}{nm}", gv, ev)
    out(f"     yanlış sınıflanan ortalama kişi sayısı {t['n_misclassified'][0]:.4f} (beklenen değer verilmedi); extra_metrics ile nokta farkı {t['_check_extra_metrics']:.1e}")
    chk("GD rastgele atama (20/30)", ZC.gd_random(20, 30), 0.764113)

    # ---- eski katlama: Y1a r = 0 yeniden
    S_specs, _ = YR.build_specs(); sp = S_specs["Y1a"]
    folds = YC.ctv(sp["X"], sp["y"], sp["g"], M7.SEED + 0, sp["kind"], sp["Xt"], sp["gt"])
    saved = YRP.load_real()["Y1a"][0]
    dmax = 0.0
    for d, e in zip(sorted(folds, key=lambda d: d["fold"]), sorted(saved, key=lambda d: d["fold"])):
        assert d["src"].tolist() == e["src"] and d["tgt"].tolist() == e["tgt"]
        dmax = max(dmax, np.abs(d["s_src"] - np.array(e["s_src"])).max(), np.abs(d["s_tgt"] - np.array(e["s_tgt"])).max())
    ok = dmax <= 1e-10
    out(f"{'OK  ' if ok else 'FARK'} eski katlama Y1a r = 0: kayıtlı kişi skorlarıyla en büyük |fark| {dmax:.2e} (ölçüt 1e-10)")
    if not ok: fails.append("Y1a r0")
    out(f"\nSONUÇ: {'GEÇTİ' if not fails else 'TUTMADI: ' + ', '.join(fails)}; süre {time.time() - t0:.0f} s")
    LOG.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
