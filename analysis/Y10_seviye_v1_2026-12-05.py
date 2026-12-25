"""Y10 doğrulama düzeyi (v1, 2026-12-05) - kesim (parça) düzeyinde bölme. Tanım: analysis_definitions, "Y EK TANIMLARI" (commit 82aa163).

Veri: S111, uzun blok B (Y_calistir.build_specs()["Y1a"]; Y1a ile aynı satırlar, kişi başına 4 parça).
Pipeline: Y_ctv.make_search("svc", ·) - P'nin adımları ve ızgarası aynen; yalnız iç cv StratifiedKFold(5, shuffle, M7.SEED + r + 17 f)
ile değiştirilir (grup bilgisi yok). Dış: StratifiedKFold(5, shuffle, M7.SEED + r) satırlar üzerinde.
Satır skoru = held-out karar değeri; kişi skoru = kişinin 4 parçasının held-out karar değerleri ortalaması.
Karıştırılmış etiket: y_p = M7.perm_labels(y, g, i); 200 × 1 tekrar; dış tohum M7.SEED + 900000 + 50 i; iç tohum + 17 f. Betimsel.

Kullanım:
  python Y10_seviye_v1_2026-12-05.py --stage timing   gerçek r = 0 ve permütasyon i = 0 aynı anda; sonuç saklanmaz; tahmin loglanır
  python Y10_seviye_v1_2026-12-05.py --stage run      gerçek 20 tekrar + 200 permütasyon (kaldığı yerden sürer; 15 işçi)
  python Y10_seviye_v1_2026-12-05.py --stage report   sonuç CSV'si ve rapor
Okur:  YF_ozellik_v1_2026-12-04_features.npz (build_specs aracılığıyla), Y1_sonuc_v1_2026-12-04.csv, Y3_sonuc_v1_2026-12-04.csv
Yazar: analysis/Y10_seviye_v1_2026-12-05_{reps.csv, perm_ckpt.jsonl, sonuc.csv, progress.log}, Y10_seviye_rapor_v1_2026-12-05.md
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from pathlib import Path
import argparse, importlib, json, math, sys, time, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT)); sys.dont_write_bytecode = True
os.environ["PYTHONPATH"] = str(OUT) + os.pathsep + os.environ.get("PYTHONPATH", "")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
M7 = importlib.import_module("07_amplitude_decomp_v1_2026-10-02")
YC = importlib.import_module("Y_ctv_v1_2026-12-04")
YK = importlib.import_module("Y_calistir_v1_2026-12-04")
STEM = "Y10_seviye_v1_2026-12-05"
LOG = OUT / f"{STEM}_progress.log"
REPS_CSV = OUT / f"{STEM}_reps.csv"
PERM_CK = OUT / f"{STEM}_perm_ckpt.jsonl"
N_JOBS, REPS, N_PERM, MAX_HOURS = 15, 20, 200, 2.0


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"; print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f: f.write(line + "\n")


def data():
    S, _ = YK.build_specs(); d = S["Y1a"]
    return d["X"], d["y"], d["g"]


def row_cv(X, y, g, seed):
    """Satır düzeyinde iç içe CV (grup yok). Döner: satır skorları, kişi skorları (kişi indeksi sırasıyla), seçilen parametreler."""
    s_row = np.full(len(y), np.nan); best = []
    for f, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y)):
        gs = YC.make_search("svc", seed + 17 * f)
        gs.set_params(cv=StratifiedKFold(5, shuffle=True, random_state=seed + 17 * f))
        gs.fit(X[tr], y[tr])
        s_row[te] = gs.decision_function(X[te]); best.append(gs.best_params_)
    assert np.isfinite(s_row).all()
    s_subj = pd.Series(s_row).groupby(g).mean().sort_index()
    return s_row, s_subj.values, best


def job(kind, i, X, y, g):
    t0 = time.time()
    if kind == "real":
        seed, yy = M7.SEED + i, y
    else:
        seed, yy = M7.SEED + YC.PERM_BASE + 50 * i, M7.perm_labels(y, g, i)
    s_row, s_subj, best = row_cv(X, yy, g, seed)
    ys = pd.Series(yy).groupby(g).first().sort_index().values
    return dict(kind=kind, idx=i, subj_auc=float(roc_auc_score(ys, s_subj)), row_auc=float(roc_auc_score(yy, s_row)),
                best=json.dumps(best), sec=time.time() - t0)


def done():
    r = set(pd.read_csv(REPS_CSV).rep) if REPS_CSV.exists() else set()
    p = {json.loads(l)["perm"] for l in PERM_CK.read_text(encoding="utf-8").splitlines() if l.strip()} if PERM_CK.exists() else set()
    return r, p


def stage_timing(X, y, g):
    t0 = time.time()
    out = Parallel(n_jobs=2)([delayed(job)("real", 0, X, y, g), delayed(job)("perm", 0, X, y, g)])
    sec = max(o["sec"] for o in out)
    waves = math.ceil((REPS + N_PERM) / N_JOBS)
    est = waves * sec * 2.0 / 3600          # 15 işçi altında yavaşlama payı ×2
    log(f"[süre] gerçek r=0 {out[0]['sec']:.1f} s, perm i=0 {out[1]['sec']:.1f} s (2 iş aynı anda; duvar {time.time() - t0:.0f} s); "
        f"tahmin: {REPS + N_PERM} iş / {N_JOBS} işçi = {waves} dalga × {sec:.1f} s × 2 (yük payı) = {est:.2f} sa; sınır {MAX_HOURS} sa "
        f"→ {'ÇALIŞTIRILABİLİR' if est <= MAX_HOURS else 'SÜRE SINIRI AŞILDI'}")
    return est


def stage_run(X, y, g):
    dr, dp = done()
    tasks = [("real", r) for r in range(REPS) if r not in dr] + [("perm", i) for i in range(N_PERM) if i not in dp]
    log(f"[çalıştır] gerçek: checkpoint'te {len(dr)}/{REPS}; perm: {len(dp)}/{N_PERM}; kalan {len(tasks)}")
    t0, n = time.time(), 0
    for res in Parallel(n_jobs=N_JOBS, return_as="generator_unordered")(delayed(job)(k, i, X, y, g) for k, i in tasks):
        if res["kind"] == "real":
            row = pd.DataFrame([dict(rep=res["idx"], subj_auc=res["subj_auc"], row_auc=res["row_auc"], sec=res["sec"], best=res["best"])])
            row.to_csv(REPS_CSV, mode="a", header=not REPS_CSV.exists(), index=False, encoding="utf-8")
        else:
            with open(PERM_CK, "a", encoding="utf-8") as f:
                f.write(json.dumps(dict(name="Y10", perm=res["idx"], subj_auc=res["subj_auc"], row_auc=res["row_auc"],
                                        sec=res["sec"], best=res["best"])) + "\n")
        n += 1
        if n % 20 == 0 or n == len(tasks):
            log(f"[çalıştır] {n}/{len(tasks)}; geçen {(time.time() - t0) / 60:.1f} dk")
    log(f"[çalıştır] bitti; {(time.time() - t0) / 60:.1f} dk")


def stage_report():
    rp = pd.read_csv(REPS_CSV).drop_duplicates("rep").sort_values("rep")
    pp = pd.DataFrame([json.loads(l) for l in PERM_CK.read_text(encoding="utf-8").splitlines() if l.strip()]).drop_duplicates("perm")
    assert list(rp.rep) == list(range(REPS)) and sorted(pp.perm) == list(range(N_PERM))
    y1 = pd.read_csv(OUT / "Y1_sonuc_v1_2026-12-04.csv").set_index("analysis").loc["Y1a"]
    y3 = pd.read_csv(OUT / "Y3_sonuc_v1_2026-12-04.csv").set_index("analysis").loc["Y3"]
    q = lambda v: (np.mean(v), np.percentile(v, 2.5), np.percentile(v, 97.5))
    rows = [dict(level="kesim (Y10; satır düzeyi bölme)", metric="kişi AUC", value=rp.subj_auc.mean(), rep_min=rp.subj_auc.min(),
                 rep_max=rp.subj_auc.max(), ci_low=np.nan, ci_high=np.nan, shuf_mean=q(pp.subj_auc)[0], shuf_p2_5=q(pp.subj_auc)[1],
                 shuf_p97_5=q(pp.subj_auc)[2], n_shuf=len(pp), source=REPS_CSV.name),
            dict(level="kesim (Y10; satır düzeyi bölme)", metric="satır AUC", value=rp.row_auc.mean(), rep_min=rp.row_auc.min(),
                 rep_max=rp.row_auc.max(), ci_low=np.nan, ci_high=np.nan, shuf_mean=q(pp.row_auc)[0], shuf_p2_5=q(pp.row_auc)[1],
                 shuf_p97_5=q(pp.row_auc)[2], n_shuf=len(pp), source=REPS_CSV.name),
            dict(level="kişi (Y1a; kişi düzeyi bölme)", metric="kişi AUC", value=y1.auc, rep_min=y1.rep_min, rep_max=y1.rep_max,
                 ci_low=y1.ci_low, ci_high=y1.ci_high, shuf_mean=y1.null_mean, shuf_p2_5=np.nan, shuf_p97_5=np.nan, n_shuf=y1.n_perm,
                 source="Y1_sonuc_v1_2026-12-04.csv"),
            dict(level="kohort (Y3 T̄; held-out cg vs sg2)", metric="T̄", value=y3.T_bar, rep_min=np.nan, rep_max=np.nan,
                 ci_low=y3.T_lo, ci_high=y3.T_hi, shuf_mean=y3.T_null_mean, shuf_p2_5=np.nan, shuf_p97_5=np.nan, n_shuf=y3.T_n_perm,
                 source="Y3_sonuc_v1_2026-12-04.csv")]
    df = pd.DataFrame(rows); df.to_csv(OUT / f"{STEM}_sonuc.csv", index=False, encoding="utf-8-sig")
    f3 = lambda x: "—" if pd.isna(x) else f"{x:.3f}"
    hp = pd.DataFrame([b for s in rp.best for b in json.loads(s)]).value_counts().reset_index(name="n")
    L = ["# Y10 raporu (v1, 2026-12-05): doğrulama düzeyi", "",
         "Tanım: analysis_definitions, \"Y EK TANIMLARI\" (commit 82aa163; betimsel, karar kuralı yok). Betik: Y10_seviye_v1_2026-12-05.py.",
         "Kesim düzeyi: aynı kişinin 4 parçası eğitim ve test katlarına dağılabilir (grup bilgisi kullanılmadı); P'nin adımları ve ızgarası aynı.", "",
         "| Düzey | Ölçüt | Değer | Tekrar aralığı | %95 GA | Karıştırılmış etiket ort. (2,5–97,5) | N |", "|---|---|---:|---|---|---|---:|"]
    for r in df.itertuples():
        rg = lambda a, b: "—" if pd.isna(a) else f"{f3(a)}–{f3(b)}"
        L.append(f"| {r.level} | {r.metric} | {f3(r.value)} | {rg(r.rep_min, r.rep_max)} | {rg(r.ci_low, r.ci_high)} | "
                 f"{f3(r.shuf_mean)}" + ("" if pd.isna(r.shuf_p2_5) else f" ({rg(r.shuf_p2_5, r.shuf_p97_5)})") + f" | {int(r.n_shuf)} |")
    L += ["", "Y1a ve Y3 satırları kayıtlı CSV'lerden okundu (yeniden hesaplanmadı). Y1a sıfır ortalaması: 1000 permütasyonun tekrar ortalaması AUC'si; "
          "Y3 sıfırı: Y1a permütasyonlarındaki T̄. Y10'un karıştırılmış etiket dağılımı betimseldir (test değil); %95 GA hesaplanmadı (tanımda yok).",
          "Gözlem: M7.perm_labels etiketleri kişi düzeyinde karıştırır; bir kişinin 4 parçası aynı (karıştırılmış) etiketi taşır. Kesim düzeyi "
          "bölmede aynı kişinin parçaları eğitim ve testte bulunabildiği için karıştırılmış etiketle de AUC tavana yakındır.", "",
          "Y10'da iç döngünün seçtiği (k, C), 100 kat:", "", "| k | C | Kat |", "|---:|---:|---:|"] + \
         [f"| {r.sel__k} | {r.m__C} | {r.n} |" for r in hp.itertuples()]
    L += ["", f"Süre: gerçek tekrar başına ort. {rp.sec.mean():.1f} s; permütasyon başına ort. {pp.sec.mean():.1f} s (15 işçi altında)."]
    (OUT / f"Y10_seviye_rapor_v1_2026-12-05.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True, choices=["timing", "run", "report"]); a = ap.parse_args()
    if a.stage == "report": return stage_report()
    X, y, g = data()
    log(f"aşama {a.stage}; X {X.shape}, kişi {len(np.unique(g))}, pozitif satır {int(y.sum())}")
    if a.stage == "timing": stage_timing(X, y, g)
    else: stage_run(X, y, g)


if __name__ == "__main__":
    main()
