"""Y9 sızıntı (v1, 2026-12-04; tanım: analysis_definitions, "Y TANIMLARI" / Y9, commit f8dd968).

04-B primary varyant (v1.0.0/code/CAR_FREC_DATS.mat; 448 satır x 3584 öznitelik; 112 kişi). 04b fonksiyonları içe aktarılır
(load, run_simple). N1 ve N2 hücreleri satır bazlı 5 katla: 04b.run_simple modül sabiti NAIVE_FOLDS'u kullandığı için işçi içinde
içe aktarılan modülde NAIVE_FOLDS = 5 yapılır (04b dosyası değişmez). RF ve SVM; 10 tekrar (tohum 04b.SEED + r, 04b ile aynı).
Karıştırılmış etiket: 200 permütasyon x 1 tekrar; y_p = M7.perm_labels(y, g, i); tohum M7.SEED + 900000 + 50 i (betimsel; test değil).
Okur:  v1.0.0/code/CAR_FREC_DATS.mat (yalnız okuma), analysis/04b_leakage_v1_2026-10-01_results.csv (eski 10 kat, karşılaştırma)
Yazar: analysis/Y9_sizinti_v1_2026-12-04_{reps.csv,results.csv,progress.log}, Y9_perm_ckpt_v1_2026-12-04.jsonl, Y9_sizinti_rapor_v1_2026-12-04.md
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from pathlib import Path
import argparse, importlib, json, sys, time, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT)); sys.dont_write_bytecode = True
os.environ["PYTHONPATH"] = str(OUT) + os.pathsep + os.environ.get("PYTHONPATH", "")
M4 = importlib.import_module("04b_leakage_v1_2026-10-01")
M7 = importlib.import_module("07_amplitude_decomp_v1_2026-10-02")
STEM = "Y9_sizinti_v1_2026-12-04"
LOG = OUT / f"{STEM}_progress.log"
CK = OUT / "Y9_perm_ckpt_v1_2026-12-04.jsonl"
FOLDS, REPS, N_PERM = 5, 10, 200
CELLS = [(c, m) for c in ["N1", "N2"] for m in ["SVM", "RF"]]
_DATA = None


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    try: print(line, flush=True)
    except Exception: pass
    with open(LOG, "a", encoding="utf-8") as f: f.write(line + "\n")


def data():
    global _DATA
    if _DATA is None:
        X, y, groups, cond, subj, names = M4.load()
        _DATA = (X, y, groups)
    return _DATA


def run5(cell, mname, X, y, groups, seed):
    M4.NAIVE_FOLDS = FOLDS                      # yalnız bu süreçteki içe aktarılmış modülde
    assert M4.NAIVE_FOLDS == 5
    return M4.run_simple(cell, mname, X, y, groups, seed)


def job_real(cell, m, r):
    X, y, g = data()
    return dict(cell=cell, model=m, rep=r, **run5(cell, m, X, y, g, M4.SEED + r))


def job_perm_timed(i):
    """Permütasyon i: dört hücre (N1/N2 x SVM/RF), 1 tekrar."""
    t0 = time.time(); X, y, g = data()
    yp = M7.perm_labels(y, g, i)
    out = dict(name="Y9", perm=i)
    for c, m in CELLS:
        r = run5(c, m, X, yp, g, M7.SEED + 900000 + 50 * i)
        out[f"{c}_{m}"] = {k: float(v) for k, v in r.items()}
    out["sec"] = time.time() - t0
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True, choices=["real", "perm"]); a = ap.parse_args()
    if a.stage == "real":
        t0 = time.time()
        out = Parallel(n_jobs=15)(delayed(job_real)(c, m, r) for c, m in CELLS for r in range(REPS))
        pd.DataFrame(out).to_csv(OUT / f"{STEM}_reps.csv", index=False, encoding="utf-8-sig")
        log(f"Y9 gerçek: {len(out)} çalıştırma, {(time.time() - t0) / 60:.1f} dk")
        return
    done = set()
    if CK.exists():
        done = {json.loads(l)["perm"] for l in CK.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = [i for i in range(N_PERM) if i not in done]
    log(f"Y9 perm: N = {N_PERM}, checkpoint'te {len(done)}, kalan {len(todo)}")
    t0, n = time.time(), 0
    for res in Parallel(n_jobs=15, return_as="generator_unordered")(delayed(job_perm_timed)(i) for i in todo):
        with open(CK, "a", encoding="utf-8") as f: f.write(json.dumps(res) + "\n")
        n += 1
        if n % 20 == 0 or n == len(todo):
            log(f"Y9 perm {len(done) + n}/{N_PERM}; geçen {(time.time() - t0) / 60:.1f} dk")


if __name__ == "__main__":
    main()
