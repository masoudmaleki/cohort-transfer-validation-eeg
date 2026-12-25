"""Y özet ek CSV'leri (v1, 2026-12-05). Tanım: analysis_definitions, "Y ŞEKİL VE TABLO TANIMLARI" (commit b960ab0). Model eğitimi yok.

İçe aktarır (değiştirmez): Y_ctv_v1_2026-12-04 (boot_paired_diff), Y_calistir_v1_2026-12-04 (build_specs), Y_rapor_v1_2026-12-04 (load_real, S_of).
Okur:  analysis/Y_gercek_ckpt_v1_2026-12-04.jsonl, Y3_katlar_v1_2026-12-05.csv, Y3b_katlar_v1_2026-12-05.csv, Y7_topografi_v1_2026-12-04_hedges_g.csv
Yazar: analysis/Y4_ek_fark_v1_2026-12-05.csv, Y3_kat_ozet_v1_2026-12-05.csv, Y7_g_ozet_v1_2026-12-05.csv
Ayrı kodla bağımsız hesaplanan değerlerle karşılaştırır; tutmazsa çıkış kodu 3.
"""
from pathlib import Path
import importlib, sys, warnings
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT)); sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
YC = importlib.import_module("Y_ctv_v1_2026-12-04")
YK = importlib.import_module("Y_calistir_v1_2026-12-04")
YR = importlib.import_module("Y_rapor_v1_2026-12-04")
D = "v1_2026-12-05"
BEKLENEN = {"Y4c_Y1a": dict(mean=-0.020539, lo=-0.073098, hi=0.029271, rep_min=-0.077104, rep_max=0.031650),
        "Y3_n_T_lt_S": 97, "Y7": dict(max_abs_g=0.575650, top10_C=9, top20_C=13)}


def main():
    bad = []
    # (1) Y4c − Y1a
    S, _ = YK.build_specs(); R = YR.load_real()
    y = S["Y1a"]["y_subj"]; assert S["Y4c"]["ids"] == S["Y1a"]["ids"]
    S4, S1 = YR.S_of(R["Y4c"], len(y)), YR.S_of(R["Y1a"], len(y))
    dr = np.array([roc_auc_score(y, a) - roc_auc_score(y, b) for a, b in zip(S4, S1)])
    bd = YC.boot_paired_diff(S4, y, S1, y)
    r1 = dict(analysis="Y4c − Y1a", mean=dr.mean(), lo=np.percentile(bd, 2.5), hi=np.percentile(bd, 97.5), rep_min=dr.min(), rep_max=dr.max())
    pd.DataFrame([r1]).to_csv(OUT / f"Y4_ek_fark_{D}.csv", index=False, encoding="utf-8-sig")
    for k, v in BEKLENEN["Y4c_Y1a"].items():
        d = abs(r1[k] - v); print(f"(1) {k}: {r1[k]:.6f} beklenen {v:.6f} |fark| {d:.1e}")
        if d > 1e-6: bad.append(f"Y4c−Y1a {k}: {r1[k]:.6f} ≠ {v:.6f}")

    # (2) Y3 / Y3b kat özeti
    rows = []
    for nm in ["Y3", "Y3b"]:
        k = pd.read_csv(OUT / f"{nm}_katlar_{D}.csv"); dk = k.S_k - k.T_k
        rows.append(dict(analysis=nm, n_folds=len(k), n_T_lt_S=int((k.T_k < k.S_k).sum()), S_min=k.S_k.min(), S_max=k.S_k.max(),
                         T_min=k.T_k.min(), T_max=k.T_k.max(), SmT_min=dk.min(), SmT_max=dk.max()))
    r2 = pd.DataFrame(rows); r2.to_csv(OUT / f"Y3_kat_ozet_{D}.csv", index=False, encoding="utf-8-sig")
    n3 = int(r2.set_index("analysis").loc["Y3", "n_T_lt_S"]); print(f"(2) Y3 T_k < S_k: {n3}/100 beklenen {BEKLENEN['Y3_n_T_lt_S']}/100")
    if n3 != BEKLENEN["Y3_n_T_lt_S"]: bad.append(f"Y3 T_k < S_k {n3} ≠ {BEKLENEN['Y3_n_T_lt_S']}")

    # (3) Y7 g özeti
    g = pd.read_csv(OUT / "Y7_topografi_v1_2026-12-04_hedges_g.csv")
    rows = []
    for (t, b), d in g.groupby(["test", "band"], sort=False):
        rows.append(dict(test=t, band=b, scope="bant", n_cells=len(d), mean_g=d.hedges_g.mean(), min_g=d.hedges_g.min(), max_g=d.hedges_g.max(),
                         n_abs_ge_0_4=int((d.hedges_g.abs() >= 0.4).sum())))
    for t, d in g.groupby("test", sort=False):
        o = d.assign(a=d.hedges_g.abs()).sort_values("a", ascending=False)
        rows.append(dict(test=t, band="tümü", scope="test (kanal × bant)", n_cells=len(d), mean_g=d.hedges_g.mean(), min_g=d.hedges_g.min(),
                         max_g=d.hedges_g.max(), n_abs_ge_0_4=int((o.a >= 0.4).sum()), max_abs_g=o.a.iloc[0],
                         max_abs_g_cell=f"{o.channel.iloc[0]} {o.band.iloc[0]}", top10_C=int((o.block.iloc[:10] == "C").sum()),
                         top20_C=int((o.block.iloc[:20] == "C").sum())))
    r3 = pd.DataFrame(rows); r3[["top10_C", "top20_C"]] = r3[["top10_C", "top20_C"]].astype("Int64"); r3.to_csv(OUT / f"Y7_g_ozet_{D}.csv", index=False, encoding="utf-8-sig")
    y7 = r3[(r3.test == "Y7") & (r3.band == "tümü")].iloc[0]
    print(f"(3) Y7 maks |g| {y7.max_abs_g:.6f} ({y7.max_abs_g_cell}) beklenen {BEKLENEN['Y7']['max_abs_g']:.6f}; ilk 10 C {y7.top10_C} "
          f"beklenen {BEKLENEN['Y7']['top10_C']}; ilk 20 C {y7.top20_C} beklenen {BEKLENEN['Y7']['top20_C']}")
    if abs(y7.max_abs_g - BEKLENEN["Y7"]["max_abs_g"]) > 1e-6: bad.append("Y7 maks |g|")
    if y7.top10_C != BEKLENEN["Y7"]["top10_C"]: bad.append("Y7 ilk 10 C")
    if y7.top20_C != BEKLENEN["Y7"]["top20_C"]: bad.append("Y7 ilk 20 C")
    print(r2.to_string(index=False)); print(r3.to_string(index=False))
    if bad:
        print("TUTMADI: " + "; ".join(bad)); sys.exit(3)
    print("Bütün değerler tuttu.")


if __name__ == "__main__":
    main()
