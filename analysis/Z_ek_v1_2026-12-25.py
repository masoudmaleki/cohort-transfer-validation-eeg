"""Z7 ek karşılaştırmalar (v1, 2026-12-25; tanım: analysis_definitions, "Z EK TANIMLARI"). Yeni EEG modeli yok; betimsel.

Z7a: Z3b'nin kayıtlı skorlarından A10 − A11 (sg2 ve modeller sabitken geç kontroller yerine erken kontroller); Z3b'nin ortak bootstrap'ı.
Z7b: yalnız kayıt zamanlaması, sg2 – cg; ana zamanlama modeli (SVM, altı değişken); dış katlar Y3b'nin kayıtlı kat üyelikleri.
Z7c: Golden Distance'ın rastgele atama referansı (beklenen karışıklık matrisinden), 45/66 ve 24/66 kişi oranında.
Okur:  analysis/Z_gercek_ckpt_v1_2026-12-24.jsonl, Y_gercek_ckpt_v1_2026-12-04.jsonl, Z1_zamanlama_v2_2026-12-25_kisiler.csv
İçe aktarır: Z_ctv_v1_2026-12-24, Z_calistir_v1_2026-12-24 (değiştirmez)
Yazar: analysis/Z7_ek_sonuc_v1_2026-12-25.csv, Z7_ek_ckpt_v1_2026-12-25.jsonl, Z_ek_v1_2026-12-25.log
"""
from pathlib import Path
import importlib, json, sys, warnings
import numpy as np, pandas as pd

warnings.filterwarnings("ignore")
A = Path(__file__).resolve().parent
sys.path.insert(0, str(A)); sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ZC = importlib.import_module("Z_ctv_v1_2026-12-24")
ZR = importlib.import_module("Z_calistir_v1_2026-12-24")
M7, YC = ZC.M7, ZC.YC
D = "v1_2026-12-25"; REPS = 20
# Ayrı kodla önceden hesaplanan değerler (tanım bloğunda yazılı); |fark| ≤ 1e-5 olmalı
BEKLENEN = {"Z7a": (0.144828, 0.012335, 0.272242), "Z7b": (0.719287, 0.627173, 0.802989), "Z7c 45/66": (0.763258,), "Z7c 24/66": (0.789674,)}
lines = []


def out(m):
    print(m, flush=True); lines.append(m)


def load(fn, name):
    R = {}
    for l in (A / fn).read_text(encoding="utf-8").splitlines():
        if l.strip():
            d = json.loads(l)
            if d["name"] == name: R[d["rep"]] = sorted(d["folds"], key=lambda f: f["fold"])
    assert sorted(R) == list(range(REPS)), (fn, name)
    return R


def boot4(folds_by_rep, ys, tlab, n_boot=ZC.N_BOOT, seed=ZC.BOOT_SEED):
    """Z_ctv.joint4 ile aynı çekimler; dört nokta değer (A00, A10, A01, A11) ve (n_boot, 4) yineleme matrisi."""
    pos, neg = np.where(ys == 1)[0], np.where(ys == 0)[0]; tp, tn = np.where(tlab == 1)[0], np.where(tlab == 0)[0]
    pp, pn = {s: i for i, s in enumerate(pos)}, {s: i for i, s in enumerate(neg)}
    F = []
    for r in sorted(folds_by_rep):
        for d in folds_by_rep[r]:
            src, s, st = np.array(d["src"]), np.array(d["s_src"]), np.array(d["s_tgt"]); mp, mn = ys[src] == 1, ys[src] == 0
            G = [ZC._gmat(s[mn], s[mp]), ZC._gmat(s[mn], st[tp]), ZC._gmat(st[tn], s[mp]), ZC._gmat(st[tn], st[tp])]
            F.append((np.array([pn[i] for i in src[mn]], int), np.array([pp[i] for i in src[mp]], int), G))
    pt = np.array([[g.mean() for g in G] for _, _, G in F]).mean(0)
    rng = np.random.default_rng(seed); B = np.empty((n_boot, 4)); w = lambda n: rng.multinomial(n, np.full(n, 1 / n)).astype(float)
    for b in range(n_boot):
        wp, wn, wtp, wtn = w(len(pos)), w(len(neg)), w(len(tp)), w(len(tn)); v = []
        for ni, pi, G in F:
            a, c = wn[ni], wp[pi]
            if a.sum() * c.sum() == 0: continue
            v.append([u @ g @ z / (u.sum() * z.sum()) for g, (u, z) in zip(G, [(a, c), (a, wtp), (wtn, c), (wtn, wtp)])])
        B[b] = np.mean(v, axis=0)
    return pt, B


def main():
    S, info, _ = ZR.build_specs()
    rows = []
    rec = lambda a, m, t, **k: rows.append(dict(analysis=a, measure=m, value=round(float(t[0]), 6), ci_low=round(float(t[1]), 6) if len(t) > 1 else None,
                                               ci_high=round(float(t[2]), 6) if len(t) > 1 else None, **k))
    # Z7a
    R = load("Z_gercek_ckpt_v1_2026-12-24.jsonl", "Z3b"); ys, tl = S["Z3b"]["y_subj"], S["Z3b"]["tlab"]
    pt, B = boot4(R, ys, tl); j = ZC.joint4(R, ys, tl); q = lambda v: np.percentile(v, [2.5, 97.5])
    for i, k in enumerate(["A00", "A10", "A01", "A11"]):
        assert np.allclose([pt[i], *q(B[:, i])], j[k], atol=1e-12, rtol=0), k
        if i: assert np.allclose([pt[0] - pt[i], *q(B[:, 0] - B[:, i])], j[f"A00-{k}"], atol=1e-12, rtol=0), k
    out("Z7a denetimi: dört AUC ve önceden tanımlı üç fark Z_ctv.joint4 ile aynı (|fark| ≤ 1e-12)")
    z7a = (pt[1] - pt[3], *q(B[:, 1] - B[:, 3]))
    rec("Z7a", "A10 − A11 (sg2 sabit; geç kontroller yerine erken kontroller)", z7a, n_pos=24, n_neg="49 → 17", note="sonradan tanımlandı; betimsel")
    # Z7b
    T = info["T"]; ids = sorted(info["SG2"] + info["CG"]); ys2 = np.array([int(info["g_of"][s] == "sg2") for s in ids]); X = T.loc[ids, ZR.T6].values.astype(float)
    Y = load("Y_gercek_ckpt_v1_2026-12-04.jsonl", "Y3b"); make = ZC.search_timing("svm"); FR = {}
    with open(A / f"Z7_ek_ckpt_{D}.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in range(REPS):
            FR[r] = ZC.ctv_core(X, ys2, np.arange(len(ids)), ZC.outer_from_saved(Y[r], len(ids)), M7.SEED + r, make)
            f.write(json.dumps(dict(name="Z7b", rep=r, folds=ZR._pack(FR[r]))) + "\n")
    a = ZC.auc_ci(ZC.S_of(FR, len(ids)), ys2); z7b = (a["auc"], a["lo"], a["hi"])
    rec("Z7b", "yalnız zamanlama, sg2 – cg, kişi AUC", z7b, n_pos=a["n_pos"], n_neg=a["n_neg"], note="SVM, altı değişken; Y3b dış katları; sonradan tanımlandı; betimsel")
    e = ZC.auc_ci(ZC.S_of(Y, len(ids)), ys2); ref = pd.read_csv(A / "Y3b_ic_ice_sonuc_v1_2026-12-05.csv").iloc[0]
    assert abs(e["auc"] - ref.auc) < 1e-12
    rec("Z7b", "EEG karşılığı (kayıtlı Y3b), kişi AUC", (e["auc"], e["lo"], e["hi"]), n_pos=e["n_pos"], n_neg=e["n_neg"], note="kayıtlı")
    # Z7c
    g1, g2 = ZC.gd_random(45, 66), ZC.gd_random(24, 66)
    rec("Z7c", "Golden Distance, rastgele atama referansı 45/66", (g1,), n_pos=45, n_neg=66, note="beklenen karışıklık matrisinden")
    rec("Z7c", "Golden Distance, rastgele atama referansı 24/66", (g2,), n_pos=24, n_neg=66, note="beklenen karışıklık matrisinden")
    ok = True
    for k, v in {"Z7a": z7a, "Z7b": z7b, "Z7c 45/66": (g1,), "Z7c 24/66": (g2,)}.items():
        d = max(abs(float(x) - y) for x, y in zip(v, BEKLENEN[k])); ok &= d <= 1e-5
        out(f"{'OK  ' if d <= 1e-5 else 'FARK'} {k}: " + ", ".join(f"{float(x):.6f}" for x in v) + f" | beklenenden en büyük |fark| {d:.1e}")
    pd.DataFrame(rows).to_csv(A / f"Z7_ek_sonuc_{D}.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
    out("SONUÇ: " + ("GEÇTİ" if ok else "TUTMADI"))
    (A / f"Z_ek_{D}.log").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
