"""Y raporları (v1, 2026-12-04) - gerçek çalıştırma skorlarından nokta tahmini, bootstrap GA, permütasyon p ve kurallar.
Tanım: analysis_definitions, "Y TANIMLARI" (commit f8dd968). Yeni model eğitimi yok; yalnız checkpoint'ler okunur.

  --mode ara    : analysis/Y_ara_rapor_v1_2026-12-04.md (nokta tahminleri + GA; permütasyon yok) ve skor npz'leri
  --mode final  : Y1, Y2, Y3, Y4, Y6, Y8, Y9 raporları (.md) ve sonuç CSV'leri; tekrar AUC tablosu; özet (Y5, Y7 kendi betiklerinden okunur)
Okur:  analysis/Y_gercek_ckpt_v1_2026-12-04.jsonl, Y*_perm_ckpt_v1_2026-12-04.jsonl, Y9_sizinti_v1_2026-12-04_reps.csv,
       04b_leakage_v1_2026-10-01_results.csv, Y5_grup_ici_v1_2026-12-04_sonuc.csv, Y7_topografi_v1_2026-12-04_kumeler.csv
Yazar: analysis/Y<no>_scores_v1_2026-12-04.npz, Y<no>_sonuc_v1_2026-12-04.csv, Y<no>_rapor_v1_2026-12-04.md, Y_tekrar_auc_v1_2026-12-04.csv,
       Y_ara_rapor_v1_2026-12-04.md, Y_ozet_v1_2026-12-04.md
"""
from pathlib import Path
import argparse, importlib, json, sys, warnings
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT)); sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
YC = importlib.import_module("Y_ctv_v1_2026-12-04")
YR = importlib.import_module("Y_calistir_v1_2026-12-04")
D = "v1_2026-12-04"
NB, BSEED = YC.N_BOOT, YC.BOOT_SEED
GROUPS = {"Y1": ["Y1a", "Y1b", "Y1c", "Y1d", "Y1e"], "Y2": ["Y2"], "Y3": ["Y1a", "Y3b"], "Y4": ["Y4a", "Y4b", "Y4c"],
          "Y6": None, "Y8": ["Y8a", "Y8b"]}
DESC = {"Y1a": "sg vs cg; S111; uzun blok B", "Y1b": "sg vs cg; S111; göz kapalı epoklar (C1 + C2) B",
        "Y1c": "sg vs cg; S111; göz açık epoklar (O1 + O2) B", "Y1d": "sg vs cg; S111; bütün epoklar B",
        "Y1e": "sg vs cg; S111; uzun blok A", "Y2": "(sg + sg2) vs cg; S135; uzun blok B",
        "Y3b": "kaynak sg2 vs cg (90); uzun blok B; hedef sg 45", "Y4a": "yalnız yaş + saat + EMG; L2 LR",
        "Y4b": "uzun blok B + üç değişken (her zaman içeride); SVC", "Y4c": "uzun blok B, kontrollerde arındırılmış (pipeline içinde); SVC",
        "Y8a": "uzun blok B; C bloğu çıkarılmış (384)", "Y8b": "uzun blok B; yalnız A bloğu (128)"}


def f3(x):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def fp(p):
    return "—" if p is None or np.isnan(p) else (f"{p:.4f}" if p < 0.01 else f"{p:.3f}")


def load_real():
    R = {}
    for l in (OUT / "Y_gercek_ckpt_v1_2026-12-04.jsonl").read_text(encoding="utf-8").splitlines():
        d = json.loads(l); R.setdefault(d["name"], {})[d["rep"]] = d["folds"]
    for k in R:
        assert sorted(R[k]) == list(range(20)), k
    return R


def load_perm(fam):
    fn = OUT / f"{fam}_perm_ckpt_{D}.jsonl"
    if not fn.exists(): return None
    rows = [json.loads(l) for l in fn.read_text(encoding="utf-8").splitlines() if l.strip()]
    df = pd.DataFrame(rows).drop_duplicates("perm").sort_values("perm")
    return df


def S_of(folds_by_rep, n):
    S = np.zeros((20, n))
    for r in range(20):
        s = np.full(n, np.nan)
        for d in folds_by_rep[r]: s[d["src"]] = d["s_src"]
        assert np.isfinite(s).all(); S[r] = s
    return S


def summarize(name, spec, R, final):
    y = spec["y_subj"]; S = S_of(R[name], len(y))
    aucs = np.array([roc_auc_score(y, s) for s in S])
    boot = YC.boot_rep_mean_auc(S, y)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    out = dict(analysis=name, desc=DESC.get(name, ""), n_pos=int(y.sum()), n_neg=int((y == 0).sum()), auc=aucs.mean(),
               ci_low=lo, ci_high=hi, rep_min=aucs.min(), rep_max=aucs.max(), **YC.extra_metrics(S, y))
    if final and spec["n_perm"]:
        P = load_perm(name)
        if P is not None and len(P):
            out.update(n_perm=len(P), null_mean=P.auc.mean(), null_p95=np.percentile(P.auc, 95), p_perm=YC.p_perm(P.auc.values, aucs.mean()))
    return out, S, aucs


def joint_transfer(spec, folds_by_rep, final, fam):
    """Y3 / Y3b: S_k (held-out neg vs held-out pos), T_k (held-out neg vs bütün hedef); ortak çok terimli bootstrap."""
    y = spec["y_subj"]; neg = np.where(y == 0)[0]; pos = np.where(y == 1)[0]; nt = len(spec["tids"])
    pn = {s: i for i, s in enumerate(neg)}; pp = {s: i for i, s in enumerate(pos)}
    F = []
    for r in range(20):
        for d in folds_by_rep[r]:
            src = np.array(d["src"]); s = np.array(d["s_src"]); tg = np.array(d["s_tgt"])
            assert list(d["tgt"]) == list(range(nt))
            mn, mp = y[src] == 0, y[src] == 1
            F.append((np.array([pn[i] for i in src[mn]]), s[mn], np.array([pp[i] for i in src[mp]]), s[mp], tg))
    one = lambda k: np.ones(k)
    Sk = np.array([YC.wauc(sn, one(len(sn)), sp, one(len(sp))) for _, sn, _, sp, _ in F])
    Tk = np.array([YC.wauc(sn, one(len(sn)), tg, one(len(tg))) for _, sn, _, _, tg in F])
    Sb, Tb = Sk.mean(), Tk.mean()
    # kontrol: sklearn ile aynı mı
    chk = max(abs(Tk[0] - roc_auc_score(np.r_[np.zeros(len(F[0][1])), np.ones(nt)], np.r_[F[0][1], F[0][4]])), 0)
    assert chk < 1e-12
    G = [((sp[None, :] > sn[:, None]) + .5 * (sp[None, :] == sn[:, None]), (tg[None, :] > sn[:, None]) + .5 * (tg[None, :] == sn[:, None]))
         for _, sn, _, sp, tg in F]
    rng = np.random.default_rng(BSEED); bs = np.empty((NB, 2)); skipped = 0
    for b in range(NB):
        wn = rng.multinomial(len(neg), np.full(len(neg), 1 / len(neg))).astype(float)
        wp = rng.multinomial(len(pos), np.full(len(pos), 1 / len(pos))).astype(float)
        wt = rng.multinomial(nt, np.full(nt, 1 / nt)).astype(float)
        sv, tv = [], []
        for (ni, _, pi, _, _), (gs, gt) in zip(F, G):
            a, c = wn[ni], wp[pi]
            den_s, den_t = a.sum() * c.sum(), a.sum() * wt.sum()
            sv.append(a @ gs @ c / den_s if den_s > 0 else np.nan); tv.append(a @ gt @ wt / den_t if den_t > 0 else np.nan)
        skipped += int(np.isnan(sv).sum() + np.isnan(tv).sum())
        bs[b] = np.nanmean(sv), np.nanmean(tv)
    dl = bs[:, 0] - bs[:, 1]; trr = (bs[:, 1] - .5) / (bs[:, 0] - .5)
    out = dict(S_bar=Sb, S_lo=np.percentile(bs[:, 0], 2.5), S_hi=np.percentile(bs[:, 0], 97.5),
               T_bar=Tb, T_lo=np.percentile(bs[:, 1], 2.5), T_hi=np.percentile(bs[:, 1], 97.5),
               Delta=Sb - Tb, D_lo=np.percentile(dl, 2.5), D_hi=np.percentile(dl, 97.5), p_boot_Delta=float(np.mean(dl <= 0)),
               TRR=(Tb - .5) / (Sb - .5), TRR_lo=np.percentile(trr, 2.5), TRR_hi=np.percentile(trr, 97.5),
               n_folds=len(F), boot_skipped_fold_evals=skipped)
    if final:
        P = load_perm(fam)
        if P is not None and "T" in P:
            out.update(T_n_perm=len(P), T_null_mean=P["T"].mean(), T_null_p95=np.percentile(P["T"], 95), T_p_perm=YC.p_perm(P["T"].values, Tb))
    return out, Sk, Tk


def save_npz(gname, names, S_specs, R):
    arr = {}
    for nm in names:
        sp = S_specs[nm]
        rep, fold, role, subj, grp, sc = [], [], [], [], [], []
        for r in range(20):
            for d in R[nm][r]:
                for i, s in zip(d["src"], d["s_src"]):
                    rep.append(r); fold.append(d["fold"]); role.append(0); subj.append(sp["ids"][i]); grp.append(sp["grp"][i]); sc.append(s)
                for i, s in zip(d.get("tgt", []), d.get("s_tgt", [])):
                    rep.append(r); fold.append(d["fold"]); role.append(1); subj.append(sp["tids"][i]); grp.append(sp["tgrp"][i]); sc.append(s)
        arr.update({f"{nm}__rep": np.array(rep), f"{nm}__fold": np.array(fold), f"{nm}__role_0kaynak_1hedef": np.array(role),
                    f"{nm}__subject": np.array(subj), f"{nm}__group": np.array(grp), f"{nm}__score": np.array(sc)})
    np.savez_compressed(OUT / f"{gname}_scores_{D}.npz", **arr)


def md_table(rows, final):
    h = "| Analiz | Tanım | n+ / n− | AUC (tekrar ort.) | %95 GA | Tekrar aralığı | Ort. skordan AUC | BA | Duyarlılık | Özgüllük | F1 | GD |"
    if final: h += " N perm | Sıfır ort. | p |"
    L = [h, "|" + "---|" * (h.count("|") - 1)]
    for o in rows:
        s = (f"| {o['analysis']} | {o['desc']} | {o['n_pos']} / {o['n_neg']} | {f3(o['auc'])} | {f3(o['ci_low'])}–{f3(o['ci_high'])} | "
             f"{f3(o['rep_min'])}–{f3(o['rep_max'])} | {f3(o['auc_meanscore'])} | {f3(o['BA'])} | {f3(o['Sensitivity'])} | "
             f"{f3(o['Specificity'])} | {f3(o['F1'])} | {f3(o['GD'])} |")
        if final: s += f" {o.get('n_perm', '—')} | {f3(o.get('null_mean', np.nan))} | {fp(o.get('p_perm', np.nan))} |"
        L.append(s)
    return L


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", required=True, choices=["ara", "final"]); a = ap.parse_args()
    final = a.mode == "final"
    S_specs, info = YR.build_specs()
    R = load_real()
    res, Smat, repauc = {}, {}, []
    for nm in S_specs:
        o, S, aucs = summarize(nm, S_specs[nm], R, final)
        res[nm] = o; Smat[nm] = S
        repauc += [dict(analysis=nm, rep=r, subj_auc=v) for r, v in enumerate(aucs)]
    pd.DataFrame(repauc).to_csv(OUT / f"Y_tekrar_auc_{D}.csv", index=False, encoding="utf-8-sig")
    y3, Sk3, Tk3 = joint_transfer(S_specs["Y1a"], R["Y1a"], final, "Y1a")
    y3b, Sk3b, Tk3b = joint_transfer(S_specs["Y3b"], R["Y3b"], final, "Y3b")
    # Y4 eşleştirilmiş farklar
    y111 = S_specs["Y1a"]["y_subj"]
    pair = {}
    for a_, b_ in [("Y4b", "Y4a"), ("Y4b", "Y1a")]:
        assert S_specs[a_]["ids"] == S_specs[b_]["ids"]
        dr = np.array([roc_auc_score(y111, s1) - roc_auc_score(y111, s2) for s1, s2 in zip(Smat[a_], Smat[b_])])
        bd = YC.boot_paired_diff(Smat[a_], y111, Smat[b_], y111)
        pair[f"{a_} − {b_}"] = dict(mean=dr.mean(), lo=np.percentile(bd, 2.5), hi=np.percentile(bd, 97.5), rep_min=dr.min(), rep_max=dr.max())
    # Y6 ek kontrol
    y6chk = dict(max_rep_auc_diff=float(np.max(np.abs(np.array([r["subj_auc"] for r in repauc if r["analysis"] == "Y6_kanal_svc_yok"]) -
                                                       np.array([r["subj_auc"] for r in repauc if r["analysis"] == "Y1a"])))),
                 max_score_diff=float(np.abs(Smat["Y6_kanal_svc_yok"] - Smat["Y1a"]).max()))
    y6chk["ok"] = y6chk["max_rep_auc_diff"] <= 1e-12 and y6chk["max_score_diff"] <= 1e-12
    for g, names in GROUPS.items():
        save_npz(g, names or [k for k in S_specs if k.startswith("Y6_")], S_specs, R)

    y6 = [res[k] for k in S_specs if k.startswith("Y6_")]
    for o in y6:
        parts = o["analysis"].split("_")
        o["desc"] = "referans: 14 ROI özniteliği (02 v3) + L2 LR" if parts[1] == "ref" else f"çözünürlük {parts[1]}, {parts[2].upper()}, kanal eleme {parts[3]}"
    a6 = {k: res[k]["auc"] for k in S_specs if k.startswith("Y6_")}
    claim6 = {c: a6[f"Y6_kanal_{c}_yok"] - a6[f"Y6_bolge_{c}_yok"] for c in ["svc", "lr"]}
    claim6_ok = all(v >= 0.10 for v in claim6.values())

    if not final:
        L = ["# Y ara rapor (v1, 2026-12-04): gerçek çalıştırmalar, permütasyonsuz", "",
             "Tanım: analysis_definitions, \"Y TANIMLARI\" (commit f8dd968). Betikler: Y_calistir_v1_2026-12-04.py (--stage real), Y_rapor_v1_2026-12-04.py (--mode ara).",
             "AUC = tekrar ortalaması kişi AUC'si (20 tekrar; tohum M7.SEED + r). GA: sınıf içi tabakalı kişi bootstrap'ı, 2000, default_rng(20261204);",
             "her yinelemede 20 tekrarın AUC'si aynı yeniden örneklemle; model yeniden eğitilmez (GA model eğitimi oynaklığını içermez).",
             "Ek metrikler: kişi düzeyi, eşik 0, pozitif = suçlu; tekrar ortalaması. p değerleri permütasyonlardan sonra son raporda.", "",
             "## Y1, Y2, Y4, Y8", ""] + md_table([res[k] for k in ["Y1a", "Y1b", "Y1c", "Y1d", "Y1e", "Y2", "Y4a", "Y4b", "Y4c", "Y8a", "Y8b"]], False)
        L += ["", "## Y3 (Y1a modelleri; hedef sg2 24) ve Y3b (kaynak sg2 vs cg; hedef sg 45)", "",
              "| Analiz | S̄ (GA) | T̄ (GA) | Δ = S̄ − T̄ (GA) | Bootstrap p (Δ ≤ 0) | TRR (GA) |", "|---|---|---|---|---:|---|"]
        for nm, o in [("Y3", y3), ("Y3b", y3b)]:
            L.append(f"| {nm} | {f3(o['S_bar'])} ({f3(o['S_lo'])}–{f3(o['S_hi'])}) | {f3(o['T_bar'])} ({f3(o['T_lo'])}–{f3(o['T_hi'])}) | "
                     f"{f3(o['Delta'])} ({f3(o['D_lo'])}–{f3(o['D_hi'])}) | {fp(o['p_boot_Delta'])} | {f3(o['TRR'])} ({f3(o['TRR_lo'])}–{f3(o['TRR_hi'])}) |")
        L += ["", f"Y3b iç içe AUC (sg2 vs cg): {f3(res['Y3b']['auc'])} ({f3(res['Y3b']['ci_low'])}–{f3(res['Y3b']['ci_high'])}).", "",
              "## Y4 eşleştirilmiş farklar (tekrar bazında; GA aynı yeniden örneklemle)", "", "| Fark | Ortalama | %95 GA | Tekrar aralığı |", "|---|---:|---|---|"]
        for k, v in pair.items():
            L.append(f"| {k} | {f3(v['mean'])} | {f3(v['lo'])}–{f3(v['hi'])} | {f3(v['rep_min'])}–{f3(v['rep_max'])} |")
        L += ["", "## Y6 çözünürlük", ""] + md_table(y6, False)
        L += ["", f"Ek kontrol Y6 kanal–SVC–elemesiz = Y1a: tekrar AUC maks |fark| {y6chk['max_rep_auc_diff']:.2e}, kişi skoru maks |fark| {y6chk['max_score_diff']:.2e} → {'GEÇTİ' if y6chk['ok'] else 'TUTMADI'}.",
              f"Kanal − bölge (elemesiz): SVC {f3(claim6['svc'])}, LR {f3(claim6['lr'])}.", "",
              f"Y6 NaN hücre sayısı (öznitelik matrisi): {info['nan_cells']}.", "",
              "Y5 ve Y7 ayrı raporlarda (Y5_grup_ici_rapor, Y7_topografi_rapor). Y9 gerçek çalıştırması Y9 son raporunda.", ""]
        (OUT / f"Y_ara_rapor_{D}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
        print("\n".join(L)); return

    # ------------------------------------------------ final: analiz raporları ve CSV'ler
    def write(g, title, lines, df):
        df.to_csv(OUT / f"{g}_sonuc_{D}.csv", index=False, encoding="utf-8-sig")
        (OUT / f"{g}_rapor_{D}.md").write_text("\n".join([f"# {g} raporu (v1, 2026-12-04): {title}", "",
                                                          "Tanım: analysis_definitions, \"Y TANIMLARI\" (commit f8dd968). Ortak yöntem: Y_ara_rapor'daki açıklama; "
                                                          "p = (k + 1)/(N + 1), permütasyon başına 20 tekrar, tohum M7.SEED + 900000 + 50 i + r.", ""] + lines) + "\n", encoding="utf-8")
    write("Y1", "ana model ve duyarlılık", md_table([res[k] for k in GROUPS["Y1"]], True) + ["", "Çoklu karşılaştırma düzeltmesi yok; Y1a dışındaki p'ler betimsel."],
          pd.DataFrame([res[k] for k in GROUPS["Y1"]]))
    write("Y2", "bütün suçlular", md_table([res["Y2"]], True), pd.DataFrame([res["Y2"]]))
    L3 = ["| Analiz | S̄ (GA) | T̄ (GA) | Δ (GA) | Bootstrap p (Δ ≤ 0) | TRR (GA) | T̄ sıfır ort. | T̄ perm p (N) |", "|---|---|---|---|---:|---|---:|---|"]
    for nm, o in [("Y3 (hedef sg2)", y3), ("Y3b (ters; hedef sg)", y3b)]:
        L3.append(f"| {nm} | {f3(o['S_bar'])} ({f3(o['S_lo'])}–{f3(o['S_hi'])}) | {f3(o['T_bar'])} ({f3(o['T_lo'])}–{f3(o['T_hi'])}) | "
                  f"{f3(o['Delta'])} ({f3(o['D_lo'])}–{f3(o['D_hi'])}) | {fp(o['p_boot_Delta'])} | {f3(o['TRR'])} ({f3(o['TRR_lo'])}–{f3(o['TRR_hi'])}) | "
                  f"{f3(o.get('T_null_mean', np.nan))} | {fp(o.get('T_p_perm', np.nan))} ({o.get('T_n_perm', '—')}) |")
    L3 += ["", "Y3b iç içe doğrulama (sg2 vs cg):", ""] + md_table([res["Y3b"]], True) + \
          ["", "S_k: kat k'de held-out cg vs held-out pozitif (Y3: sg; Y3b: sg2); T_k: held-out cg vs bütün hedef (Y3: sg2 24; Y3b: sg 45); 100 kat.",
           "Ortak bootstrap: cg, pozitif ve hedef için çok terimli ağırlıklar (aynı ağırlıklar bütün katlarda), 07g ağırlıklı AUC; 2000; default_rng(20261204).",
           f"Ağırlık toplamı 0 olduğu için dışarıda kalan kat değerlendirmesi: Y3 {y3['boot_skipped_fold_evals']}, Y3b {y3b['boot_skipped_fold_evals']}.",
           "Y3b için GA'lar Y3'ün ortak bootstrap yöntemiyle hesaplandı (tanımda Y3b için ayrıca belirtilmemişti)."]
    write("Y3", "çapraz kohort transferi (CTV)", L3, pd.DataFrame([dict(analysis="Y3", **y3), dict(analysis="Y3b", **y3b)]))
    L4 = md_table([res[k] for k in GROUPS["Y4"]], True) + ["", "| Eşleştirilmiş fark | Ortalama | %95 GA | Tekrar aralığı |", "|---|---:|---|---|"]
    for k, v in pair.items():
        L4.append(f"| {k} | {f3(v['mean'])} | {f3(v['lo'])}–{f3(v['hi'])} | {f3(v['rep_min'])}–{f3(v['rep_max'])} |")
    L4 += ["", "Değişkenler: yaş (participants.tsv), kayıt saati (01 audit preprocessed; saat + dakika/60), EMG (02 subject_qc emg_slope_median_all)."]
    write("Y4", "karıştırıcılar", L4, pd.concat([pd.DataFrame([res[k] for k in GROUPS["Y4"]]),
                                                 pd.DataFrame([dict(analysis=k, **v) for k, v in pair.items()])], ignore_index=True))
    L6 = md_table(y6, False) + ["", f"Ek kontrol Y6 kanal–SVC–elemesiz = Y1a: tekrar AUC maks |fark| {y6chk['max_rep_auc_diff']:.2e}, "
                                    f"kişi skoru maks |fark| {y6chk['max_score_diff']:.2e} → {'GEÇTİ' if y6chk['ok'] else 'TUTMADI'}.",
                                    f"\"Bölge ortalaması örüntüyü siliyor\" kuralı (elemesiz; kanal − bölge ≥ 0,10 iki sınıflandırıcıda): "
                                    f"SVC {f3(claim6['svc'])}, LR {f3(claim6['lr'])} → {'KULLANILIR' if claim6_ok else 'KULLANILMAZ'}.",
                                    f"Öznitelik matrisindeki NaN sayısı: {info['nan_cells']}. Kişi başına dışlanan kanal medyanı {np.median(info['n_excluded_per_subject']):.0f}."]
    write("Y6", "çözünürlük", L6, pd.DataFrame(y6))
    write("Y8", "ön bölge", md_table([res[k] for k in GROUPS["Y8"]], True), pd.DataFrame([res[k] for k in GROUPS["Y8"]]))

    # Y9
    rp = pd.read_csv(OUT / f"Y9_sizinti_{D}_reps.csv")
    P9 = [json.loads(l) for l in (OUT / f"Y9_perm_ckpt_{D}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    P9 = {d["perm"]: d for d in P9}
    old = pd.read_csv(OUT / "04b_leakage_v1_2026-10-01_results.csv").query("variant=='primary'").set_index(["cell", "model"])
    r9 = []
    for (c, m), g in rp.groupby(["cell", "model"]):
        sh = pd.DataFrame([P9[i][f"{c}_{m}"] for i in sorted(P9)])
        r9.append(dict(cell=c, model=m, folds=5, n_reps=len(g), row_auc=g.row_auc.mean(), subj_auc=g.subj_auc.mean(), row_acc=g.row_acc.mean(),
                       row_ba=g.row_ba.mean(), subj_ba=g.subj_ba.mean(), n_shuffled=len(sh), shuf_row_auc=sh.row_auc.mean(),
                       shuf_row_auc_p2_5=np.percentile(sh.row_auc, 2.5), shuf_row_auc_p97_5=np.percentile(sh.row_auc, 97.5),
                       shuf_subj_auc=sh.subj_auc.mean(), shuf_subj_auc_p2_5=np.percentile(sh.subj_auc, 2.5),
                       shuf_subj_auc_p97_5=np.percentile(sh.subj_auc, 97.5), shuf_row_acc=sh.row_acc.mean(),
                       old10_row_auc=old.loc[(c, m), "row_auc"], old10_subj_auc=old.loc[(c, m), "subj_auc"]))
    r9 = pd.DataFrame(r9)
    L9 = ["04-B primary varyant (CAR_FREC_DATS.mat; 112 kişi, 448 satır). N1: tüm veride seçim + satır bazlı 5 kat; N2: satır bazlı 5 kat, seçim kat içinde.",
          "Karıştırılmış etiket: 200 permütasyon × 1 tekrar (betimsel; test değil).", "",
          "| Hücre | Model | Satır AUC | Kişi AUC | Satır doğruluk | Karıştırılmış satır AUC (2,5–97,5) | Karıştırılmış kişi AUC (2,5–97,5) | Karıştırılmış satır doğruluk | Eski 10 kat satır / kişi AUC |",
          "|---|---|---:|---:|---:|---|---|---:|---|"]
    for r in r9.itertuples():
        L9.append(f"| {r.cell} | {r.model} | {f3(r.row_auc)} | {f3(r.subj_auc)} | {f3(r.row_acc)} | {f3(r.shuf_row_auc)} ({f3(r.shuf_row_auc_p2_5)}–{f3(r.shuf_row_auc_p97_5)}) | "
                  f"{f3(r.shuf_subj_auc)} ({f3(r.shuf_subj_auc_p2_5)}–{f3(r.shuf_subj_auc_p97_5)}) | {f3(r.shuf_row_acc)} | {f3(r.old10_row_auc)} / {f3(r.old10_subj_auc)} |")
    L9 += ["", "N1/N2 5 kat: 04b.run_simple içe aktarıldı; işçi süreçlerinde içe aktarılmış modülün NAIVE_FOLDS sabiti 5 yapıldı (04b dosyası değişmedi).",
           "Karıştırma: M7.perm_labels(y, g, i) (ortak tanım); tohum M7.SEED + 900000 + 50 i. Eski 04b sıfırı farklı üreteç kullanıyordu."]
    write("Y9", "sızıntı (5 kat)", L9, r9)

    # ------------------------------------------------ özet
    y5 = pd.read_csv(OUT / f"Y5_grup_ici_{D}_sonuc.csv"); cl7 = pd.read_csv(OUT / f"Y7_topografi_{D}_kumeler.csv")
    o1 = res["Y1a"]; auc1, p1, auc4c = o1["auc"], o1["p_perm"], res["Y4c"]["auc"]
    if auc1 < 0.65 or p1 > 0.05:
        rule, dec = f"Kural 1: Y1a AUC {auc1:.3f} < 0,65 ya da p {p1:.4f} > 0,05", "BIRAK (yalnız yöntem)"
    elif auc1 >= 0.70 and p1 <= 0.01:
        rule = f"Kural 2: Y1a AUC {auc1:.3f} ≥ 0,70 ve p {p1:.4f} ≤ 0,01; Y4c AUC {auc4c:.3f} " + ("≥ 0,65" if auc4c >= 0.65 else "< 0,65")
        dec = "DEVAM" if auc4c >= 0.65 else "KAYMA (ana katkı CTV ve karıştırıcı ayrıştırması)"
    else:
        rule, dec = f"Kural 3: Y1a AUC {auc1:.3f}, p {p1:.4f} (0,65 ≤ AUC < 0,70 ya da 0,01 < p ≤ 0,05)", "KAYMA"
    c7 = cl7[(cl7.test == "Y7") & (cl7.cluster_p < 0.0125) & (cl7.frac_C_block > 0.5)]
    T = ["| Analiz | Ana sayı | %95 GA | p (N) |", "|---|---|---|---|"]
    for k in ["Y1a", "Y1b", "Y1c", "Y1d", "Y1e", "Y2", "Y3b", "Y4a", "Y4b", "Y4c", "Y8a", "Y8b"]:
        o = res[k]; T.append(f"| {k}: {o['desc']} | AUC {f3(o['auc'])} | {f3(o['ci_low'])}–{f3(o['ci_high'])} | "
                             f"{fp(o.get('p_perm', np.nan))} ({o.get('n_perm', '—')}) |")
    T += [f"| Y3: S̄ (sg vs cg, aynı katlar) | {f3(y3['S_bar'])} | {f3(y3['S_lo'])}–{f3(y3['S_hi'])} | — |",
          f"| Y3: T̄ (held-out cg vs sg2) | {f3(y3['T_bar'])} | {f3(y3['T_lo'])}–{f3(y3['T_hi'])} | {fp(y3.get('T_p_perm', np.nan))} ({y3.get('T_n_perm', '—')}) |",
          f"| Y3: Δ = S̄ − T̄ | {f3(y3['Delta'])} | {f3(y3['D_lo'])}–{f3(y3['D_hi'])} | bootstrap {fp(y3['p_boot_Delta'])} |",
          f"| Y3: TRR | {f3(y3['TRR'])} | {f3(y3['TRR_lo'])}–{f3(y3['TRR_hi'])} | — |",
          f"| Y3b: T̄ ters (held-out cg vs sg) | {f3(y3b['T_bar'])} | {f3(y3b['T_lo'])}–{f3(y3b['T_hi'])} | {fp(y3b.get('T_p_perm', np.nan))} ({y3b.get('T_n_perm', '—')}) |",
          f"| Y3b: Δ / TRR | {f3(y3b['Delta'])} / {f3(y3b['TRR'])} | Δ {f3(y3b['D_lo'])}–{f3(y3b['D_hi'])} | bootstrap {fp(y3b['p_boot_Delta'])} |"]
    for k, v in pair.items():
        T.append(f"| Y4 fark {k} | {f3(v['mean'])} | {f3(v['lo'])}–{f3(v['hi'])} | — |")
    for o in y6:
        T.append(f"| {o['analysis']} | AUC {f3(o['auc'])} | {f3(o['ci_low'])}–{f3(o['ci_high'])} | — |")
    for r in r9.itertuples():
        T.append(f"| Y9 {r.cell} {r.model} (5 kat) | satır AUC {f3(r.row_auc)}, kişi AUC {f3(r.subj_auc)} | karıştırılmış satır AUC {f3(r.shuf_row_auc)} "
                 f"({f3(r.shuf_row_auc_p2_5)}–{f3(r.shuf_row_auc_p97_5)}) | — |")
    for r in cl7.sort_values(["test", "band", "cluster_p"]).itertuples():
        T.append(f"| {r.test} küme {r.band} {r.sign} ({r.n_channels} kanal; C oranı {r.frac_C_block:.2f}) | g {r.hedges_g_clustermean:.2f}; tepe t {r.peak_t:.2f} | — | {fp(r.cluster_p)} (5000) |")
    for r in y5.itertuples():
        T.append(f"| Y5 {r.group}: {r.test} | {f3(r.estimate)} | {f3(r.ci_low)}–{f3(r.ci_high)} | betimsel {fp(r.p_descriptive)} |")
    Z = ["# Y özet raporu (v1, 2026-12-04)", "",
         "Tanım: analysis_definitions, \"Y TANIMLARI\" (commit f8dd968; sonuçlardan önce). Ayrıntılar: Y1–Y9 raporları ve sonuç CSV'leri, YF_dogrulama, Y_sure, Y_ara_rapor.",
         "AUC = 20 tekrarın kişi AUC ortalaması; GA = sınıf içi tabakalı kişi bootstrap'ı (model yeniden eğitilmez); p = (k + 1)/(N + 1).", "",
         "## Ana sayılar", ""] + T + [
         "", "## Devam/bırak ölçütünün mekanik uygulaması", "",
         f"- Y1a AUC = {auc1:.4f}; Y1a permütasyon p = {p1:.4f} (N = {o1.get('n_perm')}); Y4c AUC = {auc4c:.4f}.",
         f"- Uygulanan kural: {rule}.", f"- **Sonuç: {dec}.**", "",
         "## İddia kuralları", "",
         f"- Y6 \"bölge ortalaması örüntüyü siliyor\": elemesiz sütunda kanal − bölge = SVC {f3(claim6['svc'])}, LR {f3(claim6['lr'])}; "
         f"eşik ≥ 0,10 (ikisinde de) → **{'KULLANILIR' if claim6_ok else 'KULLANILMAZ'}**.",
         f"- Y7 \"ön bölgede yoğunlaşma\": Y7'de küme p < 0,0125 ve C bloğu oranı > 0,5 olan küme sayısı {len(c7)} → **{'KULLANILIR' if len(c7) else 'KULLANILMAZ'}**"
         + ("" if not len(c7) else " (" + "; ".join(f"{r.band} {r.sign}, {r.n_channels} kanal, p {r.cluster_p:.4f}, C {r.frac_C_block:.2f}" for r in c7.itertuples()) + ")") + ".",
         f"- Ek kontrol Y6 kanal–SVC–elemesiz = Y1a: {'GEÇTİ' if y6chk['ok'] else 'TUTMADI'} (maks |fark| {max(y6chk['max_rep_auc_diff'], y6chk['max_score_diff']):.1e}).", "",
         "## Tanımdan sapmalar ve yorum gerektiren uygulama ayrıntıları", ""] + DEVIATIONS + [""]
    (OUT / f"Y_ozet_{D}.md").write_text("\n".join(Z) + "\n", encoding="utf-8")
    print("\n".join(Z))


DEVIATIONS = [
    "1. Y1e uzun blok A: 07de'de A fonksiyonu yok. A, 07de.longblock_B ile aynı kesit/Welch/bantlarla, 07.subject_features'taki formülle (log10 bant gücü) "
    "YF betiğinde hesaplandı (B, 07de'den içe aktarıldı ve kayıtlı dosyalarla birebir aynı).",
    "2. Y9 5 kat: 04b.run_simple katsayısını modül sabiti NAIVE_FOLDS'tan alıyor; işçi süreçlerinde içe aktarılan modülde bu sabit 5 yapıldı. 04b dosyası değişmedi, kod kopyalanmadı.",
    "3. Y9 karıştırma: ortak tanımdaki M7.perm_labels(y, g, i) ve tohum M7.SEED + 900000 + 50 i kullanıldı (eski 04b sıfırı farklı üreteç kullanıyordu); SVM ve RF aynı karıştırmayı görür.",
    "4. Y6 eleme hücreleri: pipeline'ın başına SimpleImputer(medyan) her eleme hücresinde (kanal, bölge, global) eklendi; bölge/global matrislerinde NaN yoksa etkisizdir (NaN sayısı Y6 raporunda).",
    "5. Y6 referans satırı: 14 ROI özniteliğinde NaN olabileceği için (iaf_fooof) SimpleImputer(medyan) eklendi; sınıflandırıcı Y6'daki L2 LR tanımı "
    "(StandardScaler → SelectKBest aynı k ızgarası → LR, C ∈ {0,01; 0,1; 1; 10}); kişi başına tek satır. 03'teki class_weight='balanced' ve C ızgarası kullanılmadı.",
    "6. L2 LogisticRegression: max_iter = 10000 (tanımda belirtilmemişti); diğer parametreler sklearn 1.7.1 varsayılanı (lbfgs).",
    "7. Y3b GA: tanımda yöntem belirtilmemişti; Y3'ün ortak çok terimli bootstrap'ı (cg 66, sg2 24, hedef sg 45) uygulandı.",
    "8. Y4b: StandardScaler bütün sütunlarda (EEG + üç değişken), ardından SelectKBest yalnız EEG sütunlarında (EEGSelect); Y4c: Residualizer → StandardScaler → SelectKBest → SVC.",
    "9. Y5 rank-biserial r = 2U₁/(n₁n₂) − 1; pozitif = birinci alt grubun (kullanan; tabaka 1) skoru yüksek. Spearman bootstrap'ında kişi çiftleri, rank-biserial'de iki alt grup ayrı yeniden örneklendi.",
    "10. Y7: iki örneklem t eşit varyanslı (mne.stats.ttest_ind_no_p); küme Hedges g'si kişi başına küme kanalları ortalaması üzerinden; aynı seed her bant ve karşılaştırmada. "
    "Y7c arındırılmamış öznitelikle (tanımda arındırma yalnız Y7b için).",
    "11. Kişi sırası alfabetik (02 psd_full sırası); grup = kişi indeksi. Yöntem doğrulaması 07'nin kişi sırasıyla yapıldı (katlama kişi sırasına bağlıdır).",
    "12. Bootstrap uygulaması: her yinelemede rng.choice ile sınıf içi indeksler çekilip sayım ağırlığına çevrildi (aynı yeniden örneklem, 20 tekrar).",
    "13. Süre ölçümü (Aşama 2) permütasyon i = 0 ile, bütün aileler aynı anda çalışırken yapıldı; ölçüm sonuçları permütasyon checkpoint'ine yazılmadı.",
    "14. Permütasyonlar bittikten sonra (2026-12-05 08:25) bilgisayar dondu ve zorla yeniden başlatıldı. Bütün checkpoint'ler satır satır denetlendi "
    "(JSON ayrıştırma, NUL baytı, son satırın tamlığı, yinelenen ya da eksik permütasyon, sonlu olmayan değer): bozuk satır yok, sayılar tam "
    "(Y1a ve Y2 1000; Y1b–e, Y3b, Y4c, Y8a–b 200; Y9 200 × 1; gerçek 25 analiz × 20 tekrar). Yeniden hesaplanan permütasyon yok.",
]


if __name__ == "__main__":
    main()
