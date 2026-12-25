"""Z raporu (v1, 2026-12-24) - yalnız kayıtlı dosyalardan nokta değerler, GA, permütasyon p ve CSV'ler (tanım: analysis_definitions, "Z TANIMLARI").
Yeni model eğitimi yok.

  --mode kisa   : Z1 tabloları, Z0a, Z2a, Z5a, Z5b, Z5c (eğitim yok) ve denetimler; ekrana yazar
  --mode ara    : analysis/Z_ara_rapor_v1_2026-12-24.md (bütün nokta değerler ve aralıklar; permütasyon yok)
  --mode final  : analysis/Z_rapor_v1_2026-12-24.md ve Z<no>_sonuc_v1_2026-12-24.csv (dört ondalık)
Okur:  analysis/Y_gercek_ckpt_v1_2026-12-04.jsonl, Y1_sonuc_v1_2026-12-04.csv, Y3_sonuc_v1_2026-12-04.csv, Y1a_perm_ckpt_v1_2026-12-04.jsonl,
       Z_gercek_ckpt_v1_2026-12-24.jsonl, Z_altorneklem_ckpt_v1_2026-12-24.jsonl, Z<ad>_perm_ckpt_v1_2026-12-24.jsonl,
       Z1_zamanlama_v2_2026-12-25_kisiler.csv, Z1_zamanlama_v2_2026-12-25_basliklar.csv, Z0a_katlama_v1_2026-12-24.csv, Z_sure_olcum_v1_2026-12-24.csv
"""
from pathlib import Path
import argparse, importlib, json, sys, warnings
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT)); sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ZC = importlib.import_module("Z_ctv_v1_2026-12-24")
ZR = importlib.import_module("Z_calistir_v1_2026-12-24")
YRP = importlib.import_module("Y_rapor_v1_2026-12-04")
YR = importlib.import_module("Y_calistir_v1_2026-12-04")
M7, YC = ZC.M7, ZC.YC
D = "v1_2026-12-24"
ARA = "Z_ara_rapor_v2_2026-12-25.md"   # v1: Z1 başlık sayımı hatalı (sapmalar 13)
REPS = 20


def f4(x):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.4f}"


def ci(t):
    return f"{f4(t[0])} ({f4(t[1])} – {f4(t[2])})"


def fp(p):
    return "—" if p is None or not np.isfinite(p) else f"{p:.4f}"


# ---------------------------------------------------------------- yükleme
def load_ck(fn, keyname="name"):
    R = {}
    if not fn.exists(): return R
    for l in fn.read_text(encoding="utf-8").splitlines():
        if l.strip():
            d = json.loads(l); R.setdefault(d[keyname], {})[d["rep"]] = d["folds"]
    return R


def load_sub():
    R = {}
    fn = OUT / f"Z_altorneklem_ckpt_{D}.jsonl"
    if not fn.exists(): return R
    for l in fn.read_text(encoding="utf-8").splitlines():
        if l.strip():
            d = json.loads(l); e = R.setdefault(d["name"], {}).setdefault(d["draw"], dict(subjects=d["subjects"], reps={}))
            assert e["subjects"] == d["subjects"]; e["reps"][d["rep"]] = d["folds"]
    return R


def load_perm(fn):
    if not fn.exists(): return None
    rows = [json.loads(l) for l in fn.read_text(encoding="utf-8").splitlines() if l.strip()]
    return pd.DataFrame(rows)


def perm_check(df, N):
    """Eksik, yinelenen ya da sonlu olmayan kayıt."""
    dup = int(df.perm.duplicated().sum())
    miss = sorted(set(range(N)) - set(df.perm))
    nonfin = int((~np.isfinite(df[[c for c in ["auc", "T"] if c in df]].values)).sum())
    return dict(n=len(df), duplicated=dup, missing=len(miss), nonfinite=nonfin, extra=int((df.perm >= N).sum()))


def jt(spec_like, folds):
    o, _, _ = YRP.joint_transfer(spec_like, folds, False, None)
    return o


def jt_tuple(o):
    return dict(S_bar=(o["S_bar"], o["S_lo"], o["S_hi"]), T_bar=(o["T_bar"], o["T_lo"], o["T_hi"]), Delta=(o["Delta"], o["D_lo"], o["D_hi"]),
                p_boot_Delta=o["p_boot_Delta"], boot_skipped=o["boot_skipped_fold_evals"])


# ---------------------------------------------------------------- hesaplar
def compute(mode):
    final = mode == "final"
    S, info, _ = ZR.build_specs()
    T, g_of = info["T"], info["g_of"]
    Y = YRP.load_real(); Y1a = Y["Y1a"]
    y1 = pd.read_csv(OUT / "Y1_sonuc_v1_2026-12-04.csv").set_index("analysis").loc["Y1a"]
    y3 = pd.read_csv(OUT / "Y3_sonuc_v1_2026-12-04.csv").set_index("analysis").loc["Y3"]
    SY, _ = YR.build_specs()
    ys111 = SY["Y1a"]["y_subj"]; ids111 = SY["Y1a"]["ids"]
    assert ids111 == info["S111"]
    S_y1a = ZC.S_of(Y1a, len(ys111))
    res = dict(stop=[], notes=[])

    # ---- Z1 tabloları
    K = T.reset_index()
    z1 = dict(cross=pd.crosstab(K.pattern, K.group), months=K.groupby(["pattern", "group"]).rec_month.agg(lambda s: ", ".join(sorted(s.unique()))),
              k2k3=K.groupby("pattern")[["K2", "K3"]].describe(percentiles=[.25, .5, .75])[[("K2", "25%"), ("K2", "50%"), ("K2", "75%"),
                                                                                         ("K3", "25%"), ("K3", "50%"), ("K3", "75%")]],
              alt={t: pd.crosstab(K[f"pattern_K2_{t}"], K.group) for t in ["59.80", "59.86"]},
              changed=K[K.pattern != K.pattern_audit2][["subject", "group", "pattern_audit2", "pattern", "K2", "K2_audit2", "K3"]],
              waves=(int((K.wave == "erken").sum()), int((K.wave == "geç").sum())),
              hdr_ver=pd.crosstab(K.eeglab_version, K.group), hdr_ref=pd.crosstab(K.ref, K.group),
              hdr_ica=K.groupby("group").n_ica_comp.agg(["min", "median", "max"]),
              hist=pd.read_csv(OUT / "Z1_zamanlama_v2_2026-12-25_basliklar.csv").drop(columns=["metin"]))
    exp = {(1, "sg"): 44, (1, "sg2"): 5, (1, "cg"): 22, (2, "sg"): 0, (2, "sg2"): 2, (2, "cg"): 24, (3, "sg"): 1, (3, "sg2"): 17, (3, "cg"): 20}
    a2 = pd.crosstab(K.pattern_audit2, K.group)
    z1["audit_counts_ok"] = all((int(a2.loc[p, g]) if (p in a2.index and g in a2.columns) else 0) == v for (p, g), v in exp.items())
    if z1["waves"] != (17, 49): res["stop"].append(f"kontrol dalgaları {z1['waves']} (beklenen 17 ve 49)")
    res["Z1"] = z1

    # ---- Z0a
    z0a = OUT / f"Z0a_katlama_{D}.csv"
    res["Z0a"] = pd.read_csv(z0a) if z0a.exists() else None

    # ---- Z2a (Y1a kayıtlı skorları)
    pat = np.array([T.loc[s, "pattern"] for s in ids111]); grp = np.array([g_of[s] for s in ids111])
    z2a = {}
    sgp1 = np.where((grp == "sg") & (pat == 1))[0]
    for k in [1, 2, 3]:
        c = np.where((grp == "cg") & (pat == k))[0]; ix = np.r_[sgp1, c]
        z2a[f"Örüntü 1 sg – Örüntü {k} cg"] = ZC.auc_ci(S_y1a[:, ix], np.r_[np.ones(len(sgp1), int), np.zeros(len(c), int)])
    c1, c2 = np.where((grp == "cg") & (pat == 1))[0], np.where((grp == "cg") & (pat == 2))[0]
    z2a["Örüntü 1 cg (1) – Örüntü 2 cg (0)"] = ZC.auc_ci(S_y1a[:, np.r_[c1, c2]], np.r_[np.ones(len(c1), int), np.zeros(len(c2), int)])
    res["Z2a"] = z2a

    # ---- Z5 (Y1a ve Y3 kayıtlı skorları)
    lo = ZC.loo_ctv(Y1a, ys111, 24)
    res["Z5a_all"] = ZC.loo_summary(lo); res["Z5a_sg2"] = ZC.loo_summary(lo, roles=("hedef",))
    res["Z5a_check"] = (lo.S_bar.size, 111 + 24)
    sg2_ids = SY["Y1a"]["tids"]
    res["Z5a_names"] = lambda role, i: ids111[i] if role == "kaynak" else sg2_ids[i]
    t = ZC.thr0_gd(S_y1a, ys111, Y1a, 24)
    res["Z5bc"] = t; res["GD_random"] = ZC.gd_random(45, 66)
    chk = max(abs(t["Sensitivity"][0] - y1.Sensitivity), abs(t["Specificity"][0] - y1.Specificity), abs(t["BA"][0] - y1.BA), abs(t["GD_src"][0] - y1.GD))
    res["Z5_check_Y1"] = chk
    if chk > 1e-10: res["stop"].append(f"Z5 sg–cg nokta değerleri Y1_sonuc ile aynı değil (|fark| {chk:.2e})")
    res["Y1a"] = dict(auc=(y1.auc, y1.ci_low, y1.ci_high))
    res["Y3"] = dict(S_bar=(y3.S_bar, y3.S_lo, y3.S_hi), T_bar=(y3.T_bar, y3.T_lo, y3.T_hi), Delta=(y3.Delta, y3.D_lo, y3.D_hi))
    if mode == "kisa":
        return res, S, info

    # ---- gerçek çalıştırmalar
    R = load_ck(OUT / f"Z_gercek_ckpt_{D}.jsonl")
    for k in list(R):
        assert sorted(R[k]) == list(range(REPS)), k
    def a_of(name, ys):
        Sx = ZC.S_of(R[name], len(ys)); return ZC.auc_ci(Sx, ys)
    sp = lambda k: dict(y_subj=S[k]["y_subj"], tids=S[k]["tids"])
    res["Z0b"] = dict(auc=a_of("Z0b", S["Z0b"]["y_subj"]), **jt_tuple(jt(sp("Z0b"), R["Z0b"])))
    res["Z0c"] = dict(auc=a_of("Z0c", S["Z0c"]["y_subj"]), **jt_tuple(jt(sp("Z0c"), R["Z0c"])))
    res["Z2b"] = dict(auc=a_of("Z2b", S["Z2b"]["y_subj"]))
    res["Z3a"] = dict(auc=a_of("Z3a", S["Z3a"]["y_subj"]))
    res["Z3b"] = dict(auc=a_of("Z3b", S["Z3b"]["y_subj"]), j4=ZC.joint4(R["Z3b"], S["Z3b"]["y_subj"], S["Z3b"]["tlab"]))
    # Z4 ve kayıtlı Y4c denetimi
    S4 = ZC.S_of(R["Z4"], 111); S4y = ZC.S_of(Y["Y4c"], 111)
    d4 = float(np.abs(S4 - S4y).max()); res["Z4_check"] = d4
    if d4 > 1e-10: res["stop"].append(f"Z4 kaynak skorları kayıtlı Y4c skorlarıyla aynı değil (|fark| {d4:.2e})")
    res["Z4"] = dict(auc=ZC.auc_ci(S4, ys111), **jt_tuple(jt(sp("Z4"), R["Z4"])))
    # Z1 modelleri
    M = ZR.timing_specs(info); z1m = {}
    for nm, v in M.items():
        o = dict(auc=a_of(nm, v["ys"]))
        if v["tss"]:
            o.update(jt_tuple(jt(dict(y_subj=v["ys"], tids=v["tss"]), R[nm])))
        z1m[nm] = o
    res["Z1m"] = z1m
    # alt örneklemler
    SB = load_sub(); sub = {}
    for name, ref in [("Z2c", res["Z2b"]["auc"]["auc"]), ("Z6", res["Z0c"]["auc"]["auc"])]:
        if name not in SB: continue
        a = []
        for j in sorted(SB[name]):
            e = SB[name][j]
            if sorted(e["reps"]) != list(range(REPS)): continue      # tamamlanmamış çekiliş (n_draw raporda)
            ys = np.array([int(g_of[s] == "sg") for s in e["subjects"]])
            a.append(np.mean([roc_auc_score(ys, ZC.S_of({0: e["reps"][r]}, len(ys))[0]) for r in range(REPS)]))
        a = np.array(a)
        if mode == "final" and len(a) != ZR.N_DRAW: res["stop"].append(f"{name}: {len(a)} tamamlanmış çekiliş (beklenen {ZR.N_DRAW})")
        sub[name] =dict(n_draw=len(a), median=np.median(a), p2_5=np.percentile(a, 2.5), p97_5=np.percentile(a, 97.5), ref=ref,
                         share_le_ref=float(np.mean(a <= ref)), n_pos=int(ys.sum()), n_neg=int((ys == 0).sum()))
    res["sub"] = sub
    if final:
        P = {}
        for k, N in [("Z3a", 1000), ("Z2b", 1000), ("Z0b", None)]:
            df = load_perm(OUT / f"{k}_perm_ckpt_{D}.jsonl")
            if df is None: continue
            N = N or (1000 if len(df) > 200 else 200)
            P[k] = dict(df=df.drop_duplicates("perm").sort_values("perm"), check=perm_check(df, N), N=N)
        res["perm"] = P
        old = load_perm(OUT / "Y1a_perm_ckpt_v1_2026-12-04.jsonl").drop_duplicates("perm")
        res["old_null"] = old
        sure = OUT / f"Z_sure_olcum_{D}.csv"
        res["sure"] = pd.read_csv(sure) if sure.exists() else None
    return res, S, info


# ---------------------------------------------------------------- yazdırma
def lines_kisa(res, info):
    L = []
    z1 = res["Z1"]
    L += ["## Z1 kayıt zamanlaması: tablolar", "", "Örüntü × grup (yuvarlanmamış süreler):", "", z1["cross"].to_markdown(), "",
          f"İki ondalıklı denetim dosyasıyla beklenen sayılar (44/5/22; 0/2/24; 1/17/20): {'AYNI' if z1['audit_counts_ok'] else 'FARKLI'}.",
          "Yuvarlanmamış sürelerle sınıfı değişen kişiler: " + ("yok." if z1["changed"].empty else ""), ""]
    if not z1["changed"].empty:
        L += [z1["changed"].to_markdown(index=False), ""]
    for t, tab in z1["alt"].items():
        L += [f"K2 eşiği {t} s:", "", tab.to_markdown(), ""]
    L += ["Kayıt ayları (örüntü × grup):", "", z1["months"].to_frame().to_markdown(), "",
          "K2 ve K3 (s) çeyrekleri ve ortancası, örüntü başına:", "", z1["k2k3"].round(4).to_markdown(), "",
          f"Kontrol dalgaları: erken {z1['waves'][0]}, geç {z1['waves'][1]}.", "",
          "Dosya başlığı dökümü (yorum yok). EEGLAB sürümü × grup:", "", z1["hdr_ver"].to_markdown(), "", "Referans × grup:", "", z1["hdr_ref"].to_markdown(), "",
          "ICA bileşen sayısı:", "", z1["hdr_ica"].to_markdown(), "",
          f"İşlem geçmişi metni: kimlik, dosya adı, yol, tarih ve saat çıkarıldıktan sonra {len(z1['hist'])} farklı metin. Dağılım:", "",
          z1["hist"].to_markdown(index=False), ""]
    z = res["Z0a"]
    if z is not None:
        L += ["## Z0a eski katlamanın kat bileşimi (eğitim yok)", "", z.to_markdown(index=False), ""]
    L += ["## Z2a (Y1a kayıtlı skorları)", "", "| Karşılaştırma | n+ / n− | AUC (GA) |", "|---|---|---|"]
    for k, o in res["Z2a"].items():
        L.append(f"| {k} | {o['n_pos']} / {o['n_neg']} | {ci((o['auc'], o['lo'], o['hi']))} |")
    nm = res["Z5a_names"]
    L += ["", "## Z5a tek kişi değerlendirmeden çıkarılınca (Y1a/Y3 kayıtlı skorları; kişi eğitimden çıkarılmış olmaz)", "",
          "| Kapsam | Ölçü | En küçük (kişi) | En büyük (kişi) |", "|---|---|---|---|"]
    for lab, sm in [("135 kişi", res["Z5a_all"]), ("yalnız 24 sg2", res["Z5a_sg2"])]:
        for k, v in sm.items():
            L.append(f"| {lab} | {k} | {f4(v['min'])} ({nm(v['min_role'], v['min_index'])}) | {f4(v['max'])} ({nm(v['max_role'], v['max_index'])}) |")
    t = res["Z5bc"]
    L += ["", "## Z5b eşik 0 ve Z5c Golden Distance (Y1a/Y3 kayıtlı skorları)", "", "| Ölçü | Değer (GA) |", "|---|---|"]
    for k, lab in [("Sensitivity", "Duyarlılık (sg)"), ("Specificity", "Özgüllük (cg)"), ("BA", "Dengeli doğruluk"),
                   ("n_misclassified", "Yanlış sınıflanan ortalama kişi sayısı (111 kişiden)"), ("tgt_above0", "sg2'de skoru 0'ın üstünde olan pay (100 kat ort.)"),
                   ("GD_src", "GD sg–cg"), ("GD_tgt", "GD sg2–cg (aynı eşik)"), ("GD_diff", "GD farkı (sg2 − sg)")]:
        L.append(f"| {lab} | {ci(t[k])} |")
    L += [f"| GD rastgele atama (45/66; herkese yarı yarıya) | {f4(res['GD_random'])} |", "",
          f"Denetim: sg–cg nokta değerleri Y1_sonuc'taki Sensitivity, Specificity, BA ve GD ile en büyük |fark| {res['Z5_check_Y1']:.1e}.", ""]
    return L


def row_auc(lab, o):
    a = o["auc"]; return f"| {lab} | {a['n_pos']} / {a['n_neg']} | {ci((a['auc'], a['lo'], a['hi']))} | {f4(a['rep_min'])}–{f4(a['rep_max'])} |"


def lines_main(res, S, final):
    L = ["## Model eğitimli Z analizleri", "", "| Analiz | n+ / n− | Kişi AUC (GA) | Tekrar aralığı |", "|---|---|---|---|"]
    for k, lab in [("Z0b", "Z0b sg–cg, yeni katlama"), ("Z0c", "Z0c sg2–cg, yeni katlama"), ("Z2b", "Z2b Örüntü 1 sg–cg, yeni katlama"),
                   ("Z3a", "Z3a erken (1) – geç (0) kontrol dalgası, yeni katlama"), ("Z3b", "Z3b sg – geç kontrol (kaynak), yeni katlama"),
                   ("Z4", "Z4 = Y4c yeniden (eski katlama)")]:
        L.append(row_auc(lab, res[k]))
    L += ["", "| CTV | Hedef | S̄ (GA) | T̄ (GA) | Δ (GA) | Bootstrap p (Δ ≤ 0) |", "|---|---|---|---|---|---|",
          f"| Y3 (kayıtlı, eski katlama) | sg2 24 | {ci(res['Y3']['S_bar'])} | {ci(res['Y3']['T_bar'])} | {ci(res['Y3']['Delta'])} | — |"]
    for k, h in [("Z0b", "sg2 24"), ("Z0c", "sg 45"), ("Z4", "sg2 24")]:
        o = res[k]; L.append(f"| {k} | {h} | {ci(o['S_bar'])} | {ci(o['T_bar'])} | {ci(o['Delta'])} | {fp(o['p_boot_Delta'])} |")
    j = res["Z3b"]["j4"]
    L += ["", "Z3b dört AUC (100 kat ortalaması; ortak bootstrap):", "", "| Ölçü | Değer (GA) |", "|---|---|"]
    for k, lab in [("A00", "A00 held-out sg – held-out geç kontrol"), ("A10", "A10 bütün sg2 – held-out geç kontrol"),
                   ("A01", "A01 held-out sg – bütün erken kontrol"), ("A11", "A11 bütün sg2 – bütün erken kontrol"),
                   ("A00-A10", "A00 − A10"), ("A00-A01", "A00 − A01"), ("A00-A11", "A00 − A11")]:
        L.append(f"| {lab} | {ci(j[k])} |")
    L += [f"Bootstrap'ta dışarıda kalan kat: {j['boot_skipped_folds']} (2000 × {j['n_folds']} içinde).", "",
          f"Z4 denetimi: kaynak kişi skorları kayıtlı Y4c skorlarıyla en büyük |fark| {res['Z4_check']:.1e} (ölçüt 1e-10).", ""]
    L += ["## Z1 zamanlama modelleri", "", "| Model | n+ / n− | Kişi AUC (GA) | Tekrar aralığı |", "|---|---|---|---|"]
    for nm, o in res["Z1m"].items():
        L.append(row_auc(nm, o))
    o = res["Z1m"]["Z1_svm6_sgcg"]
    L += ["", f"Ana zamanlama modeli (SVM, altı değişken, Y1a katları), hedef sg2: S̄ {ci(o['S_bar'])}; T̄ {ci(o['T_bar'])}; Δ {ci(o['Delta'])}.", ""]
    for nm in ["Z1_svm5_sgcg", "Z1_lr6_sgcg", "Z1_lr5_sgcg"]:
        o = res["Z1m"][nm]; L.append(f"{nm}, hedef sg2 (betimsel): T̄ {ci(o['T_bar'])}.")
    L += ["", "## Alt örneklemler (çekiliş başına 20 tekrarın kişi AUC ortalaması)", "",
          "| Analiz | Çekiliş | n+ / n− | Ortanca | %2,5 – %97,5 | Karşılaştırma AUC | Pay (≤ karşılaştırma) |", "|---|---|---|---|---|---|---|"]
    for k, ref in [("Z2c", "Z2b"), ("Z6", "Z0c")]:
        if k in res["sub"]:
            o = res["sub"][k]
            L.append(f"| {k} | {o['n_draw']} | {o['n_pos']} / {o['n_neg']} | {f4(o['median'])} | {f4(o['p2_5'])} – {f4(o['p97_5'])} | {ref} {f4(o['ref'])} | {f4(o['share_le_ref'])} |")
    L.append("")
    return L


def lines_perm(res):
    L = ["## Permütasyonlar", ""]
    P = res["perm"]
    L += ["| Analiz | İstatistik | Gözlenen | N | Sıfır ort. | Sıfır SS | Sıfır %95'lik | p |", "|---|---|---|---|---|---|---|---|"]
    for k, stat, obs in [("Z3a", "auc", res["Z3a"]["auc"]["auc"]), ("Z2b", "auc", res["Z2b"]["auc"]["auc"]),
                         ("Z0b", "auc", res["Z0b"]["auc"]["auc"]), ("Z0b", "T", res["Z0b"]["T_bar"][0])]:
        if k not in P: continue
        v = P[k]["df"][stat].values
        L.append(f"| {k} | {'kişi AUC' if stat == 'auc' else 'T̄'} | {f4(obs)} | {len(v)} | {f4(v.mean())} | {f4(v.std(ddof=1))} | {f4(np.percentile(v, 95))} | {fp(YC.p_perm(v, obs))} |")
    o = res["old_null"]
    L += ["", "Z0b sıfır dağılımları: eski katlama (Y1a_perm_ckpt) ve yeni katlama yan yana.", "",
          "| İstatistik | Katlama | N | Ortalama | SS | %2,5 | %95 | %97,5 |", "|---|---|---|---|---|---|---|---|"]
    for stat in ["auc", "T"]:
        for lab, v in [("eski", o[stat].values)] + ([("yeni", P["Z0b"]["df"][stat].values)] if "Z0b" in P else []):
            L.append(f"| {'kişi AUC' if stat == 'auc' else 'T̄'} | {lab} | {len(v)} | {f4(v.mean())} | {f4(v.std(ddof=1))} | {f4(np.percentile(v, 2.5))} | "
                     f"{f4(np.percentile(v, 95))} | {f4(np.percentile(v, 97.5))} |")
    L += ["", "Checkpoint denetimi: " + "; ".join(f"{k}: {v['check']}" for k, v in P.items()), ""]
    return L


def p_of(res, k, stat, obs):
    P = res.get("perm", {})
    if k not in P: return np.nan, 0
    v = P[k]["df"][stat].values; return YC.p_perm(v, obs), len(v)


def head_tables(res):
    m = res["Z1m"]; j = res["Z3b"]["j4"]
    tm = lambda nm, key="auc": (m[nm]["auc"]["auc"], m[nm]["auc"]["lo"], m[nm]["auc"]["hi"]) if key == "auc" else m[nm][key]
    z2b = res["Z2b"]["auc"]; z3a = res["Z3a"]["auc"]
    p2b, n2b = p_of(res, "Z2b", "auc", z2b["auc"]); p3a, n3a = p_of(res, "Z3a", "auc", z3a["auc"])
    T1 = ["| Karşılaştırma | EEG (P) | Zamanlama: SVM, altı değişken | Zamanlama: SVM, beş süre | Zamanlama: LR, altı değişken | Zamanlama: LR, beş süre |",
          "|---|---|---|---|---|---|",
          f"| sg–cg (Y1a) | {ci(res['Y1a']['auc'])} | {ci(tm('Z1_svm6_sgcg'))} | {ci(tm('Z1_svm5_sgcg'))} | {ci(tm('Z1_lr6_sgcg'))} | {ci(tm('Z1_lr5_sgcg'))} |",
          f"| sg2'ye transfer, T̄ (Y3) | {ci(res['Y3']['T_bar'])} | {ci(tm('Z1_svm6_sgcg', 'T_bar'))} | {ci(tm('Z1_svm5_sgcg', 'T_bar'))} | "
          f"{ci(tm('Z1_lr6_sgcg', 'T_bar'))} | {ci(tm('Z1_lr5_sgcg', 'T_bar'))} |",
          f"| Örüntü 1 içinde sg–cg (Z2b; p {fp(p2b)}, N {n2b}) | {ci((z2b['auc'], z2b['lo'], z2b['hi']))} | {ci(tm('Z1_svm6_p1_yeni'))} | "
          f"{ci(tm('Z1_svm5_p1'))}* | {ci(tm('Z1_lr6_p1'))}* | {ci(tm('Z1_lr5_p1'))}* |",
          f"| İki kontrol dalgası, erken – geç (Z3a; p {fp(p3a)}, N {n3a}) | {ci((z3a['auc'], z3a['lo'], z3a['hi']))} | {ci(tm('Z1_svm6_dalga_yeni'))} | — | — | — |",
          f"| sg2 – erken dalga (Z3b A11) | {ci(j['A11'])} | {ci(tm('Z1_svm6_sg2erken_yeni'))} | — | — | — |"]
    note = ["", "EEG sütunu: Y1a ve Y3 eski katlama (kayıtlı); Z2b, Z3a ve Z3b yeni katlama. Zamanlama SVM altı değişken: sg–cg ve transfer satırlarında Y1a'nın",
            "kayıtlı dış katları, diğer satırlarda yeni katlama. Beş süre ve LR sütunları betimsel ektir ve Y1a'nın dış katlarını kullanır (* Örüntü 1 satırında da",
            "Y1a'nın katlarının Örüntü 1 kişilerine kısıtlanmış hâli). Değerler: nokta (%95 GA); p yalnız EEG sütunu için, permütasyondan."]
    return T1 + note


def lines_rest(res):
    L = ["| Analiz | Ölçü | Değer (GA) | Not |", "|---|---|---|---|"]
    for k in ["Z0b", "Z0c"]:
        o = res[k]; a = o["auc"]
        L.append(f"| {k} | kişi AUC | {ci((a['auc'], a['lo'], a['hi']))} | n {a['n_pos']}/{a['n_neg']} |")
        for m in ["S_bar", "T_bar", "Delta"]:
            L.append(f"| {k} | {m} | {ci(o[m])} | |")
    for kk, o in res["Z2a"].items():
        L.append(f"| Z2a | {kk} | {ci((o['auc'], o['lo'], o['hi']))} | n {o['n_pos']}/{o['n_neg']} |")
    if "Z2c" in res["sub"]:
        o = res["sub"]["Z2c"]; L.append(f"| Z2c | çekiliş AUC ortancası (%2,5–%97,5) | {f4(o['median'])} ({f4(o['p2_5'])} – {f4(o['p97_5'])}) | ≤ Z2b payı {f4(o['share_le_ref'])} |")
    j = res["Z3b"]["j4"]
    for k in ["A00", "A10", "A01", "A00-A10", "A00-A01", "A00-A11"]:
        L.append(f"| Z3b | {k} | {ci(j[k])} | |")
    for m in ["S_bar", "T_bar", "Delta"]:
        L.append(f"| Z4 | {m} | {ci(res['Z4'][m])} | |")
    nm = res["Z5a_names"]
    for lab, sm in [("135 kişi", res["Z5a_all"]), ("24 sg2", res["Z5a_sg2"])]:
        for k, v in sm.items():
            L.append(f"| Z5a ({lab}) | {k} en küçük – en büyük | {f4(v['min'])} – {f4(v['max'])} | {nm(v['min_role'], v['min_index'])}; {nm(v['max_role'], v['max_index'])} |")
    t = res["Z5bc"]
    for k in ["Sensitivity", "Specificity", "BA", "n_misclassified", "tgt_above0"]:
        L.append(f"| Z5b | {k} | {ci(t[k])} | |")
    for k in ["GD_src", "GD_tgt", "GD_diff"]:
        L.append(f"| Z5c | {k} | {ci(t[k])} | |")
    L.append(f"| Z5c | GD rastgele atama (45/66) | {f4(res['GD_random'])} | |")
    if "Z6" in res["sub"]:
        o = res["sub"]["Z6"]; L.append(f"| Z6 | çekiliş AUC ortancası (%2,5–%97,5) | {f4(o['median'])} ({f4(o['p2_5'])} – {f4(o['p97_5'])}) | ≤ Z0c payı {f4(o['share_le_ref'])} |")
    return L


# ---------------------------------------------------------------- CSV'ler
def r4(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), 4)


def rec(analysis, measure, t=None, value=None, n_pos=None, n_neg=None, n_target=None, N=None, p=None, note=""):
    if t is not None: value, lo, hi = t
    else: lo = hi = None
    return dict(analysis=analysis, measure=measure, value=r4(value), ci_low=r4(lo), ci_high=r4(hi), n_pos=n_pos, n_neg=n_neg,
                n_target=n_target, N_perm=N, p=r4(p), note=note)


def write_csvs(res, S):
    C = {}
    z = res["Z0a"]
    C["Z0a"] = [rec("Z0a", f"{r.analysis} {c}", value=getattr(r, c)) for r in z.itertuples() for c in z.columns[1:] if pd.notna(getattr(r, c))]
    for k, nt in [("Z0b", 24), ("Z0c", 45)]:
        o = res[k]; a = o["auc"]
        pa, na = p_of(res, k, "auc", a["auc"]) if k == "Z0b" else (np.nan, None)
        pt, nT = p_of(res, k, "T", o["T_bar"][0]) if k == "Z0b" else (np.nan, None)
        C[k] = [rec(k, "kişi AUC", (a["auc"], a["lo"], a["hi"]), n_pos=a["n_pos"], n_neg=a["n_neg"], N=na or None, p=pa)] + \
               [rec(k, m, o[m], n_pos=a["n_pos"], n_neg=a["n_neg"], n_target=nt, N=(nT or None) if m == "T_bar" else None, p=pt if m == "T_bar" else None)
                for m in ["S_bar", "T_bar", "Delta"]] + [rec(k, "bootstrap p (Δ ≤ 0)", value=o["p_boot_Delta"])]
    z1 = res["Z1"]; L = []
    for (p, g), v in z1["cross"].stack().items(): L.append(rec("Z1", f"kişi sayısı örüntü {p} {g}", value=v))
    for t, tab in z1["alt"].items():
        for (p, g), v in tab.stack().items(): L.append(rec("Z1", f"kişi sayısı K2 eşiği {t} örüntü {p} {g}", value=v))
    for p, r in z1["k2k3"].iterrows():
        for (var, q), v in r.items(): L.append(rec("Z1", f"örüntü {p} {var} {q}", value=v))
    for nm, o in res["Z1m"].items():
        a = o["auc"]; L.append(rec("Z1", f"{nm} kişi AUC", (a["auc"], a["lo"], a["hi"]), n_pos=a["n_pos"], n_neg=a["n_neg"]))
        for m in ["S_bar", "T_bar", "Delta"]:
            if m in o: L.append(rec("Z1", f"{nm} {m}", o[m], n_target=24))
    L.append(rec("Z1", "farklı işlem geçmişi metni sayısı", value=len(z1["hist"])))
    C["Z1"] = L
    C["Z2"] = [rec("Z2a", k, (o["auc"], o["lo"], o["hi"]), n_pos=o["n_pos"], n_neg=o["n_neg"]) for k, o in res["Z2a"].items()]
    a = res["Z2b"]["auc"]; pa, na = p_of(res, "Z2b", "auc", a["auc"])
    C["Z2"].append(rec("Z2b", "kişi AUC", (a["auc"], a["lo"], a["hi"]), n_pos=a["n_pos"], n_neg=a["n_neg"], N=na, p=pa))
    if "Z2c" in res["sub"]:
        o = res["sub"]["Z2c"]
        C["Z2"] += [rec("Z2c", "çekiliş AUC ortancası (%2,5–%97,5)", (o["median"], o["p2_5"], o["p97_5"]), n_pos=o["n_pos"], n_neg=o["n_neg"], note=f"{o['n_draw']} çekiliş"),
                    rec("Z2c", "Z2b AUC'sinden küçük ya da eşit çekiliş payı", value=o["share_le_ref"])]
    a = res["Z3a"]["auc"]; pa, na = p_of(res, "Z3a", "auc", a["auc"])
    C["Z3"] = [rec("Z3a", "kişi AUC", (a["auc"], a["lo"], a["hi"]), n_pos=a["n_pos"], n_neg=a["n_neg"], N=na, p=pa)]
    a = res["Z3b"]["auc"]
    C["Z3"].append(rec("Z3b", "kaynak kişi AUC (sg – geç)", (a["auc"], a["lo"], a["hi"]), n_pos=a["n_pos"], n_neg=a["n_neg"]))
    for k, v in res["Z3b"]["j4"].items():
        if isinstance(v, tuple): C["Z3"].append(rec("Z3b", k, v, n_pos=45, n_neg=res["Z1"]["waves"][1], n_target=24 + res["Z1"]["waves"][0]))
    o = res["Z4"]; a = o["auc"]
    C["Z4"] = [rec("Z4", "kişi AUC", (a["auc"], a["lo"], a["hi"]), n_pos=a["n_pos"], n_neg=a["n_neg"])] + \
              [rec("Z4", m, o[m], n_target=24) for m in ["S_bar", "T_bar", "Delta"]] + [rec("Z4", "bootstrap p (Δ ≤ 0)", value=o["p_boot_Delta"])]
    nm = res["Z5a_names"]; L = []
    for lab, sm in [("135 kişi", res["Z5a_all"]), ("24 sg2", res["Z5a_sg2"])]:
        for k, v in sm.items():
            L += [rec("Z5a", f"{lab} {k} en küçük", value=v["min"], note=nm(v["min_role"], v["min_index"])),
                  rec("Z5a", f"{lab} {k} en büyük", value=v["max"], note=nm(v["max_role"], v["max_index"]))]
    t = res["Z5bc"]
    L += [rec("Z5b", k, t[k], n_pos=45, n_neg=66, n_target=24) for k in ["Sensitivity", "Specificity", "BA", "n_misclassified", "tgt_above0"]]
    L += [rec("Z5c", k, t[k], n_pos=45, n_neg=66, n_target=24) for k in ["GD_src", "GD_tgt", "GD_diff"]]
    L.append(rec("Z5c", "GD rastgele atama (45/66)", value=res["GD_random"]))
    C["Z5"] = L
    if "Z6" in res["sub"]:
        o = res["sub"]["Z6"]
        C["Z6"] = [rec("Z6", "çekiliş AUC ortancası (%2,5–%97,5)", (o["median"], o["p2_5"], o["p97_5"]), n_pos=o["n_pos"], n_neg=o["n_neg"], note=f"{o['n_draw']} çekiliş"),
                   rec("Z6", "Z0c AUC'sinden küçük ya da eşit çekiliş payı", value=o["share_le_ref"])]
    for k, rows in C.items():
        pd.DataFrame(rows).to_csv(OUT / f"{k}_sonuc_{D}.csv", index=False, encoding="utf-8-sig")
    return list(C)


DEVIATIONS = []  # ana akışta doldurulur


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", required=True, choices=["kisa", "ara", "final"]); a = ap.parse_args()
    res, S, info = compute(a.mode)
    if res["stop"]:
        print("HATA: " + " | ".join(res["stop"])); sys.exit(2)
    if a.mode == "kisa":
        print("\n".join(lines_kisa(res, info))); return
    head = ["Tanım: analysis_definitions, \"Z TANIMLARI\" (commit e7295fc; sonuçlardan önce). Betikler: Z_ctv, Z_zamanlama, Z_calistir, Z_rapor (v1_2026-12-24).",
            "Kişi AUC = 20 tekrarın kişi AUC ortalaması; GA = Y_ctv.boot_rep_mean_auc (2000; default_rng(20261204)); S̄, T̄, Δ ve GA'ları Y_rapor.joint_transfer.",
            "Değerler dört ondalıkla, nokta (%95 GA)."]
    if a.mode == "ara":
        L = ["# Z ara rapor (v1, 2026-12-24): nokta değerler ve aralıklar, permütasyonsuz", ""] + head + [""] + lines_kisa(res, info) + lines_main(res, S, False)
        (OUT / ARA).write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L)); return
    top = []
    for m, z, y in [("kişi AUC", res["Z0b"]["auc"]["auc"], res["Y1a"]["auc"][0]), ("S̄", res["Z0b"]["S_bar"][0], res["Y3"]["S_bar"][0]),
                    ("T̄", res["Z0b"]["T_bar"][0], res["Y3"]["T_bar"][0]), ("Δ", res["Z0b"]["Delta"][0], res["Y3"]["Delta"][0])]:
        if abs(z - y) > 0.03:
            top.append(f"- Z0b {m} {f4(z)}, eski katlamada {f4(y)}: fark {f4(z - y)} (|fark| > 0,03).")
    L = ["# Z raporu (v1, 2026-12-24): ek duyarlılık analizleri Z0–Z6", ""]
    if top: L += ["**Z0b ile eski katlama arasında 0,03'ten büyük fark:**", ""] + top + [""]
    L += head + ["", "## Tablo 1. EEG ve yalnız zamanlama yan yana", ""] + head_tables(res) + ["", "## Tablo 2. Diğer Z sonuçları", ""] + lines_rest(res) + \
        [""] + lines_perm(res) + ["# Ayrıntılar", ""] + lines_kisa(res, info) + lines_main(res, S, True)
    sure = res.get("sure")
    if sure is not None:
        L += ["## Süre ölçümü (--stage sure)", "", sure.round(1).to_markdown(index=False), ""]
    L += ["## Tanımdan sapmalar ve uygulama ayrıntıları", ""] + [l for l in (OUT / f"Z_sapmalar_{D}.md").read_text(encoding="utf-8").splitlines()] + [""]
    (OUT / f"Z_rapor_{D}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    names = write_csvs(res, S)
    print("\n".join(L)); print("CSV:", names)


if __name__ == "__main__":
    main()
