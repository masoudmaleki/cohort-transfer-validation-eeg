"""Y5 grup içi testler (v1, 2026-12-04; betimsel; tanım: analysis_definitions, "Y TANIMLARI" / Y5, commit f8dd968).

Skorlar (Y1a gerçek çalıştırması, analysis/Y_gercek_ckpt_v1_2026-12-04.jsonl): cg ve sg için 20 tekrarın ortalaması (kişinin held-out
skoru); sg2 için Y3'teki (Y1a modelleri) bütün kat ve tekrarların (100) ortalaması.
Testler: her grupta skor ~ kayıt tarihi (2021-01-01'den gün), kayıt saati (saat + dakika/60), yaş: Spearman ρ.
sg içinde kokain / esrar / alkol kullanan vs kullanmayan; cg içinde sosyoekonomik tabaka 1 vs ≥ 2, alkol kullanan vs kullanmayan:
rank-biserial r = 2 U1 / (n1 n2) - 1 (pozitif = birinci alt grubun skoru yüksek, yani daha "suçlu benzeri").
%95 GA: 2000 bootstrap, yüzdelik; rng = default_rng(20261204), her test için yeniden başlatılır. Spearman: kişi çiftleri yeniden
örneklenir; rank-biserial: iki alt grup ayrı ayrı yeniden örneklenir. Düzeltme yok. p yalnız betimsel.
Okur:  analysis/Y_gercek_ckpt_v1_2026-12-04.jsonl, YF_ozellik_v1_2026-12-04_features.npz, 01_data_audit_v2, v1.0.0/participants.tsv (yalnız okuma)
Yazar: analysis/Y5_grup_ici_v1_2026-12-04_{sonuc.csv,skorlar.csv}, Y5_grup_ici_rapor_v1_2026-12-04.md
"""
from pathlib import Path
import json, sys, warnings
import numpy as np, pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent; ROOT = OUT.parent; DS = ROOT / "v1.0.0"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
STEM = "Y5_grup_ici_v1_2026-12-04"
SEED, NB = 20261204, 2000


def spearman_ci(x, y):
    rng = np.random.default_rng(SEED); n = len(x)
    rho, p = stats.spearmanr(x, y)
    bs = []
    for _ in range(NB):
        i = rng.choice(n, n)
        bs.append(stats.spearmanr(x[i], y[i])[0])
    bs = np.array(bs); lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return rho, lo, hi, p, int(np.isnan(bs).sum())


def rb(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.nan, np.nan
    u = stats.mannwhitneyu(a, b, alternative="two-sided")
    return 2 * u.statistic / (len(a) * len(b)) - 1, u.pvalue


def rb_ci(a, b):
    r, p = rb(a, b)
    if len(a) < 2 or len(b) < 2:
        return r, np.nan, np.nan, p, 0
    rng = np.random.default_rng(SEED)
    bs = np.array([rb(a[rng.choice(len(a), len(a))], b[rng.choice(len(b), len(b))])[0] for _ in range(NB)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return r, lo, hi, p, 0


def main():
    F = np.load(OUT / "YF_ozellik_v1_2026-12-04_features.npz")
    subs = [str(s) for s in F["subjects"]]; grp = [str(g) for g in F["group"]]
    S111 = [s for s, g in zip(subs, grp) if g != "sg2"]; SG2 = [s for s, g in zip(subs, grp) if g == "sg2"]
    src, tgt = [], []
    for l in (OUT / "Y_gercek_ckpt_v1_2026-12-04.jsonl").read_text(encoding="utf-8").splitlines():
        d = json.loads(l)
        if d["name"] != "Y1a": continue
        for f in d["folds"]:
            src += [dict(subject=S111[i], rep=d["rep"], score=s) for i, s in zip(f["src"], f["s_src"])]
            tgt += [dict(subject=SG2[i], rep=d["rep"], fold=f["fold"], score=s) for i, s in zip(f["tgt"], f["s_tgt"])]
    src, tgt = pd.DataFrame(src), pd.DataFrame(tgt)
    assert len(src) == 20 * 111 and len(tgt) == 100 * 24
    sc = pd.concat([src.groupby("subject").score.mean(), tgt.groupby("subject").score.mean()]).rename("score")
    part = pd.read_csv(DS / "participants.tsv", sep="\t").set_index("participant_id")
    aud = pd.read_csv(OUT / "01_data_audit_v2_2026-10-01.csv").query("file=='preprocessed'").set_index("subject")
    t = pd.to_datetime(aud.loc[subs, "rec_datetime"])
    D = pd.DataFrame(dict(subject=subs, group=grp, score=sc.loc[subs].values,
                          date_days=(t - pd.Timestamp("2021-01-01")).dt.days.values.astype(float),
                          hour=(t.dt.hour + t.dt.minute / 60).values, age=part.loc[subs, "Age"].values.astype(float),
                          cocaine=part.loc[subs, "Cocaine"].values, marijuana=part.loc[subs, "Marijuana"].values,
                          alcohol=part.loc[subs, "Alcohol"].values, stratum=part.loc[subs, "Socioeconomic stratum"].values))
    D.to_csv(OUT / f"{STEM}_skorlar.csv", index=False, encoding="utf-8-sig")
    rows = []
    for g in ["cg", "sg", "sg2"]:
        d = D[D.group == g]
        for var, lab in [("date_days", "kayıt tarihi (gün)"), ("hour", "kayıt saati"), ("age", "yaş")]:
            rho, lo, hi, p, nn = spearman_ci(d.score.values, d[var].values)
            rows.append(dict(group=g, test=f"Spearman: skor ~ {lab}", n1=len(d), n2=np.nan, estimate=rho, ci_low=lo, ci_high=hi,
                             p_descriptive=p, boot_nan=nn))
    for g, col, a_lab, amask, b_lab in [("sg", "cocaine", "kokain evet", lambda v: v == "Yes", "hayır"),
                                         ("sg", "marijuana", "esrar evet", lambda v: v == "Yes", "hayır"),
                                         ("sg", "alcohol", "alkol evet", lambda v: v == "Yes", "hayır"),
                                         ("cg", "stratum", "tabaka 1", lambda v: v == 1, "tabaka ≥ 2"),
                                         ("cg", "alcohol", "alkol evet", lambda v: v == "Yes", "hayır")]:
        d = D[D.group == g]; m = amask(d[col].values)
        a, b = d.score.values[m], d.score.values[~m]
        r, lo, hi, p, _ = rb_ci(a, b)
        rows.append(dict(group=g, test=f"rank-biserial: {a_lab} vs {b_lab}", n1=len(a), n2=len(b), estimate=r, ci_low=lo, ci_high=hi,
                         p_descriptive=p, boot_nan=0))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / f"{STEM}_sonuc.csv", index=False, encoding="utf-8-sig")
    L = ["# Y5 grup içi testler raporu (v1, 2026-12-04; betimsel)", "",
         "Tanım: analysis_definitions, \"Y TANIMLARI\" / Y5 (commit f8dd968). Betik: analysis/Y5_grup_ici_v1_2026-12-04.py.",
         "Skor: Y1a SVM karar değeri (pozitif = suçlu yönü). cg, sg: 20 tekrarın held-out skor ortalaması; sg2: Y1a modellerinin 100 kat skorunun ortalaması.",
         "GA: 2000 bootstrap, yüzdelik, default_rng(20261204) (test başına yeniden). Düzeltme yok; p yalnız betimsel.", "",
         "| Grup | Test | n1 | n2 | Tahmin | %95 GA | p (betimsel) |", "|---|---|---:|---:|---:|---|---:|"]
    for r in R.itertuples():
        n2 = "" if np.isnan(r.n2) else int(r.n2)
        L.append(f"| {r.group} | {r.test} | {r.n1} | {n2} | {r.estimate:.3f} | {r.ci_low:.3f} – {r.ci_high:.3f} | {r.p_descriptive:.3f} |")
    nan_txt = ", ".join(f"{r.group} {r.test}: {r.boot_nan}" for r in R.itertuples() if r.boot_nan) or "yok"
    L += ["", "Bootstrap'ta tanımsız (NaN) Spearman yinelemesi: " + nan_txt, ""]
    (OUT / "Y5_grup_ici_rapor_v1_2026-12-04.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(R.round(3).to_string())


if __name__ == "__main__":
    main()
