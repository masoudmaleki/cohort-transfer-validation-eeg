"""Y ek dökümleri ve Y5b (v1, 2026-12-05). Tanım: analysis_definitions, "Y EK TANIMLARI" (commit 82aa163). Model eğitimi yok.

İçe aktarır (değiştirmez): Y_ctv_v1_2026-12-04, Y_calistir_v1_2026-12-04 (build_specs), Y_rapor_v1_2026-12-04 (load_real, summarize, joint_transfer).
Okur:  analysis/Y_gercek_ckpt_v1_2026-12-04.jsonl, Y*_perm_ckpt_v1_2026-12-04.jsonl, 04b_leakage_v1_2026-10-01_{results,reps}.csv,
       01_data_audit_v2_2026-10-01.csv, 02_features_v2_2026-10-01_{subject_qc,channels}.csv, v1.0.0/participants.tsv (yalnız okuma)
Yazar: analysis/Y3b_ic_ice_sonuc_v1_2026-12-05.csv, Y3_katlar_v1_2026-12-05.csv, Y3b_katlar_v1_2026-12-05.csv,
       Y_hiperparametre_v1_2026-12-05.csv, Y9_P_karsilastirma_v1_2026-12-05.csv, Y5b_altkume_v1_2026-12-05.csv,
       Tablo1_S135_v1_2026-12-05.{csv,md,tex}, Y_ortam_v1_2026-12-05.txt, Y_ek_rapor_v1_2026-12-05.md
Not: Tablo 1 mantığı 09_tables_v1_2026-10-02.py'den (VIOLENT kümesi, Mann–Whitney U / Fisher, biçim) yeniden kuruldu; o betik
     modül düzeyinde dosya yazdığı için içe aktarılmadı.
"""
from pathlib import Path
import importlib, importlib.metadata as md, json, os, platform, subprocess, sys, warnings
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu, fisher_exact
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent; ROOT = OUT.parent; DS = ROOT / "v1.0.0"
sys.path.insert(0, str(OUT)); sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
YC = importlib.import_module("Y_ctv_v1_2026-12-04")
YK = importlib.import_module("Y_calistir_v1_2026-12-04")
YR = importlib.import_module("Y_rapor_v1_2026-12-04")
D = "v1_2026-12-05"
VIOLENT = {"Homicide", "Sexual_Abuse", "Violence", "Abduction", "Kidnapping"}   # 09_tables_v1 ile aynı
REP = []


def f3(x):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def main():
    S, _ = YK.build_specs()
    R = YR.load_real()

    # 1. Y3b iç içe satırı (Y1_sonuc sütunları)
    o3b, _, _ = YR.summarize("Y3b", S["Y3b"], R, True)
    cols = pd.read_csv(OUT / "Y1_sonuc_v1_2026-12-04.csv", nrows=0).columns
    df1 = pd.DataFrame([o3b]).reindex(columns=cols)
    df1.to_csv(OUT / f"Y3b_ic_ice_sonuc_{D}.csv", index=False, encoding="utf-8-sig")
    REP.append(("1. Y3b iç içe AUC (sg2 vs cg)", [f"AUC {f3(o3b['auc'])} (GA {f3(o3b['ci_low'])}–{f3(o3b['ci_high'])}); tekrar aralığı "
                f"{f3(o3b['rep_min'])}–{f3(o3b['rep_max'])}; p {o3b['p_perm']:.4f} (N = {o3b['n_perm']}). Sütunlar Y1_sonuc ile aynı."]))

    # 2. kat tabloları
    lines = []
    for nm, fam, out in [("Y1a", "Y1a", "Y3"), ("Y3b", "Y3b", "Y3b")]:
        res, Sk, Tk = YR.joint_transfer(S[nm], R[nm], False, fam)
        y = S[nm]["y_subj"]; rows = []
        for r in range(20):
            for d in R[nm][r]:
                src = np.array(d["src"]); rows.append(dict(rep=r, fold=d["fold"], n_neg_heldout=int((y[src] == 0).sum()),
                                                           n_pos_heldout=int((y[src] == 1).sum())))
        kt = pd.DataFrame(rows); kt["S_k"] = Sk; kt["T_k"] = Tk
        assert len(kt) == 100 and abs(kt.S_k.mean() - res["S_bar"]) < 1e-12 and abs(kt.T_k.mean() - res["T_bar"]) < 1e-12
        kt.to_csv(OUT / f"{out}_katlar_{D}.csv", index=False, encoding="utf-8-sig")
        lines.append(f"{out}: 100 kat; held-out cg {kt.n_neg_heldout.min()}–{kt.n_neg_heldout.max()}, held-out pozitif "
                     f"{kt.n_pos_heldout.min()}–{kt.n_pos_heldout.max()}; S̄ {f3(kt.S_k.mean())}, T̄ {f3(kt.T_k.mean())} "
                     f"(Y3_sonuc ile aynı; |fark| < 1e-12); T_k aralığı {f3(kt.T_k.min())}–{f3(kt.T_k.max())}.")
    REP.append(("2. Y3 ve Y3b kat tabloları", lines))

    # 3. hiperparametre
    hp = []
    for nm in ["Y1a", "Y4c"]:
        b = pd.DataFrame([json.loads(d["best"]) for r in range(20) for d in R[nm][r]])
        c = b.groupby(["sel__k", "m__C"]).size().reset_index(name="n_folds")
        c.insert(0, "analysis", nm); hp.append(c.rename(columns={"sel__k": "k", "m__C": "C"}))
    hp = pd.concat(hp, ignore_index=True)
    assert (hp.groupby("analysis").n_folds.sum() == 100).all()
    hp.to_csv(OUT / f"Y_hiperparametre_{D}.csv", index=False, encoding="utf-8-sig")
    REP.append(("3. İç döngünün seçtiği (k, C) (100 kat)", ["| Analiz | k | C | Kat |", "|---|---:|---:|---:|"] +
                [f"| {r.analysis} | {r.k} | {r.C} | {r.n_folds} |" for r in hp.itertuples()]))

    # 4. Y9 P karşılaştırması
    src = "04b_leakage_v1_2026-10-01_results.csv"
    res04 = pd.read_csv(OUT / src)
    reps04 = pd.read_csv(OUT / "04b_leakage_v1_2026-10-01_reps.csv")
    out4 = []
    for i, r in res04.iterrows():
        if r.variant == "primary" and r.cell == "P":
            rr = reps04[(reps04.variant == "primary") & (reps04.cell == "P") & (reps04.model == r.model)]
            assert len(rr) == r.n_reps and abs(rr.subj_auc.mean() - r.subj_auc) < 1e-12
            out4.append(dict(variant=r.variant, cell=r.cell, model=r.model, n_reps=int(r.n_reps), subj_auc=r.subj_auc,
                             rep_min=rr.subj_auc.min(), rep_max=rr.subj_auc.max(), subj_auc_p2_5=r.subj_auc_p2_5,
                             subj_auc_p97_5=r.subj_auc_p97_5, row_auc=r.row_auc, null_metric=r.null_metric, null_mean=r.null_mean,
                             p_perm=r.p_perm, source_file=src, source_line=i + 2,
                             rep_range_source="04b_leakage_v1_2026-10-01_reps.csv (variant=primary, cell=P)"))
    out4 = pd.DataFrame(out4); out4.to_csv(OUT / f"Y9_P_karsilastirma_{D}.csv", index=False, encoding="utf-8-sig")
    REP.append(("4. Y9 karşılaştırması: 04-B P hücreleri (primary)", [
        f"- {r.model}: kişi AUC {f3(r.subj_auc)} (tekrar aralığı {f3(r.rep_min)}–{f3(r.rep_max)}; {r.n_reps} tekrar); "
        + (f"sıfır ({r.null_metric}) ort. {f3(r.null_mean)}, p {r.p_perm:.4f}" if pd.notna(r.null_mean) else "sıfır yok")
        + f"; kaynak {r.source_file} satır {r.source_line} (başlık = satır 1)." for r in out4.itertuples()]))

    # 5. Y5b
    part = pd.read_csv(DS / "participants.tsv", sep="\t").set_index("participant_id")
    sp = S["Y1a"]; ids = sp["ids"]; y = sp["y_subj"]; grp = np.array(sp["grp"])
    Smat = YR.S_of(R["Y1a"], len(y))
    coc = part.loc[ids, "Cocaine"].values; mar = part.loc[ids, "Marijuana"].values; age = part.loc[ids, "Age"].values.astype(float)
    sets = {"a: sg Cocaine=No ve Marijuana=No vs bütün cg": (grp == "cg") | ((grp == "sg") & (coc == "No") & (mar == "No")),
            "b: sg Cocaine=Yes ya da Marijuana=Yes vs bütün cg": (grp == "cg") | ((grp == "sg") & ((coc == "Yes") | (mar == "Yes"))),
            "c: 15–18 yaş sg vs 15–18 yaş cg": (age >= 15) & (age <= 18)}
    r5 = []
    for k, m in sets.items():
        ys, Ss = y[m], Smat[:, m]
        a = np.array([roc_auc_score(ys, s) for s in Ss]); b = YC.boot_rep_mean_auc(Ss, ys)
        r5.append(dict(subset=k, n_pos=int(ys.sum()), n_neg=int((ys == 0).sum()), auc=a.mean(), ci_low=np.percentile(b, 2.5),
                       ci_high=np.percentile(b, 97.5), rep_min=a.min(), rep_max=a.max()))
    r5 = pd.DataFrame(r5); r5.to_csv(OUT / f"Y5b_altkume_{D}.csv", index=False, encoding="utf-8-sig")
    exp = [(14, 66), (31, 66), (39, 64)]
    REP.append(("5. Y5b alt küme AUC'leri (Y1a skorları; yeniden eğitim yok)", ["| Alt küme | n+ / n− (beklenen) | AUC | %95 GA | Tekrar aralığı |", "|---|---|---:|---|---|"] +
                [f"| {r.subset} | {r.n_pos} / {r.n_neg} ({e[0]}/{e[1]}{'' if (r.n_pos, r.n_neg) == e else ' — TUTMADI'}) | {f3(r.auc)} | "
                 f"{f3(r.ci_low)}–{f3(r.ci_high)} | {f3(r.rep_min)}–{f3(r.rep_max)} |" for r, e in zip(r5.itertuples(), exp)]))

    # 6. Tablo 1 (S135)
    allids = S["Y2"]["ids"]; g135 = pd.Series(S["Y2"]["grp"], index=allids)
    p = part.loc[allids].copy(); p["g"] = g135
    aud = pd.read_csv(OUT / "01_data_audit_v2_2026-10-01.csv").query("file=='preprocessed'").set_index("subject")
    dt = pd.to_datetime(aud.rec_datetime).reindex(p.index)
    assert dt.notna().all()
    p["rec_hour"] = dt.dt.hour + dt.dt.minute / 60
    p["after14"] = (p.rec_hour >= 14).astype(float)
    p["violent"] = np.where(p.g == "cg", np.nan, p["Type of crime 1"].isin(VIOLENT).astype(float))
    for c in ["School dropout", "Gang member", "Domestic violence", "Displaced by violence", "Consumer of psychoactive substances",
              "Alcohol", "Marijuana", "Cocaine", "Recidivist"]:
        p[c + "_b"] = p[c].map({"Yes": 1.0, "No": 0.0})
    p["Age of first use"] = pd.to_numeric(p["Age of first use"], errors="coerce")
    qc = pd.read_csv(OUT / "02_features_v2_2026-10-01_subject_qc.csv").set_index("subject")
    p["emg"] = qc.loc[allids, "emg_slope_median_all"].values
    chdf = pd.read_csv(OUT / "02_features_v2_2026-10-01_channels.csv", usecols=["subject", "segment", "model", "channel", "excluded"])
    nex = chdf[(chdf.segment == "full") & (chdf.model == "primary")].groupby("subject").excluded.sum()
    p["n_excl"] = nex.loc[allids].values.astype(float)
    assert (p.n_excl.values == qc.loc[allids, "n_excluded"].values).all()
    G = {k: p.g == k for k in ["sg", "sg2", "cg"]}
    N = {k: int(v.sum()) for k, v in G.items()}
    assert N == {"sg": 45, "sg2": 24, "cg": 66}

    def fc(v):
        v = v.dropna()
        return "–" if len(v) == 0 else f"{v.mean():.1f} ± {v.std():.1f}; {v.median():.1f} [{v.quantile(.25):.1f}–{v.quantile(.75):.1f}] (n={len(v)})"

    def fb(v):
        v = v.dropna()
        return "–" if len(v) == 0 else f"{int(v.sum())}/{len(v)} ({100 * v.mean():.0f}%)"

    def pt(kind, a, b):
        a, b = a.dropna(), b.dropna()
        if len(a) == 0 or len(b) == 0: return np.nan
        if kind == "cont":
            return mannwhitneyu(a, b, alternative="two-sided").pvalue if (a.nunique() + b.nunique()) > 1 else np.nan
        return fisher_exact([[int(a.sum()), int(len(a) - a.sum())], [int(b.sum()), int(len(b) - b.sum())]])[1]

    def fmt_emg(v):
        v = v.dropna()
        return f"{v.mean():.2f} ± {v.std():.2f}; {v.median():.2f} [{v.quantile(.25):.2f}–{v.quantile(.75):.2f}] (n={len(v)})"

    spec = [("Yaş (yıl)", "Age", "cont"), ("Eğitim yılı", "Years of education", "cont"),
            ("Sosyoekonomik tabaka (1–3)", "Socioeconomic stratum", "cont"), ("Okul terki", "School dropout_b", "bin"),
            ("Çete üyeliği", "Gang member_b", "bin"), ("Aile içi şiddet", "Domestic violence_b", "bin"),
            ("Şiddet nedeniyle yerinden edilme", "Displaced by violence_b", "bin"),
            ("Psikoaktif madde kullanımı", "Consumer of psychoactive substances_b", "bin"), ("Alkol", "Alcohol_b", "bin"),
            ("Esrar", "Marijuana_b", "bin"), ("Kokain", "Cocaine_b", "bin"), ("İlk kullanım yaşı (kullananlar)", "Age of first use", "cont"),
            ("Birincil suç şiddet suçu (yalnız suçlular)", "violent", "bin"), ("Tekrar suç (yalnız suçlular)", "Recidivist_b", "bin"),
            ("Kayıt dönemi (ilk–son ay)", None, "period"), ("Kayıt saati (saat)", "rec_hour", "cont"),
            ("14:00 sonrası kayıt", "after14", "bin"), ("EMG indeksi (emg_slope_median_all)", "emg", "emg"),
            ("Kişi başına dışlanan kanal (FOOOF R² < 0,9 ya da EMG robust z > 3)", "n_excl", "cont")]
    H = {k: f"{k} (n={N[k]})" for k in N}
    rows = []
    months = dt.dt.to_period("M").astype(str)
    for lab, col, kind in spec:
        row = {"Değişken": lab}
        if kind == "period":
            for k in N: row[H[k]] = f"{months[G[k]].min()} – {months[G[k]].max()}"
            row.update({"p sg–cg": np.nan, "p sg2–cg": np.nan, "p sg–sg2": np.nan, "test": "yok"}); rows.append(row); continue
        f = {"cont": fc, "bin": fb, "emg": fmt_emg}[kind]; tk = "bin" if kind == "bin" else "cont"
        for k in N: row[H[k]] = f(p.loc[G[k], col])
        row["p sg–cg"] = pt(tk, p.loc[G["sg"], col], p.loc[G["cg"], col])
        row["p sg2–cg"] = pt(tk, p.loc[G["sg2"], col], p.loc[G["cg"], col])
        row["p sg–sg2"] = pt(tk, p.loc[G["sg"], col], p.loc[G["sg2"], col])
        row["test"] = "Fisher kesin" if tk == "bin" else "Mann–Whitney U"
        rows.append(row)
    t1 = pd.DataFrame(rows)
    t1.to_csv(OUT / f"Tablo1_S135_{D}.csv", index=False, encoding="utf-8-sig")

    def fpv(v):
        return "–" if pd.isna(v) else ("< 0,001" if v < 0.001 else f"{v:.3f}".replace(".", ","))
    hdr = list(t1.columns)
    mdl = ["# Tablo 1. S135 katılımcı özellikleri ve olası karıştırıcılar (sg 45, sg2 24, cg 66)", "",
           "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for r in t1.itertuples(index=False):
        v = list(r); mdl.append("| " + " | ".join([str(x) for x in v[:4]] + [fpv(x) for x in v[4:7]] + [v[7]]) + " |")
    note = ("Ort ± SS; medyan [Ç1–Ç3] (verisi olan n). Testler: Mann–Whitney U (sürekli ve sıralı), Fisher kesin testi (ikili); "
            "iki yönlü, düzeltmesiz. Kayıt tarihi ve saati: EEG dosyasının kayıt zaman damgası (01 audit, preprocessed); "
            "EMG indeksi ve dışlanan kanal: 02_features_v2 (tam 465 s kesit); diğerleri participants.tsv. "
            "Şiddet suçu: Type of crime 1 ∈ {Homicide, Sexual_Abuse, Violence, Abduction, Kidnapping} (09_tables_v1 ile aynı).")
    mdl += ["", "**Not.** " + note]
    (OUT / f"Tablo1_S135_{D}.md").write_text("\n".join(mdl) + "\n", encoding="utf-8")

    def tx(s):
        s = str(s)
        for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"), ("±", r"$\pm$"),
                     ("–", "--"), ("<", r"$<$"), ("≥", r"$\geq$"), ("²", r"$^2$"), ("—", "---")]:
            s = s.replace(a, b)
        return s
    tex = [r"\begin{table}[htbp]", r"\centering", r"\caption{S135 katılımcı özellikleri ve olası karıştırıcılar (sg 45, sg2 24, cg 66).}",
           r"\label{tab:tablo1_s135}", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{l" + "l" * 3 + "r" * 3 + "l}", r"\hline",
           " & ".join(tx(h) for h in hdr) + r" \\", r"\hline"]
    for r in t1.itertuples(index=False):
        v = list(r); tex.append(" & ".join([tx(x) for x in v[:4]] + [tx(fpv(x)) for x in v[4:7]] + [tx(v[7])]) + r" \\")
    tex += [r"\hline", r"\end{tabular}}", r"\par\smallskip\footnotesize " + tx(note), r"\end{table}"]
    (OUT / f"Tablo1_S135_{D}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    REP.append(("6. Tablo 1 (S135)", ["Dosyalar: Tablo1_S135_v1_2026-12-05.{csv,md,tex}. Özet satırlar:"] +
                [f"- {r['Değişken']}: p sg–cg {fpv(r['p sg–cg'])}, p sg2–cg {fpv(r['p sg2–cg'])}, p sg–sg2 {fpv(r['p sg–sg2'])}"
                 for _, r in t1.iterrows() if r.test != "yok"]))

    # 7. ortam
    pk = ["numpy", "scipy", "pandas", "scikit-learn", "mne", "joblib", "fooof", "statsmodels", "matplotlib"]
    ver = {}
    for k in pk:
        try: ver[k] = md.version(k)
        except md.PackageNotFoundError: ver[k] = "kurulu değil"
    try:
        cpu = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                             capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception:
        cpu = ""
    cpu = cpu or platform.processor()
    import sklearn
    same = ver["scikit-learn"] == "1.7.1"
    env = [f"Python {platform.python_version()} ({sys.executable})"] + [f"{k} {v}" for k, v in ver.items()] + \
          [f"İşletim sistemi: {platform.platform()}", f"İşlemci: {cpu}; mantıksal çekirdek {os.cpu_count()}", "",
           f"Y analizleri (2026-12-04/05) bu ortamda mı çalıştı? {'Evet' if same else 'Belirsiz'}: Y betikleri aynı makinede, aynı "
           f"Python yorumlayıcısıyla (yukarıdaki yol) çalıştırıldı; Y özetindeki sapma 6'da kayıtlı scikit-learn 1.7.1 ile bu ortamdaki "
           f"sürüm {'aynı' if same else 'FARKLI'} ({ver['scikit-learn']}). Çalıştırma anında paket sürümleri ayrıca loglanmamıştı; "
           f"bu dosya 2026-12-05'te importlib.metadata ile okundu."]
    (OUT / f"Y_ortam_{D}.txt").write_text("\n".join(env) + "\n", encoding="utf-8")
    REP.append(("7. Ortam (Y_ortam_v1_2026-12-05.txt)", ["```"] + env + ["```"]))

    # 8. EMG tanımı
    REP.append(("8. EMG indeksinin tanımı (02_features_v2_2026-10-01.py)", [
        "emg_slope_median_all, kişinin **128 kanalı üzerinden alınan medyandır** (pencereler üzerinden değil). Her kanal için uzun göz kapalı "
        "bloğun tam 465 s kesitinden (3. göz kapalı işaretinden 5 s sonra başlayan; preprocessed .set, 128 Hz, ortalama referans) "
        "scipy.signal.welch ile PSD hesaplanır: 4 s Hann penceresi (512 örnek), %50 örtüşme, sabit trend çıkarma, 0,25 Hz çözünürlük. "
        "Pencereler Welch ortalamasında birleşir; ayrı pencere değeri yoktur. Kanalın EMG indeksi, 30–40 Hz (iki uç dahil; 41 frekans "
        "noktası) aralığında log10(PSD)'nin log10(f)'ye en küçük kareler eğimidir (emg_feats: emg_slope_30_40). Yorum (betikte yazılı değil): kas artefaktı "
        "yüksek frekansta düz/yükselen spektrum ürettiği için daha büyük (daha az negatif) eğim daha fazla EMG anlamına gelir. "
        "emg_slope_median_all = bu 128 kanal eğiminin medyanı; kanal dışlamasından önce, bütün kanallarla (dışlama sonrası sürüm "
        "emg_slope_median_kept ayrı sütundur). Aynı eğimin kişi içi robust z'si (medyan/1,4826·MAD) > 3 ise kanal dışlanır (Y6 kuralı)."]))

    L = ["# Y ek raporu (v1, 2026-12-05): dökümler ve Y5b", "",
         "Tanım: analysis_definitions, \"Y EK TANIMLARI\" (commit 82aa163; Y1–Y9 sonuçları görüldükten sonra yazıldı; betimsel, karar kuralı yok).",
         "Betik: analysis/Y_ek_v1_2026-12-05.py (model eğitimi yok; Y_ctv, Y_calistir, Y_rapor içe aktarıldı, değiştirilmedi).", ""]
    for h, b in REP:
        L += [f"## {h}", ""] + b + [""]
    (OUT / f"Y_ek_rapor_{D}.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
