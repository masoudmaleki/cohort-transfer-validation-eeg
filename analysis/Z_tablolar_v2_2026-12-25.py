"""Tables (v2, 2026-12-25). Yeni model yok.
Her sayı kayıtlı CSV'lerden, checkpoint'lerden ya da Z_rapor.compute'tan (kayıtlı skorlar; yuvarlanmamış) okunur; elle sayı yazılmaz.

Okur:  Y ve Z sonuç dosyaları (v1_2026-12-04, v1_2026-12-05, v1_2026-12-24), Z1_zamanlama_v2_2026-12-25_kisiler.csv, Z7_ek_sonuc_v1_2026-12-25.csv,
       v1.0.0/participants.tsv (Y_calistir üzerinden)
İçe aktarır: Z_rapor_v1_2026-12-24, Z_ctv_v1_2026-12-24 (değiştirmez)
Yazar: outputs/tables/{Table1_characteristics, Table2_classification, Table3_timing, Table4_ctv, Table5_resolution, TableA1_robustness,
       TableA2_within_cohort, TableA3_levels, TableA4_clusters}.{tex,csv}
"""
from pathlib import Path
import importlib, json, re, sys, warnings
import numpy as np, pandas as pd

warnings.filterwarnings("ignore")
A = Path(__file__).resolve().parent; ROOT = A.parent
sys.path.insert(0, str(A)); sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
OUTD = ROOT / "outputs" / "tables"; OUTD.mkdir(parents=True, exist_ok=True)
ZRP = importlib.import_module("Z_rapor_v1_2026-12-24"); YC = ZRP.YC
D4, D5 = "v1_2026-12-04", "v1_2026-12-05"
DASH = "–"


# ---------------------------------------------------------------- biçim
def rd(name):
    return pd.read_csv(A / name)


def f2(x):
    return DASH if pd.isna(x) else f"{x:.2f}".replace("-0.00", "0.00")


def ci(lo, hi):
    return DASH if pd.isna(lo) else f"{f2(lo)}{DASH}{f2(hi)}"


def aci(a, lo, hi):
    return f"{f2(a)} ({ci(lo, hi)})" if not pd.isna(lo) else f2(a)


def fp(p):
    return DASH if pd.isna(p) else ("<0.001" if p < 0.001 else f"{p:.3f}")


def fpn(p, n):
    return DASH if pd.isna(p) else f"{fp(p)} ({int(n)})"


def tex(s):
    """Düz metin → LaTeX. [[etiket]] → Table~\\ref{tab:etiket}; ^a … ^c → üst simge."""
    s = str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")]: s = s.replace(a, b)
    s = re.sub(r"(?<![\w.])-(?=\d)", "$-$", s)
    for a, b in [("–", "--"), ("−", "$-$"), ("<", r"$<$"), ("≥", r"$\geq$"), ("≤", r"$\leq$"), ("→", r"$\rightarrow$"),
                 ("S̄", r"$\bar{S}$"), ("T̄", r"$\bar{T}$"), ("Δ", r"$\Delta$"), ("²", r"$^{2}$"), ("’", "'"), ("×", r"$\times$"), ("∈", r"$\in$")]:
        s = s.replace(a, b)
    s = re.sub(r"\^([a-d])(?!\w)", r"$^{\1}$", s)
    return re.sub(r"\[\[(\w+)\]\]", r"Table~\\ref{tab:\1}", s)


def write(name, label, caption, df, notes, colspec, groups=None):
    r"""groups: {satır indeksi: alt başlık}. Tablo ve notu tam genişlikte; adjustbox yalnız gerekirse küçültür, büyütmez."""
    df.to_csv(OUTD / f"{name}.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
    nc = df.shape[1]
    L = [r"\begin{table}[H]", rf"\caption{{{tex(caption)}\label{{tab:{label}}}}}", r"\begin{adjustwidth}{-\extralength}{0cm}", r"\centering", r"\small",
         r"\begin{adjustbox}{max width=\linewidth}", rf"\begin{{tabular}}{{{colspec}}}", r"\toprule",
         " & ".join(tex(c) for c in df.columns) + r" \\", r"\midrule"]
    for i, row in enumerate(df.itertuples(index=False)):
        if groups and i in groups:
            if i > 0: L.append(r"\midrule")
            L.append(rf"\multicolumn{{{nc}}}{{l}}{{\textit{{{tex(groups[i])}}}}} \\")
        L.append(" & ".join(tex(x) for x in row) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{adjustwidth}", r"\vspace{2pt}", r"\begin{adjustwidth}{-\extralength}{0cm}",
          rf"\noindent{{\footnotesize {tex(' '.join(notes))}}}", r"\end{adjustwidth}", r"\end{table}"]
    (OUTD / f"{name}.tex").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print(f"== {name}\n" + df.to_string(index=False) + "\n" + " ".join(notes) + "\n")


# ---------------------------------------------------------------- Table 1
def table1(res):
    t = rd(f"Tablo1_S135_{D5}.csv"); cols = list(t.columns); sgc, sg2c, cgc = cols[1], cols[2], cols[3]
    n_of = {c: int(re.search(r"n=(\d+)", c).group(1)) for c in (sgc, sg2c, cgc)}
    names = ["Age (years)", "Years of education", "Socioeconomic stratum (1–3)", "School dropout", "Gang membership", "Domestic violence",
             "Displaced by violence", "Psychoactive substance use", "Alcohol", "Cannabis", "Cocaine", "Age at first use (users)",
             "Violent primary offence (offenders)", "Repeat offence (offenders)", "Recording period (first–last month)",
             "Recording clock time (h)", "Recording after 14:00", "Muscle index (30–40 Hz slope)", "Excluded channels per participant"]
    assert len(t) == len(names) and list(n_of.values()) == [45, 24, 66]

    def cell(v, n_col):
        v = str(v)
        if ";" in v:                       # "ort ± SS; medyan [Ç1–Ç3] (n=..)" → yalnız medyan [Ç1–Ç3]; n farklıysa eklenir
            med = v.split(";")[1].strip(); m = re.match(r"(.*?) \(n=(\d+)\)$", med)
            return m.group(1) + ("" if int(m.group(2)) == n_col else f" (n = {m.group(2)})")
        return v.replace(" – ", "–") if re.match(r"\d{4}-\d{2} – \d{4}-\d{2}", v) else v
    H = ["Variable", "sg (n = 45)", "sg2 (n = 24)", "cg (n = 66)", "p, sg vs cg", "p, sg2 vs cg", "p, sg vs sg2"]; rows = []
    for nm, r in zip(names, t.itertuples(index=False)):
        r = dict(zip(cols, r)); sup = {"Mann–Whitney U": "^a", "Fisher kesin": "^b"}.get(r["test"], "")
        rows.append([nm + sup, cell(r[sgc], n_of[sgc]), cell(r[sg2c], n_of[sg2c]), cell(r[cgc], n_of[cgc]), fp(r[cols[4]]), fp(r[cols[5]]), fp(r[cols[6]])])
        if nm.startswith("Recording period"):
            x = res["Z1"]["cross"]; N = {"sg": 45, "sg2": 24, "cg": 66}
            for p in (1, 2, 3):
                rows.append([f"Block-timing pattern {p}^c"] + [f"{int(x.loc[p, g])}/{N[g]} ({100 * x.loc[p, g] / N[g]:.0f}%)" for g in ("sg", "sg2", "cg")] + [DASH] * 3)
    k = rd("Z1_zamanlama_v2_2026-12-25_kisiler.csv"); alt = [int((k.pattern != k[f"pattern_K2_{v}"]).sum()) for v in ("59.80", "59.86")]
    notes = ["Continuous and ordinal variables: median [Q1–Q3]; n shown when it differs from the group size. Binary variables: n/N (%).",
             "^a Mann–Whitney U test; ^b Fisher's exact test; p values are two-sided and unadjusted.",
             "^c Patterns of the block durations in the event markers: pattern 3, second 60-s eyes-closed block of at least 59.82 s; pattern 2, shorter 60-s block and "
             "long block of more than 490 s; pattern 1, all other recordings. The patterns were found by inspecting the durations and the recording dates; no p values are given. "
             f"With limits of 59.80 or 59.86 s, {alt[0]} or {alt[1]} of the {len(k)} recordings would change their pattern.",
             "Recording date and clock time from the file time stamps (local time of the recording computer); muscle index and excluded channels from the 465-s segment; "
             "all other variables from the participants file of the dataset."]
    write("Table1_characteristics", "Table1", "Characteristics of the 135 participants of the analysis sample: the source offender cohort (sg), the second offender "
          "cohort (sg2) and the controls (cg).", pd.DataFrame(rows, columns=H), notes, "llllrrr")


# ---------------------------------------------------------------- Table 2
def table2():
    s = pd.concat([rd(f"{k}_sonuc_{D4}.csv") for k in ("Y1", "Y2", "Y4", "Y8")], ignore_index=True).set_index("analysis"); b = rd(f"Y5b_altkume_{D5}.csv")
    spec = [("Y1a", "Long eyes-closed block, relative power"), ("Y1b", "Eyes-closed epochs"), ("Y1c", "Eyes-open epochs"),
            ("Y1d", "All four epochs"), ("Y1e", "Absolute power"), ("Y2", "sg + sg2 vs cg"),
            ("Y4a", "Age, clock time and muscle index only"), ("Y4b", "EEG + age, clock time and muscle index"),
            ("Y4c", "EEG adjusted for age, clock time and muscle index"),
            ("Y5b_a", "Offenders without cocaine or cannabis use"), ("Y5b_b", "Offenders with cocaine or cannabis use"),
            ("Y5b_c", "Ages 15–18 in both groups"), ("Y8a", "Without the C block"), ("Y8b", "A block only")]
    H = ["Analysis", "n", "AUC (95% CI)", "Bal. acc.", "Sens.", "Spec.", "GD", "p (N)"]; rows = []
    for k, nm in spec:
        if k.startswith("Y5b"):
            r = b[b.subset.str.startswith(k[-1] + ":")].iloc[0]; rows.append([nm, f"{r.n_pos}/{r.n_neg}", aci(r.auc, r.ci_low, r.ci_high)] + [DASH] * 5)
        else:
            r = s.loc[k]; rows.append([nm, f"{int(r.n_pos)}/{int(r.n_neg)}", aci(r.auc, r.ci_low, r.ci_high), f2(r.BA), f2(r.Sensitivity), f2(r.Specificity),
                                       f2(r.GD), fpn(r.p_perm, r.n_perm)])
    notes = ["n: offenders/controls. AUC: subject-level AUC averaged over 20 repetitions of subject-wise nested cross-validation (5 outer folds); 95% CI from a "
             "class-stratified participant bootstrap (2000 resamples) without refitting. Balanced accuracy, sensitivity, specificity and Golden Distance (GD; 0 is ideal) at a "
             "decision value of 0, offenders positive, averaged over repetitions.",
             "p: label permutation at the participant level, p = (k + 1)/(N + 1), N in parentheses, unadjusted. The p value of the primary analysis is conditional on the "
             "segment and the feature level, which were chosen after earlier analyses of these data; the other p values are descriptive.",
             "Subsets reuse the held-out scores of the primary model; threshold metrics and p are not reported for them."]
    write("Table2_classification", "Table2", "Subject-level classification of offenders and controls. The primary analysis compares the source offender cohort (sg) with "
          "the controls on the long eyes-closed block; each further row changes one element of the analysis.", pd.DataFrame(rows, columns=H), notes, "lllccccr",
          groups={0: "Primary", 1: "Sensitivity", 6: "Nuisance variables", 9: "Subsets (no retraining)", 12: "Spatial"})


# ---------------------------------------------------------------- Table 3 (kayıt zamanlaması)
def table3(res, z7):
    m = res["Z1m"]; a = lambda o: aci(o["auc"], o["lo"], o["hi"]); t = lambda nm: a(m[nm]["auc"]); z = lambda r: aci(r.value, r.ci_low, r.ci_high)
    b = z7[z7.analysis == "Z7b"]; tm, eeg = b.iloc[0], b.iloc[1]; z2b, z3a = res["Z2b"]["auc"], res["Z3a"]["auc"]
    assert (z2b["n_pos"], z2b["n_neg"], z3a["n_pos"], z3a["n_neg"]) == (44, 22, 17, 49)
    rows = [["sg vs cg", "45/66", aci(*res["Y1a"]["auc"]), t("Z1_svm6_sgcg")],
            ["Transfer to sg2, T̄ (sg2 vs held-out cg)", "24/66", aci(*res["Y3"]["T_bar"]), aci(*m["Z1_svm6_sgcg"]["T_bar"])],
            ["sg2 vs cg^a", "24/66", z(eeg), z(tm)],
            ["sg vs cg within timing pattern 1", f"{z2b['n_pos']}/{z2b['n_neg']}", a(z2b), t("Z1_svm6_p1_yeni")],
            ["Early vs late controls", f"{z3a['n_pos']}/{z3a['n_neg']}", a(z3a), t("Z1_svm6_dalga_yeni")]]
    df = pd.DataFrame(rows, columns=["Comparison", "n", "EEG, AUC (95% CI)", "Recording timing only, AUC (95% CI)"]); g = lambda nm: f2(m[nm]["auc"]["auc"])
    notes = ["EEG: relative band power with the pipeline of the primary analysis. Recording timing only: an SVM trained on six variables from the event markers, namely the time of "
             "the first marker and the durations of the four 60-s blocks and of the long block; it uses no EEG, date or clock time. Both models were validated by participant; "
             "95% CI from a participant bootstrap without refitting. The first three rows use the folds of the main analysis, the other rows folds stratified by participant "
             "([[TableS5]]). Early controls were recorded in February and March 2022, late controls from May to September 2022.",
             "^a The timing-only value is a post hoc comparison.",
             f"Without the time of the first marker, the timing-only AUC was {g('Z1_svm5_sgcg')} for sg vs cg and {g('Z1_svm5_p1')} within pattern 1; with logistic regression "
             f"instead of the SVM, it was {g('Z1_lr6_sgcg')} and {g('Z1_lr6_p1')}."]
    write("Table3_timing", "TableTiming", "Discrimination by the EEG and by recording timing alone.", df, notes, "llll")


# ---------------------------------------------------------------- Table 4 (CTV)
def table4(res, z7):
    s = rd(f"Y3_sonuc_{D4}.csv").set_index("analysis"); y, yb, j, z4 = s.loc["Y3"], s.loc["Y3b"], res["Z3b"]["j4"], res["Z4"]; e, l = res["Z1"]["waves"][0], res["Z1"]["waves"][1]
    assert max(abs(y.S_bar - res["Y3"]["S_bar"][0]), abs(y.T_bar - res["Y3"]["T_bar"][0])) < 1e-12 and (e, l) == (17, 49)
    y3 = lambda r: [aci(r.S_bar, r.S_lo, r.S_hi), aci(r.T_bar, r.T_lo, r.T_hi), aci(r.Delta, r.D_lo, r.D_hi)]; two = lambda k: [aci(*j["A00"]), aci(*j[k]), aci(*j[f"A00-{k}"])]
    rows = [["sg → sg2 (main analysis)"] + y3(y), ["sg → sg2, adjusted for age, clock time, muscle index"] + [aci(*z4[k]) for k in ("S_bar", "T_bar", "Delta")],
            ["sg2 → sg"] + y3(yb), ["New offenders: sg2 vs held-out late controls"] + two("A10"), ["New controls: held-out sg vs early controls"] + two("A01"),
            ["New offenders and new controls: sg2 vs early controls"] + two("A11")]
    df = pd.DataFrame(rows, columns=["Transfer", "Source AUC S̄ (95% CI)", "Transfer AUC T̄ (95% CI)", "Transfer gap Δ (95% CI)"]); a = z7[z7.analysis == "Z7a"].iloc[0]
    notes = ["S̄ and T̄: means over 100 folds of the AUC on the held-out source participants and on the transfer comparison of the row; Δ = S̄ − T̄. 95% CI from a joint participant "
             "bootstrap in which each participant carries the same weight in all AUCs and folds (2000 resamples); the models were not refitted, and the folds are not independent experiments.",
             f"Main analysis: p for T̄ = {fp(y.T_p_perm)} ({int(y.T_n_perm)} label permutations of the source model); retention ratio TRR = (T̄ − 0.5)/(S̄ − 0.5) = "
             f"{f2(y.TRR)} ({ci(y.TRR_lo, y.TRR_hi)}), a secondary quantity that is not interpreted when the interval of S̄ or T̄ includes 0.5.",
             "Adjusted: the linear effects of the three variables were estimated in the training controls and removed.",
             f"Two-sided transfer: the {e} early controls (February and March 2022) were kept out of training together with sg2, and the {l} late controls (May to September 2022) "
             f"served as source controls. With sg2 and the models held fixed, replacing the late by the early controls lowered the AUC by {f2(a.value)} ({ci(a.ci_low, a.ci_high)}; "
             "post hoc comparison)."]
    write("Table4_ctv", "Table3", "Cohort-transfer validation. Every row compares the source and the transfer AUC of the same models.", df, notes, "llll",
          groups={0: "Shared controls: source and transfer AUC use the same held-out controls", 3: "Two-sided transfer: source sg and late controls"})


# ---------------------------------------------------------------- Table 5 (çözünürlük)
def table5():
    s = rd(f"Y6_sonuc_{D4}.csv").set_index("analysis"); c = lambda k: aci(s.loc[k, "auc"], s.loc[k, "ci_low"], s.loc[k, "ci_high"])
    rows = [[nm] + [c(f"Y6_{r}_{m}") for m in ("svc_yok", "svc_var", "lr_yok", "lr_var")] for r, nm in
            [("kanal", "Channel (512 features)"), ("bolge", "Region (16)"), ("global", "Global (4)")]]
    rows.append(["Reference: 14 region-of-interest features", DASH, DASH, c("Y6_ref_roi14_lr"), DASH])
    d = lambda m: s.loc[f"Y6_kanal_{m}_yok", "auc"] - s.loc[f"Y6_bolge_{m}_yok", "auc"]
    df = pd.DataFrame(rows, columns=["Resolution", "SVM, no exclusion", "SVM, with exclusion", "LR, no exclusion", "LR, with exclusion"])
    notes = ["AUC (95% CI) as in [[Table2]] (subject-wise nested cross-validation, 20 repetitions; participant bootstrap). Region: mean of the channels in each 32-channel BioSemi "
             "block (A–D) per band; global: mean of all channels per band. Exclusion: channels with FOOOF R² < 0.9 or muscle-index robust z > 3 (median imputation inside the "
             "pipeline at channel level; mean of kept channels at region and global level). LR: L2 logistic regression.",
             f"Prespecified criterion for stating that region averaging removes the pattern: channel minus region ≥ 0.10 with both classifiers (no exclusion); observed "
             f"{d('svc'):.3f} (SVM) and {d('lr'):.3f} (LR)."]
    write("Table5_resolution", "Table4", "Subject-level AUC by spatial resolution, classifier and channel exclusion.", df, notes, "lllll")


# ---------------------------------------------------------------- Table A1 (sağlamlık)
def tableA1(res):
    s1 = rd(f"Y1_sonuc_{D4}.csv").set_index("analysis").loc["Y1a"]; s = rd(f"Y3_sonuc_{D4}.csv").set_index("analysis"); y, yb = s.loc["Y3"], s.loc["Y3b"]
    n3 = rd(f"Y3b_ic_ice_sonuc_{D5}.csv").iloc[0]; b, c, P, sub, lo = res["Z0b"], res["Z0c"], res["perm"], res["sub"], res["Z5a_all"]; a = lambda o: aci(o["auc"], o["lo"], o["hi"])
    pA, pT = YC.p_perm(P["Z0b"]["df"]["auc"].values, b["auc"]["auc"]), YC.p_perm(P["Z0b"]["df"]["T"].values, b["T_bar"][0]); q = lambda o: f"{f2(o['median'])} [{ci(o['p2_5'], o['p97_5'])}]"
    assert len(P["Z0b"]["df"]) == 1000 and sub["Z2c"]["n_draw"] == sub["Z6"]["n_draw"] == 100
    rows = [["AUC, sg vs cg", aci(s1.auc, s1.ci_low, s1.ci_high), a(b["auc"])], ["Transfer AUC T̄, sg → sg2", aci(y.T_bar, y.T_lo, y.T_hi), aci(*b["T_bar"])],
            ["Transfer gap Δ, sg → sg2", aci(y.Delta, y.D_lo, y.D_hi), aci(*b["Delta"])], ["p for the AUC; p for T̄ (1000 permutations)", f"{fp(s1.p_perm)}; {fp(y.T_p_perm)}", f"{fp(pA)}; {fp(pT)}"],
            ["AUC, sg2 vs cg", aci(n3.auc, n3.ci_low, n3.ci_high), a(c["auc"])], ["Transfer gap Δ, sg2 → sg", aci(yb.Delta, yb.D_lo, yb.D_hi), aci(*c["Delta"])],
            ["Pattern 1, sg vs cg (44/22): 22 controls drawn from all 66", f2(res["Z2b"]["auc"]["auc"]), q(sub["Z2c"])],
            ["sg2 vs cg (24/66): 24 participants drawn from sg instead of sg2", f2(c["auc"]["auc"]), q(sub["Z6"])],
            ["Source AUC S̄", f2(y.S_bar), ci(lo["S_bar"]["min"], lo["S_bar"]["max"])], ["Transfer AUC T̄", f2(y.T_bar), ci(lo["T_bar"]["min"], lo["T_bar"]["max"])],
            ["Transfer gap Δ", f2(y.Delta), ci(lo["Delta"]["min"], lo["Delta"]["max"])]]
    o = res["old_null"]["auc"].mean(); n = P["Z0b"]["df"]["auc"].mean()
    notes = ["Folds: the group-stratified splitter of scikit-learn 1.7.1 does not keep the class proportions when labels are shuffled; here the folds were stratified on the list of "
             f"participants, and all other steps were unchanged. The mean AUC under permuted labels was {f2(o)} with the original and {f2(n)} with the new folds. 95% CI in parentheses.",
             "Number of participants: median AUC of 100 random draws, with the 2.5th–97.5th percentiles of the draws in brackets (not a confidence interval); the reference is the "
             "AUC of the comparison itself with the same folds.",
             "One participant left out: range over the 135 participants, each removed once from the evaluation of the main analysis; the models were not retrained."]
    write("TableA1_robustness", "TableS5", "Robustness checks.", pd.DataFrame(rows, columns=["Quantity", "Reference", "Check"]), notes, "lll",
          groups={0: "Folds stratified by participant (reference: original folds)", 6: "Number of participants (100 random draws)", 8: "One participant left out of the evaluation"})


# ---------------------------------------------------------------- Table A2–A4
def tableA2():
    s = rd(f"Y5_grup_ici_{D4}_sonuc.csv")
    tmap = {"Spearman: skor ~ kayıt tarihi (gün)": "Spearman: score vs recording date", "Spearman: skor ~ kayıt saati": "Spearman: score vs clock time",
            "Spearman: skor ~ yaş": "Spearman: score vs age", "rank-biserial: kokain evet vs hayır": "Rank-biserial: cocaine users vs non-users",
            "rank-biserial: esrar evet vs hayır": "Rank-biserial: cannabis users vs non-users", "rank-biserial: alkol evet vs hayır": "Rank-biserial: alcohol users vs non-users",
            "rank-biserial: tabaka 1 vs tabaka ≥ 2": "Rank-biserial: socioeconomic stratum 1 vs ≥ 2"}
    rows = [[r.group, tmap[r.test], str(int(r.n1)) if pd.isna(r.n2) else f"{int(r.n1)} vs {int(r.n2)}", aci(r.estimate, r.ci_low, r.ci_high), fp(r.p_descriptive)] for r in s.itertuples()]
    assert len(rows) == 14
    notes = ["Model score: held-out decision value of the primary model averaged over repetitions (sg2: transfer scores averaged over all folds and repetitions). Recording date in "
             "days from 2021-01-01. Rank-biserial r > 0: higher scores in the first-named subgroup. 95% CI from 2000 bootstrap resamples; p values descriptive and unadjusted."]
    write("TableA2_within_cohort", "TableS2", "Within-cohort associations of the model score.",
          pd.DataFrame(rows, columns=["Cohort", "Test", "n", "Estimate (95% CI)", "p (descriptive)"]), notes, "lllll")


def tableA3():
    y10 = rd(f"Y10_seviye_{D5}_sonuc.csv"); y1 = rd(f"Y1_sonuc_{D4}.csv").set_index("analysis").loc["Y1a"]; y3 = rd(f"Y3_sonuc_{D4}.csv").set_index("analysis").loc["Y3"]
    P = pd.DataFrame([json.loads(l) for l in (A / f"Y1a_perm_ckpt_{D4}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]); assert len(P) == 1000
    q = lambda v: f"{f2(np.mean(v))} ({ci(np.percentile(v, 2.5), np.percentile(v, 97.5))})"; sec = lambda m, s: f"{f2(m)} ({ci(*s)})"
    p_, r_ = y10[y10.metric == "kişi AUC"].iloc[0], y10[y10.metric == "satır AUC"].iloc[0]
    rows = [["Segment-level split", "SVM", f2(r_.value), f2(p_.value), sec(r_.shuf_mean, (r_.shuf_p2_5, r_.shuf_p97_5)), sec(p_.shuf_mean, (p_.shuf_p2_5, p_.shuf_p97_5))],
            ["Subject-level split", "SVM", DASH, aci(y1.auc, y1.ci_low, y1.ci_high), DASH, q(P.auc)],
            ["Cohort level, shared controls (sg → sg2, T̄)", "SVM", DASH, aci(y3.T_bar, y3.T_lo, y3.T_hi), DASH, q(P["T"])]]
    lab = {"N1": "Row-wise 5-fold, selection on all data (N1)", "N2": "Row-wise 5-fold, selection within folds (N2)"}
    for r in rd(f"Y9_sonuc_{D4}.csv").itertuples():
        rows.append([lab[r.cell], r.model, f2(r.row_auc), f2(r.subj_auc), sec(r.shuf_row_auc, (r.shuf_row_auc_p2_5, r.shuf_row_auc_p97_5)),
                     sec(r.shuf_subj_auc, (r.shuf_subj_auc_p2_5, r.shuf_subj_auc_p97_5))])
    for r in rd(f"Y9_P_karsilastirma_{D5}.csv").itertuples():
        rows.append(["Subject-wise (P)", r.model, f2(r.row_auc), f"{f2(r.subj_auc)} [{ci(r.rep_min, r.rep_max)}]", DASH, DASH if pd.isna(r.null_mean) else f2(r.null_mean)])
    H = ["Validation", "Classifier", "Row AUC", "Subject AUC", "Shuffled row AUC (2.5–97.5)", "Shuffled subject AUC (2.5–97.5)"]
    notes = ["Segment-level split: the four segments of a participant can fall into training and test folds (no grouping). Row AUC: one score per segment; subject AUC: mean held-out "
             "score of the four segments of a participant, averaged after splitting; 20 repetitions; shuffled labels: 200 participant-level permutations × 1 repetition (descriptive). "
             "Subject-level split: primary analysis ([[Table2]]); shuffled: 1000 permutations. Cohort level: transfer AUC T̄ ([[Table3]]); shuffled: T̄ under the same 1000 permutations. "
             "95% CI in parentheses where available.",
             "Dataset features: N1 and N2 with row-wise 5-fold cross-validation, 10 repetitions; shuffled: 200 permutations × 1 repetition (descriptive). Subject-wise P: 20 repetitions, "
             "range over repetitions in brackets; shuffled subject AUC: mean over 200 permutations (SVM only). RF: random forest."]
    write("TableA3_levels", "TableS4", "Validation levels and leakage, for the features of this study and for the precomputed features distributed with the dataset.",
          pd.DataFrame(rows, columns=H), notes, "llllll", groups={0: "Features of this study (relative band power, 465-s eyes-closed block, 4 segments per participant)",
                                                                  3: "Features distributed with the dataset (112 participants, 448 rows)"})


def tableA4():
    k = rd(f"Y7_topografi_{D4}_kumeler.csv"); cmap = {"Y7": "sg vs cg", "Y7b": "sg vs cg, adjusted", "Y7c": "sg2 vs cg"}
    rows = [[cmap[r.test], r.band, r.sign.replace("-", "−"), int(r.n_channels), r.channels.replace(";", ", "), fp(r.cluster_p), f"{r.peak_t:.2f} ({r.peak_channel})",
             f2(r.hedges_g_clustermean), f2(r.frac_C_block)] for r in k.itertuples()]
    H = ["Comparison", "Band", "Sign", "Channels (n)", "Channel labels", "Cluster p", "Peak t (channel)", "Hedges' g", "Fraction in C block"]
    notes = ["Cluster-based permutation tests per band (two-sample t, cluster-forming threshold at two-sided p < 0.01, 5000 permutations). Adjusted: features residualised on age, clock "
             "time and muscle index estimated in controls. Hedges' g: on the per-participant mean over the cluster channels (offenders − controls). Fraction in C block: share of "
             "cluster channels in the BioSemi C block. All clusters found are listed; the prespecified criterion for a frontal concentration claim was cluster p < 0.0125 with more "
             "than half of the channels in the C block."]
    write("TableA4_clusters", "TableS3", "Cluster-based permutation tests of the univariate group differences.", pd.DataFrame(rows, columns=H), notes, "lllrp{5cm}rlrr")


if __name__ == "__main__":
    res, _, _ = ZRP.compute("final"); assert not res["stop"], res["stop"]
    z7 = rd("Z7_ek_sonuc_v1_2026-12-25.csv")
    table1(res); table2(); table3(res, z7); table4(res, z7); table5(); tableA1(res); tableA2(); tableA3(); tableA4()
