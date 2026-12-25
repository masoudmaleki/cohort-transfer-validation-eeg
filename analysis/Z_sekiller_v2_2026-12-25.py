"""Figures (v2, 2026-12-25). Yeni model yok; bütün değerler kayıtlı CSV'lerden ya da checkpoint'lerden okunur (Figure 1 yalnız şemadır).

Okur:  analysis/Y1_sonuc, Y2_sonuc, Y3_sonuc, Y4_sonuc, Y8_sonuc (v1_2026-12-04), Y3_katlar, Y5b_altkume, Y10_seviye_v1_2026-12-05_{reps.csv,perm_ckpt.jsonl},
       Y1a_perm_ckpt_v1_2026-12-04.jsonl, Y5_grup_ici_v1_2026-12-04_skorlar.csv, Y7_topografi_v1_2026-12-04_{hedges_g,kumeler}.csv,
       Z1_zamanlama_v2_2026-12-25_kisiler.csv, v1.0.0/sub-1005sg preprocessed .set (Figure 4; yalnız kanal konumları)
İçe aktarır: 07_amplitude_decomp_v1_2026-10-02 (BANDS; değiştirmez)
Yazar: outputs/figures/{Figure1_ctv, Figure2_calendar, Figure3_ctv_results, Figure4_topography, FigureA1_auc_overview}.{pdf,png}
"""
from pathlib import Path
import importlib, json, sys, textwrap, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch

warnings.filterwarnings("ignore")
A = Path(__file__).resolve().parent; ROOT = A.parent; DS = ROOT / "v1.0.0"
OUTD = ROOT / "outputs" / "figures"; OUTD.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(A)); sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
D4, D5 = "v1_2026-12-04", "v1_2026-12-05"; MM = 1 / 25.4
C_SG, C_SG2, C_CG, C_GREY, INK = "#D55E00", "#0072B2", "#009E73", "#7F7F7F", "#333333"
FAM = {f.name for f in font_manager.fontManager.ttflist}
FONT = next(f for f in ("Arial", "Liberation Sans", "DejaVu Sans") if f in FAM)


def rc(size, label, tick, lw=0.6):
    return {"font.family": FONT, "font.size": size, "axes.labelsize": label, "axes.titlesize": 8, "xtick.labelsize": tick, "ytick.labelsize": tick,
            "legend.fontsize": tick, "axes.linewidth": lw, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
            "axes.spines.top": False, "axes.spines.right": False, "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": f"{FONT}:italic",
            "mathtext.bf": f"{FONT}:bold"}


def rd(n):
    return pd.read_csv(A / n)


def jl(n):
    return pd.DataFrame([json.loads(l) for l in (A / n).read_text(encoding="utf-8").splitlines() if l.strip()])


def save(fig, name):
    w, h = fig.get_size_inches() / MM
    fig.savefig(OUTD / f"{name}.pdf", metadata={"Creator": None, "Producer": None, "CreationDate": None}); fig.savefig(OUTD / f"{name}.png", dpi=600)
    plt.close(fig); print(f"{name}: {w:.0f} × {h:.0f} mm")


def letter(ax, s, x=-0.2, y=1.03):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")


# ---------------------------------------------------------------- Figure 1
def fig1():
    y1 = rd(f"Y1_sonuc_{D4}.csv").set_index("analysis").loc["Y1a"]; n_sg, n_cg = int(y1.n_pos), int(y1.n_neg)
    k3 = rd(f"Y3_katlar_{D5}.csv"); n_folds, n_rep, n_outer = len(k3), k3.rep.nunique(), k3.fold.nunique()
    n_sg2 = int((rd(f"Y5_grup_ici_{D4}_skorlar.csv").group == "sg2").sum()); H = 86
    fig = plt.figure(figsize=(190 * MM, H * MM)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 190); ax.set_ylim(0, H); ax.axis("off")

    def box(x, y, w, h, txt, cols, fs=7.8, ha="center"):
        for k, c in enumerate(cols):
            ax.add_patch(FancyBboxPatch((x + 0.9 * k, y + 0.9 * k), w - 1.8 * k, h - 1.8 * k, boxstyle="round,pad=0,rounding_size=1.5",
                                        fc="white" if k == 0 else "none", ec=c, lw=1.0))
        ax.text(x + (w / 2 if ha == "center" else 5), y + h / 2, txt, ha=ha, va="center", fontsize=fs, linespacing=1.4)

    def arrow(p, q):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, lw=0.8, color=INK, shrinkA=0, shrinkB=0))
    yb, hb = 42, 30; mid = yb + hb / 2
    box(3, yb, 36, hb, f"Source cohort:\noffenders sg (n = {n_sg})\nand controls cg (n = {n_cg})", [C_SG, C_CG])
    box(46, yb, 41, hb, f"Subject-wise nested\ncross-validation:\n{n_outer} outer folds × {n_rep} repetitions;\ninner 5-fold loop\nselects $k$ and $C$", [C_GREY])
    box(94, yb, 34, hb, "Model of the fold,\ntrained on the\ntraining sg and cg\nparticipants", [C_GREY])
    box(138, 62, 45, 20, "Held-out sg and held-out cg:\nsource AUC $S_k$", [C_SG, C_CG])
    box(138, 34, 45, 23, f"All sg2 (n = {n_sg2}; never used\nin training) and\nthe same held-out cg:\ntransfer AUC $T_k$", [C_SG2, C_CG])
    arrow((39, mid), (46, mid)); arrow((87, mid), (94, mid)); arrow((128, mid + 5), (138, 72)); arrow((128, mid - 5), (138, 45.5))
    box(3, 3, 180, 23, f"Over the {n_folds} folds: mean source AUC $\\bar{{S}}$, mean transfer AUC $\\bar{{T}}$ and transfer gap $\\Delta = \\bar{{S}} - \\bar{{T}}$, with a joint participant bootstrap;\n"
        "secondary: retention ratio $\\mathrm{TRR} = (\\bar{T} - 0.5)/(\\bar{S} - 0.5)$.\n"
        "Two-sided transfer: a separate control wave is also kept out of training.\n"
        "Companion check: the same comparison with recording timing only.", [C_GREY])
    arrow((160.5, 34), (160.5, 26)); ax.plot([183, 187, 187, 185], [72, 72, 14.5, 14.5], color=INK, lw=0.8, solid_joinstyle="miter", solid_capstyle="butt"); arrow((186.5, 14.5), (183, 14.5))
    save(fig, "Figure1_ctv")


# ---------------------------------------------------------------- Figure 2 (tek takvim)
def fig2():
    s = rd(f"Y5_grup_ici_{D4}_skorlar.csv").set_index("subject"); t = rd("Z1_zamanlama_v2_2026-12-25_kisiler.csv").set_index("subject"); t["dt"] = pd.to_datetime(t.rec_datetime)
    s = s.join(t[["dt", "pattern", "wave"]]); assert len(s) == 135 and s.dt.notna().all() and s.groupby("group").size().to_dict() == {"cg": 66, "sg": 45, "sg2": 24}
    assert (abs((s.dt.dt.normalize() - pd.Timestamp("2021-01-01")).dt.days - s.date_days) <= 1).all()
    fig = plt.figure(figsize=(190 * MM, 96 * MM)); ax = fig.add_axes([0.075, 0.235, 0.91, 0.60]); mk = {1: "o", 2: "s", 3: "^"}; ylo, yhi = -1.6, 1.0
    assert s.score.between(ylo, yhi).all(); ax.axhline(0, color=C_GREY, lw=0.6, ls="--", zorder=0)
    for g, col in [("sg", C_SG), ("sg2", C_SG2), ("cg", C_CG)]:
        for p, m in mk.items():
            d = s[(s.group == g) & (s.pattern == p)]; ax.scatter(d.dt, d.score, s=24 if m != "^" else 28, marker=m, color=col, alpha=0.8, ec="white", lw=0.5, zorder=3)
    ax.set_ylim(ylo, yhi); ax.set_xlim(pd.Timestamp("2021-07-01"), pd.Timestamp("2022-10-08")); ax.set_ylabel("Model score (decision value)"); ax.set_xlabel("Recording date")
    ticks = pd.date_range("2021-07-01", "2022-10-01", freq="MS"); ax.set_xticks(ticks)
    ax.set_xticklabels([d.strftime("%b") + (f"\n{d.year}" if i == 0 or d.month == 1 else "") for i, d in enumerate(ticks)])
    # üstte kayıt dalgaları: çizgi + ad (kişi sayısı)
    W = [("sg", s[s.group == "sg"], C_SG, 1.035), ("sg2", s[s.group == "sg2"], C_SG2, 1.165), ("Early controls", s[s.wave == "erken"], C_CG, 1.035), ("Late controls", s[s.wave == "geç"], C_CG, 1.035)]
    for nm, d, col, y in W:
        a, b = d.dt.min(), d.dt.max(); ax.plot([a, b], [y - 0.02] * 2, transform=ax.get_xaxis_transform(), color=col, lw=2.2, clip_on=False, solid_capstyle="butt")
        ax.text(a + (b - a) / 2, y, f"{nm} (n = {len(d)})", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7.5)
    h = [Line2D([], [], marker="o", ls="", color=c, ms=5, label=l) for c, l in [(C_SG, "sg"), (C_SG2, "sg2"), (C_CG, "Controls (cg)")]] + \
        [Line2D([], [], marker=m, ls="", color="#555555", ms=5, label=f"Block-timing pattern {p}") for p, m in mk.items()]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.53, 0.005), ncol=6, frameon=False, handletextpad=0.2, columnspacing=1.6)
    save(fig, "Figure2_calendar")


# ---------------------------------------------------------------- Figure 3
def fig3():
    k = rd(f"Y3_katlar_{D5}.csv"); y3 = rd(f"Y3_sonuc_{D4}.csv").set_index("analysis").loc["Y3"]; y1 = rd(f"Y1_sonuc_{D4}.csv").set_index("analysis").loc["Y1a"]
    r10 = rd(f"Y10_seviye_{D5}_reps.csv"); p10 = jl(f"Y10_seviye_{D5}_perm_ckpt.jsonl"); p1 = jl(f"Y1a_perm_ckpt_{D4}.jsonl")
    assert len(k) == 100 and len(r10) == 20 and len(p10) == 200 and len(p1) == 1000 and k.T_k.min() > 0.2
    fig = plt.figure(figsize=(190 * MM, 76 * MM)); axs = [fig.add_axes([0.08 + 0.325 * i, 0.33, 0.245, 0.60]) for i in range(3)]
    a = axs[0]; a.plot([0.2, 1.0], [0.2, 1.0], ls="--", color=C_GREY, lw=0.6)
    a.scatter(k.S_k, k.T_k, s=13, color=C_SG2, alpha=0.6, ec="white", lw=0.4, clip_on=False, zorder=3); a.set_aspect("equal")
    a.set_xlim(0.2, 1.0); a.set_ylim(0.2, 1.0); a.set_xticks(np.arange(0.2, 1.01, 0.2)); a.set_yticks(np.arange(0.2, 1.01, 0.2))
    a.set_xlabel("Source AUC $S_k$ (held-out sg vs cg)"); a.set_ylabel("Transfer AUC $T_k$\n(sg2 vs held-out cg)")
    b = axs[1]; d = k.S_k - k.T_k; edges = np.arange(np.floor(d.min() / 0.05) * 0.05, np.ceil(d.max() / 0.05) * 0.05 + 1e-9, 0.05)
    b.axvspan(y3.D_lo, y3.D_hi, color=C_SG2, alpha=0.18, lw=0); b.hist(d, bins=edges, color="#A6A6A6", ec="white", lw=0.6)
    b.axvline(0, color=C_GREY, ls="--", lw=0.6); b.axvline(y3.Delta, color=C_SG2, lw=1.4)
    b.set_xlabel("$S_k - T_k$"); b.set_ylabel("Number of folds"); b.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5)); b.set_xlim(edges[0] - 0.02, edges[-1] + 0.02)
    c = axs[2]; obs = [(r10.subj_auc.mean(), np.nan, np.nan), (y1.auc, y1.ci_low, y1.ci_high), (y3.T_bar, y3.T_lo, y3.T_hi)]
    for i, ((m, lo, hi), v) in enumerate(zip(obs, [p10.subj_auc.values, p1.auc.values, p1["T"].values])):
        q = np.percentile(v, [2.5, 97.5]); assert q[0] > 0.35
        c.errorbar(i + 0.13, v.mean(), yerr=[[v.mean() - q[0]], [q[1] - v.mean()]], fmt="D", color=C_GREY, ms=3.8, lw=1.0, capsize=0)
        c.errorbar(i - 0.13, m, yerr=None if np.isnan(lo) else [[m - lo], [hi - m]], fmt="o", color="black", ms=4.4, lw=1.0, capsize=0)
    c.axhline(0.5, color=C_GREY, lw=0.6, ls="--", zorder=0); c.set_xticks(range(3)); c.set_xticklabels(["Segment\nlevel", "Subject\nlevel", "Cohort level,\nshared controls"])
    c.set_xlim(-0.5, 2.5); c.set_ylim(0.35, 1.05); c.set_yticks(np.arange(0.4, 1.01, 0.1)); c.set_ylabel("AUC")
    H = [[Line2D([], [], marker="o", ls="", color=C_SG2, alpha=0.6, ms=4, label="One outer fold"), Line2D([], [], color=C_GREY, ls="--", lw=0.8, label="$T_k = S_k$")],
         [Line2D([], [], color=C_SG2, lw=1.4, label=f"Transfer gap Δ = {y3.Delta:.2f}"), Patch(color=C_SG2, alpha=0.18, lw=0, label="95% CI of Δ (participant bootstrap)")],
         [Line2D([], [], marker="o", color="black", ms=4.4, lw=1.0, label="Observed (95% CI)"), Line2D([], [], marker="D", color=C_GREY, ms=3.8, lw=1.0, label="Shuffled labels (central 95%)")]]
    for ax, h, s in zip(axs, H, "abc"):
        x = ax.get_position(); fig.legend(handles=h, loc="upper center", bbox_to_anchor=((x.x0 + x.x1) / 2, 0.125), frameon=False, handlelength=1.8, borderaxespad=0, labelspacing=0.35)
        letter(ax, s, x=-0.16)
    save(fig, "Figure3_ctv_results")


# ---------------------------------------------------------------- Figure 4
def fig4():
    import mne
    M7 = importlib.import_module("07_amplitude_decomp_v1_2026-10-02")
    src = DS / "sub-1005sg" / "eeg" / "sub-1005sg_task-restingstate_desc-preprocessed_eeg.set"
    if not src.exists():
        print("Figure4_topography: atlandı; veri setinden tek dosya gerekir:", src.relative_to(ROOT)); return
    raw = mne.io.read_raw_eeglab(src, preload=False, verbose="error")
    info = raw.info; ch = raw.ch_names
    g = rd("Y7_topografi_v1_2026-12-04_hedges_g.csv"); cl = rd("Y7_topografi_v1_2026-12-04_kumeler.csv")
    bands = list(M7.BANDS)
    fig = plt.figure(figsize=(190 * MM, 100 * MM))
    vmax = 0.8
    rows = [("Y7", "sg vs cg"), ("Y7c", "sg2 vs cg")]
    for i, (t, lab) in enumerate(rows):
        for j, b in enumerate(bands):
            ax = fig.add_axes([0.07 + 0.20 * j, 0.53 - 0.45 * i, 0.185, 0.38])
            d = g[(g.test == t) & (g.band == b)].set_index("channel").hedges_g.reindex(ch)
            assert d.notna().all()
            sig = cl[(cl.test == t) & (cl.band == b) & (cl.cluster_p < 0.05)]
            mch = set(c for s in sig.channels for c in s.split(";"))
            mask = np.array([c in mch for c in ch])
            im, _ = mne.viz.plot_topomap(d.values, info, axes=ax, cmap="RdBu_r", vlim=(-vmax, vmax), show=False, contours=0, sensors=False,
                                         mask=mask, mask_params=dict(marker="o", markerfacecolor="k", markeredgecolor="k", markersize=1.6, linewidth=0),
                                         outlines="head")
            if i == 0:
                lo, hi = M7.BANDS[b]; ax.set_title(f"{b.capitalize()} ({lo}–{hi} Hz)", fontsize=8, pad=3)
            if j == 0:
                ax.text(-0.12, 0.5, lab, transform=ax.transAxes, rotation=90, va="center", ha="center", fontsize=8)
                ax.text(-0.18, 1.02, "ab"[i], transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")
    cax = fig.add_axes([0.875, 0.2, 0.012, 0.6])
    cb = fig.colorbar(im, cax=cax); cb.set_label("Hedges' g (offenders − controls)"); cb.outline.set_linewidth(0.5)
    cb.set_ticks(np.linspace(-vmax, vmax, 5))
    save(fig, "Figure4_topography")


# ---------------------------------------------------------------- Figure A1
SPEC = [("Primary", [("Y1a", "Long eyes-closed block, relative power")]),
        ("Sensitivity", [("Y1b", "Eyes-closed epochs"), ("Y1c", "Eyes-open epochs"), ("Y1d", "All four epochs"), ("Y1e", "Absolute power"),
                         ("Y2", "sg + sg2 vs cg")]),
        ("Nuisance variables", [("Y4a", "Age, clock time and muscle index only"), ("Y4b", "EEG + age, clock time and muscle index"),
                                ("Y4c", "EEG adjusted for age, clock time and muscle index")]),
        ("Subsets (no retraining)", [("Y5b_a", "Offenders without cocaine or cannabis use"), ("Y5b_b", "Offenders with cocaine or cannabis use"),
                                     ("Y5b_c", "Ages 15–18 in both groups")]),
        ("Spatial", [("Y8a", "Without the C block"), ("Y8b", "A block only")])]


def figA1():
    s = pd.concat([rd(f"{k}_sonuc_{D4}.csv") for k in ("Y1", "Y2", "Y4", "Y8")], ignore_index=True).set_index("analysis"); b = rd(f"Y5b_altkume_{D5}.csv")
    rows, gpos, y = [], [], 0
    for g, items in SPEC:
        y0 = y
        for k, nm in items:
            if k.startswith("Y5b"):
                r = b[b.subset.str.startswith(k[-1] + ":")].iloc[0]; rows.append((y, nm, r.auc, r.ci_low, r.ci_high, np.nan))
            else:
                r = s.loc[k]; rows.append((y, nm, r.auc, r.ci_low, r.ci_high, r.get("null_p95", np.nan)))
            y += 1
        gpos.append((g, y0, y - 1)); y += 0.6
    fig = plt.figure(figsize=(190 * MM, 122 * MM)); ax = fig.add_axes([0.50, 0.17, 0.48, 0.81])
    for yy, nm, a, lo, hi, p95 in rows:
        ax.plot([lo, hi], [yy, yy], color="black", lw=1.1, solid_capstyle="butt"); ax.plot(a, yy, "o", color="black", ms=5, zorder=3)
        if not np.isnan(p95): ax.plot([p95, p95], [yy - 0.3, yy + 0.3], color=C_GREY, lw=1.5, zorder=2)
    ax.set_yticks([r[0] for r in rows]); ax.set_yticklabels([r[1] for r in rows]); ax.set_xlim(0.40, 1.00); ax.set_xticks(np.arange(0.4, 1.01, 0.1))
    ax.set_xlabel("Subject-level AUC (95% CI)"); ax.set_ylim(y - 0.6 + 0.2, -0.8); ax.axvline(0.5, color=C_GREY, lw=0.8, ls="--", zorder=0); ax.tick_params(axis="y", length=0)
    for i, (g, a0, a1) in enumerate(gpos):
        if i: ax.axhline(a0 - 0.8, color=C_GREY, lw=0.5, xmin=-1.02, clip_on=False)
        fig.text(0.01, ax.transData.transform((0, (a0 + a1) / 2))[1] / fig.bbox.height, "\n".join(textwrap.wrap(g, 13)), fontweight="bold", va="center", ha="left", fontsize=9)
    ax.plot([], [], "o-", color="black", ms=5, lw=1.1, label="AUC (95% CI)"); ax.plot([], [], "|", color=C_GREY, ms=8, mew=1.5, label="95th percentile of permutation null")
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.70, 0), ncol=2, frameon=False, handlelength=1.6, columnspacing=1.4)
    save(fig, "FigureA1_auc_overview")


if __name__ == "__main__":
    print("yazı tipi:", FONT)
    with plt.rc_context(rc(7.5, 8, 7.5)): fig1(); fig2(); fig3()
    with plt.rc_context(rc(7, 7.5, 7)): fig4()
    with plt.rc_context(rc(9, 9.5, 9, lw=0.7)): figA1()
