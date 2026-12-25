"""Y7 topografi (v1, 2026-12-04; tanım: analysis_definitions, "Y TANIMLARI" / Y7, commit f8dd968).

02_features_v2_psd_full.npz (465 s uzun blok, Welch 4 s Hann %50) -> kanal başına log10 göreli bant gücü (B tanımı; 1–30 Hz paydası).
Her bant için iki örneklem t (eşit varyans; mne.stats.ttest_ind_no_p) ile küme tabanlı permütasyon testi
(mne.stats.permutation_cluster_test; tail = 0; eşik = iki yönlü p < 0,01'e karşılık gelen t, sd = n1 + n2 - 2; 5000 permütasyon; seed 20261204).
Komşuluk: sub-1005sg preprocessed .set kanal konumlarından mne.channels.find_ch_adjacency (eeg). Kanal sırası 135 kişide aynı olmalı (değilse hata).
Y7 : sg 45 vs cg 66.  Y7b: aynı, öznitelikler kontrollerde (cg) kestirilen yaş + saat + EMG OLS regresyonuyla arındırılmış.
Y7c: sg2 24 vs cg 66 (betimsel). İşaret: pozitif t = birinci grup (sg / sg2) > cg.
Küme Hedges g'si: kişi başına küme kanallarının ortalaması üzerinden. Tablo: kanal x bant Hedges g (üç karşılaştırma).
Okur:  analysis/02_features_v2_2026-10-01_psd_full.npz, YF_ozellik_v1_2026-12-04_features.npz (kanal sırası kontrolü),
       01_data_audit_v2, 02_features_v2_..._subject_qc.csv, v1.0.0/participants.tsv, v1.0.0/sub-1005sg preprocessed .set (yalnız okuma)
Yazar: analysis/Y7_topografi_v1_2026-12-04_{kumeler.csv,hedges_g.csv,progress.log}, Y7_topografi_rapor_v1_2026-12-04.md
"""
from pathlib import Path
import importlib, sys, time, warnings
import numpy as np, pandas as pd
from scipy import stats
import mne

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent; ROOT = OUT.parent; DS = ROOT / "v1.0.0"
sys.path.insert(0, str(OUT)); sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
mne.set_log_level("ERROR")
YR = importlib.import_module("Y_calistir_v1_2026-12-04")
STEM = "Y7_topografi_v1_2026-12-04"
LOG = OUT / f"{STEM}_progress.log"
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}
N_PERM, SEED, ALPHA_CL, BONF = 5000, 20261204, 0.01, 0.05 / 4


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"; print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f: f.write(line + "\n")


def hedges_g(a, b):
    n1, n2 = len(a), len(b)
    sp = np.sqrt(((n1 - 1) * a.var(0, ddof=1) + (n2 - 1) * b.var(0, ddof=1)) / (n1 + n2 - 2))
    return (a.mean(0) - b.mean(0)) / sp * (1 - 3 / (4 * (n1 + n2) - 9))


def stat_t(a, b):
    return mne.stats.ttest_ind_no_p(a, b, equal_var=True)


def main():
    log("Y7 başladı")
    z = np.load(OUT / "02_features_v2_2026-10-01_psd_full.npz")
    f, subs, chans, P = z["freqs"], [str(s) for s in z["subjects"]], [str(c) for c in z["channels"]], z["psd"].astype(np.float64)
    F = np.load(OUT / "YF_ozellik_v1_2026-12-04_features.npz")
    if not (F["chan_order_same"].all() and [str(c) for c in F["channels"]] == chans and [str(s) for s in F["subjects"]] == subs):
        log("HATA: kanal sırası 135 kişide aynı değil"); sys.exit(1)
    assert chans[0] == "A1" and chans[-1] == "D32" and len(chans) == 128
    df = f[1] - f[0]
    tot = P[..., (f >= 1) & (f < 30)].sum(-1) * df
    LR = {b: np.log10(P[..., (f >= lo) & (f < hi)].sum(-1) * df / tot) for b, (lo, hi) in BANDS.items()}    # (135, 128)
    grp = np.array(["sg2" if s.endswith("sg2") else "sg" if s.endswith("sg") else "cg" for s in subs])
    raw = mne.io.read_raw_eeglab(DS / "sub-1005sg" / "eeg" / "sub-1005sg_task-restingstate_desc-preprocessed_eeg.set", preload=False)
    assert raw.ch_names == chans
    adj, adj_names = mne.channels.find_ch_adjacency(raw.info, "eeg")
    assert list(adj_names) == chans
    n_nb = np.asarray(adj.sum(1)).ravel() - 1
    log(f"komşuluk: {adj.shape}, kanal başına komşu medyanı {np.median(n_nb):.0f} (min {n_nb.min()}, maks {n_nb.max()})")
    C = YR.covariates(subs)
    cg = grp == "cg"

    def resid(Xb):
        A = np.c_[np.ones(len(C)), C]
        beta = np.linalg.lstsq(A[cg], Xb[cg], rcond=None)[0]
        return Xb - A @ beta

    comps = {"Y7": ("sg", False), "Y7b": ("sg", True), "Y7c": ("sg2", False)}
    clus, gtab = [], []
    isC = np.array([c.startswith("C") for c in chans])
    for name, (g1, adj_res) in comps.items():
        for b in BANDS:
            Xb = resid(LR[b]) if adj_res else LR[b]
            a, c = Xb[grp == g1], Xb[cg]
            thr = stats.t.ppf(1 - ALPHA_CL / 2, len(a) + len(c) - 2)
            t0 = time.time()
            T, clusters, pv, H0 = mne.stats.permutation_cluster_test([a, c], threshold=thr, n_permutations=N_PERM, tail=0,
                                                                     stat_fun=stat_t, adjacency=adj, seed=SEED, out_type="mask")
            gch = hedges_g(a, c)
            for i, ch in enumerate(chans):
                gtab.append(dict(test=name, band=b, channel=ch, block=ch[0], t=T[i], hedges_g=gch[i]))
            for m, p in zip(clusters, pv):
                m = np.asarray(m).ravel()
                ca, cc = a[:, m].mean(1), c[:, m].mean(1)
                pk = np.argmax(np.abs(np.where(m, T, 0)))
                clus.append(dict(test=name, band=b, group1=g1, n1=len(a), n2=len(c), threshold_t=thr,
                                 sign="+" if T[m].sum() > 0 else "-", n_channels=int(m.sum()),
                                 channels=";".join(np.array(chans)[m]), cluster_p=float(p), peak_t=float(T[pk]),
                                 peak_channel=chans[pk], hedges_g_clustermean=float(hedges_g(ca[:, None], cc[:, None])[0]),
                                 frac_C_block=float(isC[m].mean())))
            log(f"{name} {b}: eşik t {thr:.3f}, {len(clusters)} küme, en küçük p {min(pv) if len(pv) else np.nan:.4f} ({time.time() - t0:.0f} s)")
    cl = pd.DataFrame(clus); gt = pd.DataFrame(gtab)
    cl.to_csv(OUT / f"{STEM}_kumeler.csv", index=False, encoding="utf-8-sig")
    gt.to_csv(OUT / f"{STEM}_hedges_g.csv", index=False, encoding="utf-8-sig")

    def claim(t):
        c = cl[(cl.test == t) & (cl.cluster_p < BONF) & (cl.frac_C_block > 0.5)] if len(cl) else cl
        return c
    c7 = claim("Y7")
    L = ["# Y7 topografi raporu (v1, 2026-12-04)", "",
         "Tanım: analysis_definitions, \"Y TANIMLARI\" / Y7 (commit f8dd968). Betik: analysis/Y7_topografi_v1_2026-12-04.py.",
         "Veri: 02_features_v2_2026-10-01_psd_full.npz (465 s blok); kanal başına log10 göreli bant gücü (1–30 Hz paydası).",
         f"Test: mne.stats.permutation_cluster_test (mne {mne.__version__}); iki örneklem t (eşit varyans), tail = 0, küme eşiği iki yönlü p < 0,01'e karşılık gelen t;",
         f"{N_PERM} permütasyon; seed {SEED}. Komşuluk: sub-1005sg .set kanal konumlarından find_ch_adjacency (Delaunay); kanal başına komşu medyanı {np.median(n_nb):.0f}.",
         "Kanal sırası 135 kişide aynı (A1…D32): evet. İşaret: + = birinci grup (sg ya da sg2) > cg.",
         "Y7b arındırma: her kanal × bant için cg'de kestirilen öznitelik ~ 1 + yaş + kayıt saati + EMG OLS katsayıları bütün kişilere uygulandı.", ""]
    for t, desc in [("Y7", "sg 45 vs cg 66"), ("Y7b", "sg 45 vs cg 66, arındırılmış"), ("Y7c", "sg2 24 vs cg 66 (betimsel)")]:
        L += [f"## {t}: {desc}", "", "| Bant | İşaret | Kanal | Küme p | Tepe t (kanal) | Hedges g (küme ort.) | C bloğu oranı |", "|---|---|---:|---:|---|---:|---:|"]
        sub = cl[cl.test == t].sort_values(["band", "cluster_p"]) if len(cl) else cl
        if len(sub) == 0:
            L.append("| — | — | — | — | — | — | — |")
        for r in sub.itertuples():
            L.append(f"| {r.band} | {r.sign} | {r.n_channels} | {r.cluster_p:.4f} | {r.peak_t:.2f} ({r.peak_channel}) | {r.hedges_g_clustermean:.2f} | {r.frac_C_block:.2f} |")
        gg = gt[gt.test == t]
        L += ["", "Kanal Hedges g özeti: " + "; ".join(f"{b} min {gg[gg.band == b].hedges_g.min():.2f}, maks {gg[gg.band == b].hedges_g.max():.2f}" for b in BANDS), ""]
    L += ["## \"Ön bölgede yoğunlaşma\" iddiası (kural: Y7'de en az bir bantta küme p < 0,0125 ve kanallarının yarıdan fazlası C bloğunda)", "",
          f"Kuralı sağlayan küme sayısı (Y7): {len(c7)} → iddia {'KULLANILIR' if len(c7) else 'KULLANILMAZ'}."]
    for r in c7.itertuples():
        L.append(f"- {r.band} {r.sign}: {r.n_channels} kanal, p {r.cluster_p:.4f}, C oranı {r.frac_C_block:.2f}")
    L += ["", "Küme kanal adlarının tamamı: analysis/Y7_topografi_v1_2026-12-04_kumeler.csv; kanal × bant g: _hedges_g.csv.", ""]
    (OUT / "Y7_topografi_rapor_v1_2026-12-04.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log(f"Y7 bitti; ön bölge iddiası: {'kullanılır' if len(c7) else 'kullanılmaz'}")


if __name__ == "__main__":
    main()
