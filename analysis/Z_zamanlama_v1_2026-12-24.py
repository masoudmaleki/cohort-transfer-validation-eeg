"""Z1 kayıt zamanlaması (v1, 2026-12-24; tanım: analysis_definitions, "Z TANIMLARI", Z1). EEG özniteliği kullanılmaz.

135 kişinin preprocessed .set dosyasından (veri dizisi okunmadan) olay işaretleri 01_data_audit_v2'deki kuralla (64 kapalı, 128 açık);
zaman = (latency − 1)/srate, yuvarlama yok. Altı değişken: t1 (ilk işaret), K1, A1, K2, A2 (60 s'lik bloklar), K3 (uzun kapalı blok;
kapanış işareti yoksa eksik). Örüntü: K2 ≥ 59,82 s → 3; değilse K3 > 490 s → 2; değilse 1 (eşik 59,80 ve 59,86 için yalnız kişi sayıları).
Kontrol dalgaları: 2022-05-01'den önce kaydedilen kontroller erken, diğerleri geç. Dosya başlığı dökümü: EEGLAB sürümü, referans,
ICA bileşen sayısı, işlem geçmişi metni (kimlik, dosya adı, yol, tarih ve saat çıkarılmış).
Okur:  v1.0.0/sub-*/eeg/*_desc-preprocessed_eeg.set (yalnız okuma), analysis/YF_ozellik_v1_2026-12-04_features.npz (kişi listesi),
       analysis/01_data_audit_v2_2026-10-01.csv (iki ondalıklı işaret zamanları ve kayıt tarihi; karşılaştırma için)
Yazar: analysis/Z1_zamanlama_v2_2026-12-25_kisiler.csv, Z1_zamanlama_v2_2026-12-25_basliklar.csv, Z1_zamanlama_v2_2026-12-25.log
"""
from pathlib import Path
import re, sys
import numpy as np, pandas as pd
from scipy.io import loadmat

OUT = Path(__file__).resolve().parent; ROOT = OUT.parent; DS = ROOT / "v1.0.0"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
STEM = "Z1_zamanlama_v2_2026-12-25"   # v1 çıktısında kimlik arındırması sürüm dizesini de siliyordu (sapmalar 13)
LOG = OUT / f"{STEM}.log"
CODE = {64: "C", 128: "O"}
VARS = ["t1", "K1", "A1", "K2", "A2", "K3"]
K2_THR, K3_THR, K2_ALT = 59.82, 490.0, (59.80, 59.86)
WAVE_CUT = pd.Timestamp("2022-05-01")
lines = []


def out(m):
    print(m, flush=True); lines.append(m)


def as_list(v):
    if isinstance(v, dict): return [v]
    if isinstance(v, (list, np.ndarray)): return list(v)
    return []


def ev_code(e):
    try:
        return int(e.get("edftype"))
    except (TypeError, ValueError):
        m = re.search(r"(\d+)", str(e.get("type", "")))
        return int(m.group(1)) if m else -1


def durations(marks):
    """marks: C/O işaret zamanları (s). t1 ve K1, A1, K2, A2, K3 (art arda işaretler arası); K3 için 6. işaret yoksa NaN."""
    m = list(marks)
    v = dict(t1=m[0])
    for j, k in enumerate(["K1", "A1", "K2", "A2", "K3"]):
        v[k] = m[j + 1] - m[j] if j + 1 < len(m) else np.nan
    return v


def pattern(K2, K3, k2thr=K2_THR):
    if K2 >= k2thr: return 3
    if np.isfinite(K3) and K3 > K3_THR: return 2
    return 1


def norm_history(h, sid):
    num = re.sub(r"\D", "", sid)
    t = str(h)
    t = re.sub(r"[A-Za-z]:[\\/][^'\"\s;,)]*", "<YOL>", t)
    t = re.sub(r"[^\s'\"\\/;,(]+\.(set|bdf|fdt|xyz|ced|loc|mat|elp|sfp)\b", "<DOSYA>", t, flags=re.I)
    t = re.sub(r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}", "<TARIH>", t)
    t = re.sub(r"\b\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}\b", "<TARIH>", t)
    t = re.sub(r"\b\d{1,2}:\d{2}(:\d{2})?\b", "<SAAT>", t)
    # kimlik: "sub-" önekli ya da grup ekli biçim; çıplak numara yalnız ondalık sayının parçası değilse (ör. sürüm "2022.0" kimlik değildir)
    t = re.sub(rf"sub-{num}(sg2|sg|cg)?|\b{num}(sg2|sg|cg)\b|(?<![\d.]){num}(?![\d.])", "<ID>", t)
    return t.strip()


def main():
    F = np.load(OUT / "YF_ozellik_v1_2026-12-04_features.npz", allow_pickle=False)
    subs = [str(s) for s in F["subjects"]]; grp = [str(g) for g in F["group"]]
    assert len(subs) == 135
    aud = pd.read_csv(OUT / "01_data_audit_v2_2026-10-01.csv").query("file=='preprocessed'").set_index("subject")
    rows = []
    want = ["srate", "event", "etc", "ref", "icaweights", "history", "pnts", "trials"]
    for s, g in zip(subs, grp):
        p = DS / s / "eeg" / f"{s}_task-restingstate_desc-preprocessed_eeg.set"
        E = loadmat(p, squeeze_me=True, struct_as_record=False, simplify_cells=True, variable_names=want)
        sr = float(E["srate"])
        co = [(c, float(e["latency"])) for e in as_list(E["event"]) for c in [ev_code(e)] if c in CODE]
        seq = "".join(CODE[c] for c, _ in co)
        marks = [(l - 1) / sr for _, l in co]
        t0 = E["etc"].get("T0") if isinstance(E["etc"], dict) else None
        rec = pd.Timestamp(*[int(x) for x in t0]) if t0 is not None and np.size(t0) == 6 else pd.NaT
        ica = np.shape(E.get("icaweights"))
        d = dict(subject=s, group=g, rec_datetime=rec, co_seq=seq, **durations(marks),
                 eeglab_version=str(E["etc"].get("eeglabvers", "")) if isinstance(E["etc"], dict) else "",
                 ref=str(E.get("ref")), n_ica_comp=int(ica[0]) if len(ica) == 2 else 0,
                 history_norm=norm_history(E.get("history", ""), s))
        # iki ondalıklı denetim dosyasından aynı süreler (karşılaştırma)
        a = [float(x) for x in str(aud.loc[s, "co_lat_s"]).split(";")]
        d.update({f"{k}_audit2": v for k, v in durations(a).items()})
        d["rec_audit"] = pd.Timestamp(aud.loc[s, "rec_datetime"])
        rows.append(d)
    D = pd.DataFrame(rows)
    assert (D.rec_datetime == D.rec_audit).all(), "kayıt tarihi denetim dosyasıyla aynı değil"
    assert (D.co_seq.str[:5] == "COCOC").all()
    D["pattern"] = [pattern(a, b) for a, b in zip(D.K2, D.K3)]
    for t in K2_ALT:
        D[f"pattern_K2_{t:.2f}"] = [pattern(a, b, t) for a, b in zip(D.K2, D.K3)]
    D["pattern_audit2"] = [pattern(a, b) for a, b in zip(D.K2_audit2, D.K3_audit2)]
    D["wave"] = np.where(D.group != "cg", "", np.where(D.rec_datetime < WAVE_CUT, "erken", "geç"))
    D["rec_month"] = D.rec_datetime.dt.strftime("%Y-%m")
    hist_ids = {h: i + 1 for i, h in enumerate(sorted(D.history_norm.unique()))}
    D["history_id"] = D.history_norm.map(hist_ids)

    out("# Z1 kayıt zamanlaması (Z_zamanlama_v1_2026-12-24.py)")
    out(f"135 kişi; K3 eksik: {', '.join(D.subject[D.K3.isna()])}")
    out("\nÖrüntü × grup (yuvarlanmamış):\n" + pd.crosstab(D.pattern, D.group).to_string())
    out("\nÖrüntü × grup (iki ondalıklı denetim dosyası):\n" + pd.crosstab(D.pattern_audit2, D.group).to_string())
    ch = D[D.pattern != D.pattern_audit2]
    out("\nYuvarlanmamış sürelerle sınıfı değişen kişiler: " + ("yok" if ch.empty else "; ".join(
        f"{r.subject} ({r.group}): denetim {r.pattern_audit2} → {r.pattern}; K2 {r.K2:.6f} s (denetim {r.K2_audit2:.2f}), K3 {r.K3:.6f} s"
        for r in ch.itertuples())))
    for t in K2_ALT:
        out(f"\nK2 eşiği {t:.2f}:\n" + pd.crosstab(D[f"pattern_K2_{t:.2f}"], D.group).to_string())
    out(f"\nKontrol dalgaları: erken {int((D.wave == 'erken').sum())}, geç {int((D.wave == 'geç').sum())}")
    out("\nBaşlık: EEGLAB sürümü × grup\n" + pd.crosstab(D.eeglab_version, D.group).to_string())
    out("\nBaşlık: referans × grup\n" + pd.crosstab(D.ref, D.group).to_string())
    out(f"\nBaşlık: ICA bileşen sayısı (grup başına en küçük–ortanca–en büyük):\n" +
        D.groupby("group").n_ica_comp.agg(["min", "median", "max"]).to_string())
    out(f"\nFarklı işlem geçmişi metni (kimlik, dosya adı, yol, tarih ve saat çıkarılmış): {len(hist_ids)}")
    D.drop(columns=["history_norm", "rec_audit"]).to_csv(OUT / f"{STEM}_kisiler.csv", index=False, encoding="utf-8-sig")
    H = []
    for h, i in hist_ids.items():
        m = D.history_norm == h
        H.append(dict(history_id=i, n=int(m.sum()), **{f"grup_{g}": int((m & (D.group == g)).sum()) for g in ["sg", "sg2", "cg"]},
                      **{f"oruntu_{k}": int((m & (D.pattern == k)).sum()) for k in [1, 2, 3]},
                      dalga_erken=int((m & (D.wave == "erken")).sum()), dalga_gec=int((m & (D.wave == "geç")).sum()), metin=h))
    pd.DataFrame(H).to_csv(OUT / f"{STEM}_basliklar.csv", index=False, encoding="utf-8-sig")
    LOG.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
