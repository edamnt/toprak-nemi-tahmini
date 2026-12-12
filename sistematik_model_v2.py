# -*- coding: utf-8 -*-
"""
Sistematik deney (v2) - hoca geri bildirimine göre güncellendi.

Değişiklikler (eski sistematik_model.py'ye göre):
1) 'su_gelecek' (önümüzdeki h saatte verilecek sulama) ARTIK ANA MODELLERİN GİRDİSİ DEĞİL.
   Yalnızca değerlendirme aşamasında "sulamasız pencere"yi seçmek için kullanılır.
2) Ablasyon: girdi kümesi 3 kademe
      Temel          : geçmiş nem, nem değişimleri, geçmiş sulama, sera sıcaklık/nem
      Temel+Saat     : Temel + saat (sin-cos)
      Temel+Saat+Dün : Temel + saat + dün aynı saatteki nem (ve dünkü nem farkı)
3) İkincil (ek) analiz: eski senaryo "gelecekteki sulama planı bilinir" ayrı tabloda
      (Plan bilinir) olarak kalır; ana sonuç değildir.
4) Kuruma dönemi tablosu (ek): sulamasız VE nemin gerçekten düştüğü pencereler.
      Bu pencereler sonuca bakılarak seçildiği için yalnızca yardımcı analizdir.
"""
import os
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from xgboost import XGBRegressor

KLASOR = Path(os.environ.get("AGC_KLASOR", r"C:\Users\eda20\OneDrive\Masaüstü\Yeni klasör"))
BOLMELER = ["Reference", "TheAutomators", "AICU", "Automatoes", "Digilog", "IUACAAS"]
UFUKLAR = (6, 12)
BOSLUK = 12          # eğitim ile test arasındaki saat
BLOK_SAYISI = 4      # verinin son yarısı 4 ayrık test bloğuna bölünür
KURU_ESIK = 0.05     # sonraki saatlerde bundan az sulama = "sulamasız pencere"
KURUMA_ESIK = 1.0    # kuruma dönemi: sulamasız ve nem en az bu kadar puan düşmüş
MIN_PENCERE = 10     # bir blokta en az bu kadar bağımsız pencere olmalı
TOPLAM_VAKA = len(BOLMELER) * BLOK_SAYISI
CIKTI_TXT = "sonuclar_v2.txt"
CIKTI_CSV = "tahminler_v2.csv"

# ---------- Girdi kümeleri (hiçbirinde gelecek sulama bilgisi YOK) ----------
TEMEL = ["nem", "nem_degisim_3s", "nem_degisim_6s", "nem_degisim_24s",
         "sicak", "hnem", "su_son_6s", "su_son_24s"]
SAAT = TEMEL + ["saat_sin", "saat_cos"]
DUN = SAAT + ["dun", "dun_nem_farki"]
PLAN = DUN + ["su_gelecek"]          # yalnızca ek analiz: "plan bilinir" senaryosu

KUMELER = {"Temel": TEMEL, "Temel+Saat": SAAT, "Temel+Saat+Dün": DUN}

TABANLAR = ["Şimdiki değer", "Doğrusal eğilim", "Dün aynı saat"]
MODEL_ADLARI = ["Ridge", "Random Forest", "XGBoost"]
ANA = TABANLAR + [f"{m} ({k})" for k in KUMELER for m in MODEL_ADLARI]
EK = TABANLAR + [f"{m} (Plan bilinir)" for m in MODEL_ADLARI]


def yaz(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    with open(CIKTI_TXT, "a", encoding="utf-8") as f:
        f.write(s + "\n")


def hazirla(bolme):
    g = pd.read_csv(KLASOR / bolme / "GrodanSens.csv")
    k = pd.read_csv(KLASOR / bolme / "GreenhouseClimate.csv", low_memory=False)
    d = g.merge(k, on="%time")
    d["zaman"] = pd.to_datetime(d["%time"], unit="D", origin="1899-12-30").dt.round("5min")
    for s in ["WC_slab1", "WC_slab2", "Tair", "Rhair", "Cum_irr"]:
        d[s] = pd.to_numeric(d[s], errors="coerce")
    d = d.set_index("zaman").sort_index()
    d.loc[(d["Rhair"] < 0) | (d["Rhair"] > 100), "Rhair"] = np.nan
    d.loc[(d["Tair"] < 5) | (d["Tair"] > 45), "Tair"] = np.nan
    d["nem_ham"] = d[["WC_slab1", "WC_slab2"]].mean(axis=1)
    d["su5"] = d["Cum_irr"].diff().clip(lower=0)
    h = pd.DataFrame({
        "nem": d["nem_ham"].resample("1h").mean(),
        "sicak": d["Tair"].resample("1h").mean(),
        "hnem": d["Rhair"].resample("1h").mean(),
        "su": d["su5"].resample("1h").sum(),
    }).interpolate(limit=3)
    h["nem_degisim_3s"] = h["nem"] - h["nem"].shift(3)
    h["nem_degisim_6s"] = h["nem"] - h["nem"].shift(6)
    h["nem_degisim_24s"] = h["nem"] - h["nem"].shift(24)
    h["saat_sin"] = np.sin(2 * np.pi * h.index.hour / 24)
    h["saat_cos"] = np.cos(2 * np.pi * h.index.hour / 24)
    h["su_son_6s"] = h["su"].rolling(6).sum()
    h["su_son_24s"] = h["su"].rolling(24).sum()
    return h


def veri(bolme, ufuk):
    x = hazirla(bolme)
    # su_gelecek: SADECE sulamasız pencereyi seçmek (ve ek 'plan bilinir' analizi) için
    x["su_gelecek"] = x["su"].rolling(ufuk).sum().shift(-ufuk)
    x["hedef"] = x["nem"].shift(-ufuk)
    x["dun"] = x["nem"].shift(24 - ufuk)
    x["dun_nem_farki"] = x["dun"] - x["nem"]
    # satır kümesi eski deneyle aynı kalsın diye PLAN (=tüm sütunlar) üzerinden eleniyor
    x = x.dropna(subset=PLAN + ["hedef"]).copy()
    x["fark"] = x["hedef"] - x["nem"]
    return x


def modeller():
    return {
        "Ridge": Ridge(),
        "Random Forest": RandomForestRegressor(n_estimators=40, max_depth=7, random_state=0),
        "XGBoost": XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.1, n_jobs=1),
    }


def seyrelt(zamanlar, ufuk):
    """Birbirinden en az 'ufuk' saat uzak pencereleri seçer (üst üste binme olmasın)."""
    secilen, son = [], None
    for t in zamanlar:
        if son is None or (t - son) >= pd.Timedelta(hours=ufuk):
            secilen.append(t)
            son = t
    return secilen


def metrik(g, ad):
    y, p, n0 = g["hedef"].values, g[ad].values, g["nem"].values
    mae = np.mean(np.abs(y - p))
    rmse = np.sqrt(np.mean((y - p) ** 2))
    return mae, rmse, r2_score(y, p), r2_score(y - n0, p - n0)


# ---------- Tahminleri üret ----------
open(CIKTI_TXT, "w", encoding="utf-8").close()
parcalar = []
print("Başlıyor (birkaç dakika sürebilir)...")
for bolme in BOLMELER:
    for ufuk in UFUKLAR:
        try:
            x = veri(bolme, ufuk)
            n = len(x)
            kenar = np.linspace(int(n * 0.5), n, BLOK_SAYISI + 1).astype(int)
            for blok in range(BLOK_SAYISI):
                a, b = kenar[blok], kenar[blok + 1]
                test = x.iloc[a:b]
                egitim = x[x.index < x.index[a] - pd.Timedelta(hours=BOSLUK)]
                if len(egitim) < 500 or len(test) < 20:
                    continue
                c = test[["nem", "hedef"]].copy()
                c["Şimdiki değer"] = test["nem"]
                c["Doğrusal eğilim"] = test["nem"] + test["nem_degisim_3s"] / 3 * ufuk
                c["Dün aynı saat"] = test["dun"]
                for etiket, girdi in list(KUMELER.items()) + [("Plan bilinir", PLAN)]:
                    for ad, m in modeller().items():
                        m.fit(egitim[girdi], egitim["fark"])
                        c[f"{ad} ({etiket})"] = test["nem"] + m.predict(test[girdi])
                kuru = (test["su_gelecek"] < KURU_ESIK).values
                c["gece"] = ~((test.index.hour >= 6) & (test.index.hour < 18))
                c["tum_sec"] = c.index.isin(seyrelt(test.index, ufuk))
                c["kuru_sec"] = c.index.isin(seyrelt(test.index[kuru], ufuk))
                kuruma = kuru & ((test["hedef"] - test["nem"]).values <= -KURUMA_ESIK)
                c["kuruma_sec"] = c.index.isin(seyrelt(test.index[kuruma], ufuk))
                c["bolme"], c["blok"], c["ufuk"] = bolme, blok, ufuk
                parcalar.append(c)
        except Exception as hata:
            print(f"{bolme} {ufuk} saat HATA: {hata}")

df = pd.concat(parcalar).reset_index()
df.to_csv(CIKTI_CSV, index=False)      # grafikler için saklıyoruz


# ---------- Tablolar ----------
def degerlendir(ufuk, baslik, sec, yontemler, ekstra=None):
    d = df[(df["ufuk"] == ufuk) & df[sec]]
    if ekstra is not None:
        d = d[ekstra(d)]
    d = d[d.groupby(["bolme", "blok"])["hedef"].transform("size") >= MIN_PENCERE]
    vaka = d.groupby(["bolme", "blok"]).ngroups
    yaz(f"\n--- {ufuk} saat | {baslik} ---")
    yaz(f"Yeterli pencereli vaka (bölme x blok): {vaka}/{TOPLAM_VAKA}")
    if vaka < 0.5 * TOPLAM_VAKA:
        yaz("Bu veri bu değerlendirme için YETERSİZ; sonuç raporlanmıyor.")
        return
    yaz(f"{'Yöntem':28s} {'MAE':>6s} {'RMSE':>6s} {'R2':>7s} {'R2(değ)':>8s} {'%iyi':>6s} {'blok':>7s}")
    gruplar = list(d.groupby("bolme"))
    taban = {b: min(metrik(g, a)[0] for a in TABANLAR) for b, g in gruplar}
    blok_iyi = {a: [] for a in yontemler}
    for _, g in d.groupby(["bolme", "blok"]):
        en_iyi = min(np.mean(np.abs(g["hedef"] - g[a])) for a in TABANLAR)
        for a in yontemler:
            blok_iyi[a].append(100 * (en_iyi - np.mean(np.abs(g["hedef"] - g[a]))) / en_iyi)
    for a in yontemler:
        ort = np.mean([metrik(g, a) for _, g in gruplar], axis=0)
        iyi = np.mean([100 * (taban[b] - metrik(g, a)[0]) / taban[b] for b, g in gruplar])
        bi = np.array(blok_iyi[a])
        yaz(f"{a:28s} {ort[0]:6.2f} {ort[1]:6.2f} {ort[2]:7.2f} {ort[3]:8.2f} {iyi:+6.0f} {int((bi > 0).sum()):3d}/{len(bi):<3d}")


yaz("=" * 70)
yaz("ANA SONUÇLAR: modellerde gelecek sulama bilgisi YOK")
yaz("=" * 70)
for ufuk in UFUKLAR:
    degerlendir(ufuk, "A) Tüm pencereler", "tum_sec", ANA)
    degerlendir(ufuk, "B) Sulamasız pencereler: hepsi", "kuru_sec", ANA)
    degerlendir(ufuk, "B1) Sulamasız pencereler: gündüz", "kuru_sec", ANA, lambda d: ~d["gece"])
    degerlendir(ufuk, "B2) Sulamasız pencereler: gece", "kuru_sec", ANA, lambda d: d["gece"])
    degerlendir(ufuk, f"B3) Kuruma dönemleri (sulamasız ve nem >= {KURUMA_ESIK} puan düştü; sonuca bakılarak seçildi)",
                "kuruma_sec", ANA)

yaz("\n" + "=" * 70)
yaz("EK ANALİZ: 'gelecekteki sulama planı bilinir' senaryosu (ana sonuç DEĞİL)")
yaz("=" * 70)
for ufuk in UFUKLAR:
    degerlendir(ufuk, "Ek-A) Tüm pencereler (plan bilinir)", "tum_sec", EK)
    degerlendir(ufuk, "Ek-B) Sulamasız pencereler (plan bilinir)", "kuru_sec", EK)
yaz(f"\nTahminler '{CIKTI_CSV}' dosyasına, tablolar '{CIKTI_TXT}' dosyasına yazıldı.")
