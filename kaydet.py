# -*- coding: utf-8 -*-
"""
Reference bölmesi, 6 saat, Temel+Saat+Dün girdisi ile Ridge ve Random Forest eğitir;
modelleri joblib ile, Ridge katsayılarını JSON olarak kaydeder.
Eğitim verisi: serinin ilk yarısı (değerlendirmedeki test bloklarından önceki kısım).
Gelecek sulama bilgisi girdi DEĞİLDİR.
"""
import os
import json
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor

KLASOR = Path(os.environ.get("AGC_KLASOR", r"C:\Users\eda20\OneDrive\Masaüstü\Yeni klasör"))
BOLME, UFUK = "Reference", 6
GIRDILER = ["nem", "nem_degisim_3s", "nem_degisim_6s", "nem_degisim_24s",
            "sicak", "hnem", "su_son_6s", "su_son_24s",
            "saat_sin", "saat_cos", "dun", "dun_nem_farki"]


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


x = hazirla(BOLME)
x["hedef"] = x["nem"].shift(-UFUK)
x["dun"] = x["nem"].shift(24 - UFUK)
x["dun_nem_farki"] = x["dun"] - x["nem"]
x = x.dropna(subset=GIRDILER + ["hedef"]).copy()
x["fark"] = x["hedef"] - x["nem"]
egitim = x.iloc[: int(len(x) * 0.5)]

ridge = Ridge().fit(egitim[GIRDILER], egitim["fark"])
rf = RandomForestRegressor(n_estimators=40, max_depth=7, random_state=0).fit(egitim[GIRDILER], egitim["fark"])

joblib.dump(ridge, "ridge_reference_6s.joblib")
joblib.dump(rf, "rf_reference_6s.joblib")

# Ridge'i cihazda çarpma-toplama ile çalıştırmak için katsayılar
json.dump({"girdiler": GIRDILER,
           "katsayilar": [float(c) for c in ridge.coef_],
           "sabit": float(ridge.intercept_),
           "tahmin": "tahmin_nem = nem + sabit + sum(katsayi_i * girdi_i)"},
          open("ridge_reference_6s.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)

# Doğrulama: elle hesap = sklearn tahmini mi?
ornek = egitim[GIRDILER].iloc[:5].values
elle = ridge.intercept_ + ornek @ ridge.coef_
print("Elle hesap ile sklearn farkı (≈0 olmalı):", float(np.abs(elle - ridge.predict(egitim[GIRDILER].iloc[:5])).max()))
print("Kaydedildi: ridge_reference_6s.joblib, rf_reference_6s.joblib, ridge_reference_6s.json")