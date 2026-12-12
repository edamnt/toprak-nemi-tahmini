# -*- coding: utf-8 -*-
"""Tahmin örnek grafikleri (v2). Girdi: tahminler_v2.csv (sistematik_model_v2.py üretir)."""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

df = pd.read_csv("tahminler_v2.csv", parse_dates=["zaman"])

cizgiler = [
    ("hedef", "Gerçek nem", "black", "-"),
    ("Şimdiki değer", "Şimdiki değer", "gray", ":"),
    ("Doğrusal eğilim", "Doğrusal eğilim", "tab:green", ":"),
    ("Dün aynı saat", "Dün aynı saat", "tab:blue", "--"),
    ("Random Forest (Temel)", "Random Forest (Temel)", "tab:orange", "-"),
    ("Random Forest (Temel+Saat+Dün)", "Random Forest (Temel+Saat+Dün)", "tab:red", "-"),
    ("Ridge (Temel+Saat+Dün)", "Ridge (Temel+Saat+Dün)", "tab:purple", "-"),
]


def ciz(bolme, ufuk, blok=3, saat=96):
    d = df[(df["bolme"] == bolme) & (df["ufuk"] == ufuk) & (df["blok"] == blok)]
    d = d.sort_values("zaman").head(saat)
    x = d["zaman"] + pd.to_timedelta(ufuk, unit="h")   # tahminin ilgili olduğu an
    fig, ax = plt.subplots(figsize=(12, 5))
    for sutun, etiket, renk, stil in cizgiler:
        ax.plot(x, d[sutun], label=etiket, color=renk, linestyle=stil,
                linewidth=2 if sutun == "hedef" else 1.3)
    kuru = d[d["kuru_sec"]]
    ax.scatter(kuru["zaman"] + pd.to_timedelta(ufuk, unit="h"), kuru["hedef"],
               marker="v", color="tab:cyan", s=45, zorder=5,
               label="Sulamasız pencere (değerlendirmeye alınan)")
    ax.set_ylim(d["hedef"].min() - 4, d["hedef"].max() + 4)
    ax.set_title(f"{bolme} - {ufuk} saatlik tahmin (tahminler {ufuk} saat önceden yapılmıştır)")
    ax.set_xlabel("Zaman")
    ax.set_ylabel("Kök bölgesi nemi (%)")
    ax.legend(loc="best", fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    dosya = f"grafik_{bolme}_{ufuk}s.png"
    fig.savefig(dosya, dpi=150)
    plt.close(fig)
    print("Kaydedildi:", dosya)


for bolme in ["Reference", "TheAutomators"]:
    for ufuk in (6, 12):
        ciz(bolme, ufuk)
