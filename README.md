# Makine Öğrenmesi Tabanlı Toprak Nemi Tahmini (Tasarım Çalışması I)

Bilecik Şeyh Edebali Üniversitesi, Bilgisayar Mühendisliği, BM331 Tasarım Çalışması I.
TÜBİTAK 2209-A projesi ("Makine Öğrenmesi Tabanlı Toprak Nemi Tahmini ile Öngörülü Akıllı Sulama: ESP32 Tabanlı Prototip ve Üç Sulama Yönteminin Deneysel Karşılaştırması") kapsamındaki ilk aşama.

Bu depo, açık veri setleri üzerinde 6 ve 12 saat sonraki toprak nemini tahmin eden Ridge, Random Forest ve XGBoost modellerini; "şimdiki değer", "doğrusal eğilim" ve "dün aynı saat" baz çizgileriyle zaman bloklu bir düzende karşılaştıran deney kodunu içerir.

> Sonuçlar yöntem geliştirme ve ön fizibilite niteliğindedir. Kullanılan AGC verisi taş yünü ortamına aittir, saksı toprağı için doğrulama değildir.

## Klasör yapısı

| Dosya | Ne yapar | Çıktısı |
|---|---|---|
| `sistematik_model_v2.py` | Ana deney: veriyi okur, temizler, saatlik adıma eşitler, girdileri üretir, 4 zaman bloğunda 3 baz çizgi ve 9 model varyantını çalıştırır, tabloları yazar | `tahminler_v2.csv`, `sonuclar_v2.txt` |
| `grafik.py` | Tahmin örneği grafiklerini çizer | `grafik_*.png` |
| `kaydet.py` | Reference bölmesi, 6 saat, Temel+Saat+Dün girdisiyle Ridge ve Random Forest eğitip kaydeder | `.joblib` dosyaları, Ridge katsayıları (`.json`) |
| `sonuclar/sonuclar_v2.txt` | Raporda kullanılan tablo çıktıları | |
| `eski/` | İlk deneme (gelecekteki sulama bilgisi girdi olarak verilmişti); raporda ikincil analiz olarak yer alır | |

## Girdi kümeleri (ablasyon)

- **Temel:** geçmiş nem, 3/6/24 saatlik nem değişimi, sera sıcaklığı ve bağıl nemi, son 6 ve 24 saatteki sulama
- **Temel+Saat:** Temel + günün saati (sin–cos)
- **Temel+Saat+Dün:** Temel+Saat + dün aynı saatteki nem ve dünkü nem farkı

Hiçbir ana modele gelecekteki sulama miktarı verilmez. Gelecekteki sulama yalnızca "sulamasız pencere"yi değerlendirmede seçmek ve ikincil analiz için hesaplanır.

## Veri

Veri dosyaları bu depoda yoktur. Aşağıdaki kaynaklardan indirilebilir:

- Autonomous Greenhouse Challenge 2019 (4TU, CC0): https://doi.org/10.4121/uuid:88d22c60-21b3-4ea8-90db-20249a5be2a7
- Arnesano çok sektörlü sulama veri seti (Mendeley, CC BY 4.0): https://doi.org/10.17632/c837v6p8ph.2

AGC verisi her bölme için ayrı klasörde beklenir:

```
<veri_klasoru>/Reference/GrodanSens.csv
<veri_klasoru>/Reference/GreenhouseClimate.csv
<veri_klasoru>/TheAutomators/...   (AICU, Automatoes, Digilog, IUACAAS için aynı)
```

## Çalıştırma

```bash
pip install -r requirements.txt

# Windows (PowerShell)
$env:AGC_KLASOR = "C:\yol\veri_klasoru"
# Linux / macOS
export AGC_KLASOR=/yol/veri_klasoru

python sistematik_model_v2.py   # ana deney (birkaç dakika sürer)
python grafik.py                # grafikler
python kaydet.py                # modelleri kaydeder
```

`AGC_KLASOR` verilmezse betikler kod içindeki varsayılan yolu kullanır; kendi klasörünüze göre değiştirin.

## Tekrarlanabilirlik

Random Forest için `random_state=0` kullanılmıştır. Eğitim–test ayrımı zaman sıralıdır (son yarı 4 bloğa bölünür, eğitim ile test arasında 12 saat boşluk bırakılır).

## Kütüphaneler

pandas, numpy, scikit-learn, xgboost, matplotlib, joblib (bkz. `requirements.txt`).
