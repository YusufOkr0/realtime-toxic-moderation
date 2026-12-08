# Model Değerlendirmesi (hold-out test kümesi)

Model: Spark MLlib Pipeline (temizlik → kelime TF-IDF + harf 4-gram TF-IDF (+ caps_ratio) → Logistic Regression),
Spark 4.3.0, `models/toxic_pipeline`. Test kümesi eğitimde ve parametre seçiminde hiç kullanılmadı.

Test kümesi: **23,936 yorum**, bunların 2,434 tanesi toksik (%10.17).

## Özet

| Metrik | Değer |
|---|---|
| ROC-AUC | **0.9780** |
| PR-AUC | **0.8946** |
| Accuracy | 0.9606 |
| Precision | 0.8206 |
| Recall | 0.7835 |
| F1 (toksik sınıf) | **0.8016** |

Karar eşiği: **0.28** (doğrulama kümesinde F1'i en yüksek yapan değer, modele kaydedildi).

## Karşılaştırma

| Model / eşik | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Her yoruma 'temiz' de (taban çizgisi) | 0.8983 | 0.0000 | 0.0000 | 0.0000 |
| Bizim model, eşik 0.5 | 0.9623 | 0.9096 | 0.6988 | 0.7904 |
| Bizim model, eşik 0.28 | 0.9606 | 0.8206 | 0.7835 | 0.8016 |

Taban çizgisi hiçbir toksik yorumu yakalamadığı halde %89.8 accuracy alıyor. Bu yüzden
dengesiz veride accuracy tek başına yanıltıcıdır; asıl ölçüt F1 ve PR-AUC'dir.

## Karışıklık matrisi (eşik 0.28)

| | Tahmin: temiz | Tahmin: toksik |
|---|---|---|
| **Gerçek: temiz** | 21,085 | 417 |
| **Gerçek: toksik** | 527 | 1,907 |

![ROC ve PR eğrileri](figures/roc_pr_curves.png)

## Alt türlere göre yakalama oranı (recall)

| Alt tür | Testte | Yakalanan |
|---|---|---|
| toxic | 2,285 | %79.8 |
| severe_toxic | 229 | %99.1 |
| obscene | 1,273 | %94.0 |
| threat | 76 | %86.8 |
| insult | 1,208 | %92.3 |
| identity_hate | 218 | %90.8 |

## Modelin en çok ağırlık verdiği kelimeler

En çok **toksik** yönünde: `fuck`, `shit`, `ass`, `fucking`, `stupid`, `idiot`, `bitch`, `cunt`, `crap`, `suck`, `moron`, `asshole`, `dick`, `bullshit`, `sucks`, `gay`, `hell`, `penis`, `wtf`, `idiots`

En çok **temiz** yönünde: `at`, `it`, `thank`, `best`, `thanks`, `sorry`, `as`, `believe`, `talk`, `if`

`caps_ratio` (büyük harf oranı) katsayısı 1.991; tüm özellikler arasında toksik yönünde 398. sırada.

## Parametre seçimi (doğrulama kümesi)

| regParam | PR-AUC |
|---|---|
| 1e-06 | 0.8808 |
| 3e-06 | 0.8854 |
| 1e-05 | 0.8833 |

Seçilen: regParam = 3e-06. Eğitim süresi: 580 sn. Özellik vektörü boyutu: 103,929.

## Örnek tahminler

| Yorum | Olasılık | Tahmin | Gerçek |
|---|---|---|---|
| Important note   DIE. | 0.676 | 1 | 0 |
| If you're in any doubt in the matter, why don't you ask them? | 0.034 | 0 | 0 |
| Answer is here. Let me know, by editing that page, when you've signed up for a Wikipedia identity, thanks. | 0.001 | 0 | 0 |
| Edit your stupidity away. | 0.984 | 1 | 1 |
| Commonwealth Realm Protected Status | 0.039 | 0 | 0 |
| (PUNCH (100x)) & (GUNSHOTS AND KILLS HIM(100x)) 2602:252:D2D:4170:DEA:9F7B:2752:4C92 | 0.352 | 1 | 1 |
| , before the Israelis had F-16s | 0.193 | 0 | 0 |
| " Your quite welcome you deserve it dog" | 0.298 | 1 | 1 |

Toplu tahmin hızı (test kümesi, yerel Spark): saniyede yaklaşık 1,492 yorum.
