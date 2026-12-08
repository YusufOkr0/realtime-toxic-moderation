# Keşifsel Veri Analizi

Kaynak: Kaggle, *Jigsaw Toxic Comment Classification Challenge* (`train.csv`).
Wikipedia tartışma sayfası yorumları. Analiz Spark ile yapıldı (`training/eda.py`).

## Veri kalitesi

| Kontrol | Sonuç |
|---|---|
| Satır sayısı | 159,571 |
| Eksik (null) değer | id: 0, comment_text: 0, toxic: 0, severe_toxic: 0, obscene: 0, threat: 0, insult: 0, identity_hate: 0 |
| Boş yorum | 0 |
| Tekrar eden id | 0 |
| Tekrar eden yorum metni | 0 |

## Etiket dağılımı

| Etiket | Pozitif | Oran |
|---|---|---|
| toxic | 15,294 | %9.58 |
| severe_toxic | 1,595 | %1.00 |
| obscene | 8,449 | %5.29 |
| threat | 478 | %0.30 |
| insult | 7,877 | %4.94 |
| identity_hate | 1,405 | %0.88 |
| is_toxic | 16,225 | %10.17 |

- Hedef etiket **`is_toxic`** = 6 etiketten herhangi biri 1 ise 1.
- `toxic = 0` olduğu halde başka bir etiketi 1 olan yorum sayısı: **931**. Yalnızca `toxic` sütunu
  hedef alınsaydı bu yorumlar temiz sayılırdı.
- Toksik yorumlarda aynı anda kaç etiket var: 1 etiket: 6,360, 2 etiket: 3,480, 3 etiket: 4,209, 4 etiket: 1,760, 5 etiket: 385, 6 etiket: 31.
- Veri dengesiz (yaklaşık 9'a 1). Bu yüzden modelde sınıf ağırlığı kullanılacak ve sonuçlar F1 ile PR-AUC ile de raporlanacak.

![Etiket yaygınlığı](figures/label_prevalence.png)

## Metin özellikleri

| Özellik | Temiz | Toksik |
|---|---|---|
| Yorum sayısı | 143,346 | 16,225 |
| Karakter (ortanca / p90 / p99) | 216 / 916 / 3360 | 128 / 605 / 4366 |
| Kelime (ortanca / p90) | 37 / 156 | 23 / 106 |
| Satır sonu içeren | %59.9 | %53.4 |
| IP adresi içeren | %5.9 | %8.5 |
| URL içeren | %3.4 | %1.5 |
| Çoğu büyük harf (> %50) | %0.5 | %8.7 |

![Uzunluk dağılımı](figures/length_distribution.png)

![Metin özellikleri](figures/text_features.png)

## Ön işlemeye etkisi

Temizlik adımları ayrı bir betikte değil, **Spark MLlib Pipeline'ın ilk aşamasında** yapılır. Böylece
eğitim verisi ve canlı akıştan gelen yorumlar birebir aynı işlemden geçer:

- satır sonları boşluğa çevrilir,
- URL'ler ve IP adresleri tek bir simgeye çevrilir (Wikipedia'da IP adresi anonim kullanıcı imzasıdır, anlam taşımaz),
- metin küçük harfe çevrilir ve kelimelere ayrılır.
