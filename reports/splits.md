# Veri Bölme

Kaynak: `data/raw/train.csv` (159,571 yorum). Sınıf oranı korunarak bölündü (seed = 42).

| Parça | Kullanım | Yorum | Oran | Toksik | Toksik oranı |
|---|---|---|---|---|---|
| train | Model eğitimi (+ eşik seçimi için doğrulama) | 111,699 | %70.0 | 11,357 | %10.17 |
| test | Hold-out değerlendirme | 23,936 | %15.0 | 2,434 | %10.17 |
| stream | Kafka ile canlı akış | 23,936 | %15.0 | 2,434 | %10.17 |

Parçalar arasında ortak yorum yok (159,571 farklı id = 159,571 satır).
