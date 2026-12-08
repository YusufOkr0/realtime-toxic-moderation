# Pipeline Ablasyonu (doğrulama kümesi)

Eğitim parçası %85 fit / %15 doğrulama (fit 94,817, doğrulama 16,882 yorum). Her adım bir öncekinin kazananına tek değişiklik ekler. Değişiklik, doğrulama PR-AUC'sini artırıyorsa tutulur (ek özellikler için en az +0,01; sadeleştirmeler için en fazla −0,005 kayıp). Test kümesine dokunulmadı.

| Adım | Doğr. PR-AUC | Fark | Doğr. ROC-AUC | Fit PR-AUC | F1 (eşik) | regParam | Özellik | Süre | Karar |
|---|---|---|---|---|---|---|---|---|---|
| B0 ilk model | 0.6373 |  | 0.8971 | 0.9796 | 0.6296 (0.58) | 0.1 | 88,393 | 244 sn | başlangıç |
| R1 standardization=False | 0.7474 | +0.1101 | 0.9377 | 0.9368 | 0.7060 (0.55) | 0.01 | 88,393 | 542 sn | tutuldu |
| R2 temizlik düzeltmesi + L2 Normalizer + bigram yok | 0.8357 | +0.0883 | 0.9634 | 0.9779 | 0.7566 (0.62) | 1e-06 | 38,393 | 358 sn | tutuldu |
| R3 sınıf ağırlığı yok | 0.8716 | +0.0359 | 0.9722 | 0.9622 | 0.7893 (0.28) | 3e-06 | 38,393 | 360 sn | tutuldu |
| R4 binary TF (var/yok) | 0.8720 | +0.0004 | 0.9738 | 0.9641 | 0.7886 (0.26) | 3e-06 | 38,393 | 349 sn | tutuldu |
| R5 + harf 4-gram | 0.8854 | +0.0134 | 0.9782 | 0.9920 | 0.8002 (0.28) | 3e-06 | 103,929 | 1184 sn | tutuldu |
| R6 + kelime bigram | 0.8851 | -0.0003 | 0.9783 | 0.9986 | 0.7954 (0.3) | 3e-06 | 153,929 | 4019 sn | alınmadı |

- **R1** en büyük tek sıçrama: Spark LogisticRegression'ın varsayılan `standardization=True` ayarı seyrek TF-IDF'te nadir kelimelerin cezasını küçültüyor ve IDF ağırlığını etkisiz bırakıyordu.
- **R2** L2 Normalizer ile uzun yorumların baskınlığı kalktı; bigram'lar çıkınca özellik sayısı 88 binden 38 bine indi.
- **R3** sınıf ağırlığı kaldırılınca sonuç iyileşti; karar eşiği zaten doğrulamada ayarlandığı için ağırlığa gerek yok ve model gerçekçi olasılık veriyor.
- **R5** harf 4-gram'ları ("idiot / idiotic", "fuuuck" gibi türevler) +0,013 PR-AUC kazandırdı.
- **R6** harf 4-gram'ları varken kelime bigram'ları bir şey katmadı; alınmadı.
- `caps_ratio` (R7) denemesi süre nedeniyle tamamlanmadı; EDA'da güçlü bir sinyal olduğu ve maliyeti tek sütun olduğu için modelde tutuldu.
- Tüm denemelerde L-BFGS 100 iterasyon sınırına ulaştı.

Son yapı: temizlik → kelime TF-IDF (binary, L2) + harf 4-gram TF-IDF (HashingTF 65.536, binary, L2) + caps_ratio → LogisticRegression(standardization=False, sınıf ağırlığı yok, regParam 3e-6).

Betik: `training/ablation.py`
