# Canlı Toksik Yorum Moderasyonu

Kafka, Spark Structured Streaming ve Spark MLlib ile gerçek zamanlı yorum moderasyonu.
Platforma düşen her yorum Kafka'dan akar, Spark'ta eğitilmiş bir MLlib modeliyle **toksik / temiz** diye
sınıflandırılır, sonuç PostgreSQL'e yazılır ve iki canlı ekranda izlenir: bir analiz paneli ve toksik
mesajları sohbetten anında silen bir canlı yayın sayfası.

![Canlı yayın arayüzü: toksik mesaj 1,5 saniyede sohbetten kaldırıldı](docs/images/live_ui.png)

📄 Proje raporu (İngilizce, PDF): [docs/Project_Documentation.pdf](docs/Project_Documentation.pdf)

## İçindekiler

1. [Özet](#1-özet)
2. [Kullanılan teknolojiler](#2-kullanılan-teknolojiler)
3. [Veri seti](#3-veri-seti)
4. [Veri analizi yöntemleri](#4-veri-analizi-yöntemleri)
5. [Genel akış şeması](#5-genel-akış-şeması)
6. [Bulgular](#6-bulgular)
7. [Zaman çizelgesi](#7-zaman-çizelgesi)
8. [Çalıştırma](#8-çalıştırma)
9. [Klasör yapısı](#9-klasör-yapısı)

## 1. Özet

**Senaryo:** Bir yayın platformunun sohbetine saniyede birkaç yorum düşüyor; hakaret, küfür ve tehdit içerenler
insan moderatöre gerek kalmadan, yayın sürerken kaldırılmalı.
**Cevaplanan soru:** Gelen bir yorum toksik mi, ve bu karar canlı akışta kaç saniyede verilebilir?
**Ana sonuç:** Jigsaw veri setiyle Spark MLlib'de eğitilen kelime + harf 4-gram TF-IDF ve Logistic Regression
modeli, eğitimde hiç görülmemiş test kümesinde **ROC-AUC 0,978, PR-AUC 0,895, F1 0,80** aldı. Canlı akışta
yorumun Kafka'ya girişinden tahminin veritabanına yazılmasına kadar geçen **ortanca süre 1,2–1,5 saniye**;
toksik mesaj sohbetten 1,5–3 saniye içinde siliniyor. Modeli iyileştirirken en büyük kazanç yeni bir algoritmadan
değil, Spark LogisticRegression'ın varsayılan `standardization` ayarını kapatmaktan geldi (PR-AUC 0,64 → 0,75).

## 2. Kullanılan teknolojiler

| Katman | Teknoloji | Sürüm | Görevi |
|---|---|---|---|
| Mesaj kuyruğu | Apache Kafka (KRaft modu, ZooKeeper yok) | 4.3.2 | 3 düğümlü küme; `comments.raw` ve `comments.moderation` topic'leri |
| Akış işleme | Spark Structured Streaming (PySpark) | 4.3.0 | Kafka'dan okur, modeli uygular, sonuçları yazar |
| Makine öğrenmesi | Spark MLlib `Pipeline` | 4.3.0 | Temizlik + TF-IDF + Logistic Regression tek modelde |
| Sonuç deposu | PostgreSQL | 17 | `predictions` tablosu |
| Analiz paneli | Streamlit | 1.68 | 5 sn'de bir yenilenen canlı panel |
| Canlı yayın demosu | FastAPI + WebSocket | 0.165 | Sohbet akışı, toksik mesajı silme, izleyici mesajı gönderme |
| Producer | Python + confluent-kafka | 3.12 / 2.x | Akış verisini ayarlanabilir hızda JSON olarak gönderir |
| Çalıştırma | Docker Compose | – | Tüm servisler tek komutla, yerel makinede |

Spark işleri (EDA, veri bölme, eğitim, akış) tek bir Docker imajında çalışır:
`apache/spark:4.3.0-scala2.13-java21-python3-ubuntu`. Kafka ve PostgreSQL bağlayıcıları imaj oluşturulurken indirilir.
Sistem 16 GB RAM'li bir dizüstü bilgisayarda çalıştırıldı.

## 3. Veri seti

| | |
|---|---|
| Kaynak | Kaggle — [Jigsaw Toxic Comment Classification Challenge](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge/data), `train.csv` |
| İçerik | Wikipedia tartışma sayfası yorumları (İngilizce), insanlar tarafından etiketlenmiş |
| Boyut | 159.571 yorum, yaklaşık 68 MB |
| Sütunlar | `id`, `comment_text` ve 6 etiket: `toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate` (0/1) |
| Hedef değişken | `is_toxic` = 6 etiketten herhangi biri 1 ise 1 (pozitif oran **%10,17**) |

**Bölme** (sınıf oranı korunarak, `training/split_data.py`):

| Parça | Kullanım | Yorum |
|---|---|---|
| train (%70) | Model eğitimi; içinden %15'i parametre ve eşik seçimi için doğrulama | 111.699 |
| test (%15) | Hold-out değerlendirme, yalnızca en sonda bir kez | 23.936 |
| stream (%15) | Kafka ile canlı akış simülasyonu | 23.936 |

**Veri kalitesi bulguları** (ayrıntı: [reports/eda.md](reports/eda.md)):

- Eksik değer, boş yorum, tekrar eden id veya metin yok.
- Veri dengesiz: her 10 yorumdan yaklaşık 1'i toksik. Bu yüzden accuracy yanıltıcı; F1 ve PR-AUC esas alındı.
- 931 yorumda `toxic = 0` ama başka bir etiket 1. Hedef yalnızca `toxic` olsaydı bunlar temiz sayılırdı.
- Yorumlar çok satırlı (CSV çok satırlı alanlarla okunmalı), URL ve IP adresi içeriyor (IP, Wikipedia'da anonim kullanıcı imzası).
- Uzunluk çok değişken: ortanca 37 kelime, en uzun %1'i 3.000+ karakter (çoğu aynı kelimenin tekrarı).
- Tamamı büyük harf yazılmış yorumlar toksiklerde %8,7, temizlerde %0,5. En ayırt edici tek işaret bu.

| | |
|---|---|
| ![Etiket yaygınlığı](reports/figures/label_prevalence.png) | ![Metin özellikleri](reports/figures/text_features.png) |

## 4. Veri analizi yöntemleri

### Ön işleme ve özellikler

Temizlik dahil bütün adımlar **tek bir Spark MLlib `Pipeline`** içinde. Kaydedilen model eğitimde ve canlı akışta
ham `comment_text`'e birebir aynı işlemi uygular ([training/pipeline.py](training/pipeline.py)).

| # | Aşama | Ne yapar |
|---|---|---|
| 1 | `SQLTransformer` | Küçük harf, satır sonu → boşluk, URL → `urltoken`, IP → `iptoken`; `caps_ratio` = büyük harf oranı (5 harften kısa yorumlarda 0) |
| 2 | `RegexTokenizer` | Kelimelere ayırır. Stop-word **çıkarılmaz**: "you" hakaretlerde anlam taşır |
| 3 | `CountVectorizer` (binary) + `IDF` + `Normalizer` | Kelime TF-IDF'i (50.000 kelime, en az 3 yorumda geçen), uzunluğa göre L2 ölçekleme |
| 4 | `RegexTokenizer` + `NGram(4)` + `HashingTF` + `IDF` + `Normalizer` | İlk 800 karakterin harf 4-gram'ları (65.536 boyut): "idiot / idiotic", "fuuuck" gibi türevler |
| 5 | `VectorAssembler` | Kelime vektörü + harf vektörü + `caps_ratio` → 103.929 özellik |
| 6 | `LogisticRegression` | `standardization=False`, L2 düzenlileştirme, sınıf ağırlığı yok |

### Algoritma ve değerlendirme

- **Model:** Logistic Regression. Hızlı (toplu tahminde saniyede ~1.500 yorum), canlı akışa uygun ve katsayıları okunabiliyor.
- **Parametre seçimi:** `regParam` doğrulama kümesinde PR-AUC'ye göre seçildi (3·10⁻⁶).
- **Karar eşiği:** doğrulama kümesinde F1'i en yüksek yapan eşik (0,28) modele kaydedildi.
- **Değerlendirme:** test kümesinde Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC; ayrıca "her yoruma temiz de" taban çizgisiyle karşılaştırma.
- **Ablasyon:** her pipeline adımı tek tek eklenip çıkarılarak katkısı doğrulama kümesinde ölçüldü ([reports/ablation.md](reports/ablation.md)):

| Adım | Doğrulama PR-AUC | F1 | Karar |
|---|---|---|---|
| İlk model (kelime + bigram TF-IDF, varsayılan ayarlar, sınıf ağırlıklı) | 0,637 | 0,63 | başlangıç |
| `standardization=False` | 0,747 | 0,71 | tutuldu |
| Temizlik düzeltmesi + L2 Normalizer + bigram yok | 0,836 | 0,76 | tutuldu |
| Sınıf ağırlığı yok | 0,872 | 0,79 | tutuldu |
| Binary TF (kelime var / yok) | 0,872 | 0,79 | tutuldu (nötr) |
| + harf 4-gram | **0,885** | **0,80** | tutuldu |
| + kelime bigram (geri) | 0,885 | 0,80 | alınmadı (katkı yok, 50 bin ek özellik) |

## 5. Genel akış şeması

### Mimari

```mermaid
flowchart LR
    subgraph offline["Çevrimdışı eğitim (Spark)"]
        csv[("Kaggle<br/>train.csv")] --> split["split_data.py<br/>train / test / stream"]
        split --> train["train.py<br/>MLlib Pipeline"]
        train --> model[("models/<br/>toxic_pipeline")]
        split --> eval["evaluate.py<br/>test metrikleri"]
        model --> eval
    end

    subgraph live["Canlı akış (Docker Compose)"]
        producer["Producer<br/>JSON, RATE mesaj/sn"] --> raw{{"Kafka<br/>comments.raw"}}
        raw --> spark["Spark Structured Streaming<br/>PipelineModel.transform"]
        spark --> pg[("PostgreSQL<br/>predictions")]
        spark --> mod{{"Kafka<br/>comments.moderation"}}
        pg --> st["Streamlit paneli<br/>:8501"]
        raw --> ui["Canlı yayın<br/>FastAPI + WebSocket :8080"]
        mod --> ui
        ui -- "izleyici mesajı" --> raw
    end

    split -. stream parçası .-> producer
    model -. yüklenir .-> spark
```

- **Kafka:** 3 düğüm, her biri hem broker hem KRaft controller. İki topic de 3 partition ve replication factor 2.
  Bir düğüm kapanırsa diğerleri çalışmaya devam eder. Mesaj anahtarı `comment_id`.
- **İki topic, iki tüketici:** `comments.raw` hem Spark'a hem canlı yayın sayfasına gider. Spark'ın kararları
  `comments.moderation` üzerinden sayfaya döner ve sayfa toksik mesajı siler.
- **Spark:** 1 saniyelik micro-batch'ler, checkpoint ile kaldığı yerden devam eder. Her batch `foreachBatch` ile
  hem PostgreSQL'e hem Kafka'ya yazılır.

### Bir yorumun yolculuğu (sequence diyagramı)

```mermaid
sequenceDiagram
    participant P as Producer
    participant R as Kafka comments.raw
    participant S as Spark (MLlib)
    participant M as Kafka comments.moderation
    participant U as Canlı yayın sayfası
    participant D as PostgreSQL
    participant L as Streamlit

    P->>R: JSON yorum (key = comment_id)
    R-->>U: yorum sohbette görünür ( … )
    R->>S: readStream, 1 sn'lik micro-batch
    S->>S: temizlik → TF-IDF → LogisticRegression
    S->>D: tahmin satırı (append)
    S->>M: {prediction, probability}
    M-->>U: toksik → mesaj silinir, temiz → ✓
    loop her 5 sn
        L->>D: SQL sorgusu
        D-->>L: grafikler güncellenir
    end
```

Daha ayrıntılı, el çizimi görünümlü diyagramlar `docs/` klasöründe ([Excalidraw](https://excalidraw.com) ile açılır):
[architecture.excalidraw](docs/architecture.excalidraw) (mimari, Kafka partition dağılımı),
[flow.excalidraw](docs/flow.excalidraw) (zaman eksenli akış),
[simple_flow.excalidraw](docs/simple_flow.excalidraw) (sade akış).

## 6. Bulgular

### Test kümesi sonuçları (23.936 yorum, 2.434 toksik)

| Metrik | Değer |
|---|---|
| ROC-AUC | **0,978** |
| PR-AUC | **0,895** |
| F1 (toksik sınıf) | **0,802** |
| Precision / Recall | 0,821 / 0,784 |
| Accuracy | 0,961 (taban çizgisi "hepsi temiz": 0,898) |

| | Tahmin: temiz | Tahmin: toksik |
|---|---|---|
| **Gerçek: temiz** | 21.085 | 417 |
| **Gerçek: toksik** | 527 | 1.907 |

![ROC ve PR eğrileri](reports/figures/roc_pr_curves.png)

Alt türlere göre yakalama oranı: `severe_toxic` %99, `obscene` %94, `insult` %92, `identity_hate` %91,
`threat` %87, genel `toxic` %80. Ayrıntılar ve örnek tahminler: [reports/metrics.md](reports/metrics.md).

### Canlı akış

| Ölçüm | Değer |
|---|---|
| Akış hızı | 3 yorum/sn (`RATE` ile ayarlanır) |
| Kafka → tahmin ortanca gecikme | 1,2–1,5 sn |
| Toksik mesajın sohbetten silinmesi | 1,5–3 sn |
| Canlı akışta F1 (gerçek etiketle) | 0,78–0,80 (test sonucuyla tutarlı) |
| Batch süresi | 1–4 sn |
| Toplu tahmin hızı (test kümesi) | saniyede yaklaşık 1.500 yorum |

**Streamlit paneli:** yorum hızı, toksik oranı, gecikme, zaman serisi, canlı doğruluk ve son işaretlenen yorumlar.

![Streamlit paneli](docs/images/dashboard.png)

**Spark UI** (`:4040` → Structured Streaming): input rate, process rate, batch süresi. Ortadaki tepe, producer kısa
süre durdurulup devam ettirildiğinde biriken mesajların tek batch'te işlenmesi; sistem birikmeyi hemen eritiyor.

![Spark UI akış istatistikleri](docs/images/spark_ui_statistics.png)

### Ne öğrendik

- **Varsayılan ayarlar her zaman doğru değil.** Spark LogisticRegression her özelliği standartlaştırır. Seyrek
  TF-IDF'te bu, nadir kelimelerin cezasını küçültüp IDF'i etkisiz bırakıyordu. Tek satırlık bu değişiklik, algoritma
  değiştirmekten daha çok kazandırdı.
- **Daha çok ön işleme daha iyi değil.** Stop-word çıkarmak "you" gibi hakaret sinyallerini siler; kelime
  bigram'ları harf 4-gram'ları varken hiçbir şey katmadı ama özellik sayısını 50 bin artırdı.
- **Sınıf ağırlığı yerine eşik ayarı.** Dengesiz veride sınıf ağırlığı kullanmak yerine eşiği doğrulamada ayarlamak
  hem daha iyi sonuç verdi hem de modelin olasılıklarını gerçekçi bıraktı (arayüzde gösterilen oran anlamlı).
- **Önyargı:** Modelin toksik saydığı kelimelerden biri "gay". Kimlik bildiren kelimeler eğitim verisinde sık sık
  hakaretlerle birlikte geçtiği için model bunları tek başına da toksik sayma eğiliminde. Gerçek bir platformda bu
  ayrıca ele alınmalı.
- **Hız / doğruluk dengesi:** Harf 4-gram'ları doğruluğu artırdı ama batch süresini de uzattı; 3 yorum/sn için
  yeterli, çok daha yüksek hızlarda daha fazla Spark çekirdeği gerekir.
- **Yalnızca İngilizce:** Model İngilizce Wikipedia yorumlarıyla eğitildi; Türkçe mesajları değerlendiremez.

## 7. Zaman çizelgesi

![Gantt şeması](docs/images/gantt.png)

Şema [docs/gantt.py](docs/gantt.py) ile üretilir; haftalar dosyadaki listeden değiştirilebilir.

## 8. Çalıştırma

Gereksinim: Docker Desktop (en az 6 GB RAM ayrılmış).

### Veri ve model

Kaggle'dan `train.csv` dosyasını indirip `data/raw/train.csv` olarak koyun. Sonra:

```bash
docker compose --profile tools build trainer                      # ortak Spark imajı (bir kez)
docker compose run --rm trainer python training/eda.py            # -> reports/eda.md, reports/figures/
docker compose run --rm trainer python training/split_data.py     # -> data/splits/{train,test,stream}
docker compose run --rm trainer python training/train.py          # -> models/toxic_pipeline/ (~10 dk)
docker compose run --rm trainer python training/evaluate.py       # -> reports/metrics.md
docker compose run --rm trainer python training/ablation.py       # (isteğe bağlı, 1–2 saat) -> reports/ablation.md
```

Eğitilmiş model depoda hazır geliyor (`models/toxic_pipeline/`). Yalnızca canlı akışı çalıştırmak için yine de
`split_data.py` ile `data/splits/stream` oluşturulmalıdır.

### Canlı sistem

```bash
docker compose up -d          # Kafka x3, PostgreSQL, Spark akışı, producer, Streamlit, canlı yayın
```

| Adres | Ne |
|---|---|
| http://localhost:8080 | Canlı yayın + sohbet (alttaki kutudan mesaj yazılabilir) |
| http://localhost:8501 | Streamlit analiz paneli |
| http://localhost:4040 | Spark UI → Structured Streaming |

```bash
docker compose logs -f spark-stream      # her micro-batch'in özeti
docker compose logs kafka-init           # topic'lerin partition / replika dağılımı
docker compose exec postgres psql -U toxic -d toxic -c "SELECT * FROM predictions ORDER BY processed_at DESC LIMIT 5;"
docker compose down -v                   # her şeyi durdur ve verileri sil
```

Ayarlar `.env` dosyasıyla değiştirilebilir (örnek: [.env.example](.env.example)): `RATE` (mesaj/sn),
`TRIGGER_SECONDS`, `MAX_OFFSETS_PER_TRIGGER`. Sunumda sohbetin okunabilmesi için `RATE=1` önerilir.

## 9. Klasör yapısı

```
├── docker-compose.yml      # tüm servisler
├── training/               # Spark işleri: eda, split_data, pipeline, train, evaluate, ablation
├── streaming/              # stream_job.py: Kafka → MLlib → PostgreSQL + Kafka
├── producer/               # akış verisini Kafka'ya gönderen betik
├── dashboard/              # Streamlit paneli
├── live-ui/                # canlı yayın sayfası (FastAPI + statik HTML/JS)
├── db/init.sql             # predictions tablosu
├── spark/Dockerfile        # ortak Spark imajı
├── models/                 # eğitilmiş PipelineModel + model_meta.json
├── reports/                # eda.md, metrics.md, ablation.md, grafikler
└── docs/                   # Excalidraw diyagramları, Gantt, ekran görüntüleri
```
