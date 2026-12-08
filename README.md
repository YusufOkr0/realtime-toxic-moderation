<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/banner-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/banner-light.png">
  <img src="docs/images/banner-dark.png" alt="Canlı Toksik Yorum Moderasyonu: Kafka, Spark Structured Streaming ve Spark MLlib ile canlı sohbette toksik mesajları silen sistem">
</picture>

<div align="center">

[![Kafka 4.3 KRaft](https://img.shields.io/badge/Kafka-4.3%20KRaft-231F20?style=for-the-badge&logo=apachekafka&logoColor=white)](#nasıl-çalışır)
[![Spark 4.3](https://img.shields.io/badge/Spark-4.3%20MLlib-E25A1C?style=for-the-badge&logo=apachespark&logoColor=white)](#model-ne-kadar-iyi)
[![Docker Compose](https://img.shields.io/badge/Docker-Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white)](#hızlı-başlangıç)
[![ROC-AUC 0.978](https://img.shields.io/badge/ROC--AUC-0.978-4FC9A8?style=for-the-badge)](#model-ne-kadar-iyi)

**Kafka, Spark Structured Streaming ve Spark MLlib ile uçtan uca gerçek zamanlı yorum moderasyonu.**<br>
Sohbete düşen her yorum Kafka'dan akar, Spark'ta eğitilmiş bir modelle toksik / temiz diye sınıflandırılır<br>
ve toksik olan yaklaşık 1,5 saniye içinde sohbetten silinir. Hepsi tek komutla, Docker Compose ile.

[**Proje raporu (PDF, İngilizce)**](docs/Project_Documentation.pdf) &nbsp;·&nbsp; [Hızlı başlangıç](#hızlı-başlangıç) &nbsp;·&nbsp; [Nasıl çalışır](#nasıl-çalışır) &nbsp;·&nbsp; [Sonuçlar](#model-ne-kadar-iyi) &nbsp;·&nbsp; [SSS](#sss)

</div>

<br>

## Bir bakışta

Canlı yayın sayfasında sohbet akar. Her mesaj önce "kontrol ediliyor" (…) olarak görünür; Spark'ın kararı
gelince temiz mesaja ✓ konur, toksik mesaj kısa bir titremeyle sohbetten kaldırılır. Alttaki kutudan yazılan
izleyici mesajı da aynı yoldan geçer.

<p align="center">
<img src="docs/images/live_ui.png" width="860" alt="AkışTV canlı yayın sayfası: izleyicinin temiz mesajı onaylandı, toksik mesajı 3 saniye içinde kaldırıldı">
</p>

## Canlı analiz paneli

Streamlit paneli 5 saniyede bir PostgreSQL'den okur: yorum hızı, toksik oranı, Kafka → tahmin gecikmesi,
zaman serisi ve producer'ın taşıdığı gerçek etiketle **canlı doğruluk** (F1, precision, recall).

<p align="center">
<img src="docs/images/dashboard.png" width="760" alt="Streamlit paneli: yorum/dakika, toksik oranı, ortanca gecikme, zaman serisi, canlı F1 ve son işaretlenen yorumlar">
</p>

## Model ne kadar iyi?

Model, eğitimde hiç görülmemiş **23.936 yorumluk test kümesinde** ölçüldü.

| ROC-AUC | PR-AUC | F1 (toksik) | Precision | Recall | Accuracy |
| :-: | :-: | :-: | :-: | :-: | :-: |
| **0,978** | **0,895** | **0,802** | 0,821 | 0,784 | 0,961 |

2.434 toksik yorumun 1.907'si yakalandı; 21.502 temiz yorumdan 417'si yanlışlıkla işaretlendi.
Her yoruma "temiz" diyen bir model de %89,8 accuracy alırdı; bu yüzden asıl ölçüt F1 ve PR-AUC.

<p align="center">
<img src="docs/images/report/roc_pr_en.png" width="760" alt="Test kümesinde ROC eğrisi (AUC 0,978) ve precision-recall eğrisi (AUC 0,895)">
</p>

İlk model PR-AUC 0,64'teydi. Pipeline'ın her adımı tek tek denenerek (ablasyon) 0,885'e çıkarıldı. En büyük kazanç
yeni bir algoritmadan değil, Spark LogisticRegression'ın varsayılan `standardization` ayarını kapatmaktan geldi.

<details>
<summary><b>Ablasyon tablosu ve pipeline ayrıntıları</b></summary>
<br>

| Adım (birikimli) | Doğr. PR-AUC | F1 | Karar |
| --- | --: | --: | --- |
| İlk model: kelime + bigram TF-IDF, varsayılan ayarlar, sınıf ağırlıklı | 0,637 | 0,63 | başlangıç |
| `standardization=False` | 0,747 | 0,71 | tutuldu |
| Temizlik düzeltmesi + L2 Normalizer + bigram yok | 0,836 | 0,76 | tutuldu |
| Sınıf ağırlığı yok (yalnızca eşik ayarı) | 0,872 | 0,79 | tutuldu |
| Binary TF (kelime var / yok) | 0,872 | 0,79 | tutuldu |
| **+ harf 4-gram** | **0,885** | **0,80** | **final** |
| + kelime bigram (geri) | 0,885 | 0,80 | alınmadı |

**Final pipeline** (tek bir Spark MLlib `Pipeline`, [training/pipeline.py](training/pipeline.py)):

1. `SQLTransformer`: küçük harf, URL → `urltoken`, IP → `iptoken`, `caps_ratio` (büyük harf oranı)
2. Kelime TF-IDF: `RegexTokenizer` → `CountVectorizer` (binary) → `IDF` → `Normalizer`
3. Harf 4-gram TF-IDF: `RegexTokenizer` → `NGram(4)` → `HashingTF` → `IDF` → `Normalizer`
4. `VectorAssembler` (103.929 özellik) → `LogisticRegression` (`standardization=False`, karar eşiği 0,28)

Temizlik de pipeline'ın içinde olduğu için eğitim verisi ve canlı mesajlar birebir aynı işlemden geçer.
Ayrıntılar: [reports/ablation.md](reports/ablation.md) · [reports/metrics.md](reports/metrics.md) · [reports/eda.md](reports/eda.md)

</details>

## Nasıl çalışır

```mermaid
flowchart LR
    P["Producer<br/>JSON, RATE mesaj/sn"] --> R{{"Kafka<br/>comments.raw"}}
    R --> S["Spark Structured Streaming<br/>PipelineModel.transform"]
    S --> D[("PostgreSQL<br/>predictions")]
    D --> ST["Streamlit<br/>:8501"]
    S --> M{{"Kafka<br/>comments.moderation"}}
    R --> U["Canlı yayın sayfası<br/>FastAPI + WebSocket :8080"]
    M --> U
    U -. "izleyici mesajı" .-> R
```

- **Kafka 4.3, KRaft modu:** ZooKeeper yok; 3 düğümün her biri hem broker hem controller. Topic'ler 3 partition ve
  replication factor 2, yani bir düğüm düşse de sistem çalışır.
- **Spark Structured Streaming:** 1 saniyelik micro-batch'ler, checkpoint ile kaldığı yerden devam eder.
  Her batch `foreachBatch` ile hem PostgreSQL'e hem `comments.moderation` topic'ine yazılır.
- **Model çevrimdışı eğitilir:** Kaggle verisi Spark ile %70 eğitim / %15 test / %15 canlı akış olarak bölünür;
  akış parçası producer tarafından Kafka'ya satır satır gönderilir.

<details>
<summary><b>Bir yorumun yolculuğu (sequence diyagramı)</b></summary>
<br>

```mermaid
sequenceDiagram
    participant P as Producer
    participant R as Kafka raw
    participant S as Spark (MLlib)
    participant M as Kafka moderation
    participant U as Canlı yayın
    participant D as PostgreSQL
    P->>R: JSON yorum (key = comment_id)
    R-->>U: sohbette görünür ( … )
    R->>S: readStream, 1 sn'lik batch
    S->>S: temizlik → TF-IDF → LogisticRegression
    S->>D: tahmin satırı
    S->>M: {prediction, probability}
    M-->>U: toksik → silinir, temiz → ✓
```

Daha ayrıntılı, el çizimi görünümlü diyagramlar: [docs/architecture.excalidraw](docs/architecture.excalidraw),
[docs/flow.excalidraw](docs/flow.excalidraw) ([excalidraw.com](https://excalidraw.com) ile açılır).

</details>

## Bileşenler

| Servis | Teknoloji | Görevi | Adres |
| --- | --- | --- | --- |
| `kafka-1..3` | Apache Kafka 4.3.2 (KRaft) | Mesaj kuyruğu, 3 düğümlü küme | – |
| `kafka-init` | Kafka CLI | İki topic'i oluşturur (3 partition, RF 2) | – |
| `producer` | Python, confluent-kafka | Akış verisini ayarlanabilir hızda gönderir | – |
| `spark-stream` | Spark 4.3 Structured Streaming + MLlib | Canlı tahmin, sonuçları yazar | [:4040](http://localhost:4040) Spark UI |
| `postgres` | PostgreSQL 17 | `predictions` tablosu | :5432 |
| `dashboard` | Streamlit 1.68 | Canlı analiz paneli | [:8501](http://localhost:8501) |
| `live-ui` | FastAPI + WebSocket | Canlı yayın ve sohbet demosu | [:8080](http://localhost:8080) |
| `trainer` | Spark 4.3 (tek seferlik) | EDA, veri bölme, eğitim, değerlendirme | – |

## Hızlı başlangıç

1. **Veriyi indir:** Kaggle'dan [Jigsaw Toxic Comment Classification](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge/data)
   `train.csv` dosyasını `data/raw/train.csv` olarak koy.
2. **Akış verisini hazırla:**
   ```bash
   docker compose --profile tools build trainer
   docker compose run --rm trainer python training/split_data.py
   ```
3. **Sistemi başlat:**
   ```bash
   docker compose up -d
   ```
4. **Aç:** canlı yayın → http://localhost:8080 · panel → http://localhost:8501 · Spark UI → http://localhost:4040

> [!NOTE]
> Eğitilmiş model depoda hazır gelir (`models/toxic_pipeline/`, 1,6 MB); yeniden eğitmek gerekmez.
> Kaggle verisi lisansı gereği depoda yer almaz.

**Gereksinim:** Docker Desktop, en az 6 GB RAM ayrılmış.

| Komut | Ne yapar |
| --- | --- |
| `docker compose run --rm trainer python training/eda.py` | Keşifsel analiz → `reports/eda.md` |
| `docker compose run --rm trainer python training/train.py` | Modeli eğitir (~10 dk) → `models/` |
| `docker compose run --rm trainer python training/evaluate.py` | Test metrikleri → `reports/metrics.md` |
| `docker compose run --rm trainer python training/ablation.py` | Adım adım deney (1–2 saat) → `reports/ablation.md` |
| `docker compose logs -f spark-stream` | Her micro-batch'in özeti |
| `docker compose down -v` | Her şeyi durdurur ve verileri siler |

<details>
<summary><b>Ayarlar</b></summary>
<br>

`.env.example` dosyasını `.env` olarak kopyalayıp değiştir, sonra `docker compose up -d`.

| Ayar | Varsayılan | Ne yapar |
| --- | --: | --- |
| `RATE` | 3 | Producer'ın saniyede gönderdiği yorum (sunumda 1 önerilir) |
| `LIMIT` | 0 | Kaç yorum gönderilsin (0 = hepsi) |
| `TRIGGER_SECONDS` | 1 | Spark micro-batch aralığı |
| `MAX_OFFSETS_PER_TRIGGER` | 500 | Bir batch'teki en fazla mesaj |
| `POSTGRES_DB / USER / PASSWORD` | toxic | Veritabanı bilgileri |

</details>

## SSS

<details>
<summary><b>Türkçe mesajları da siler mi?</b></summary>
<br>
Hayır. Model İngilizce Wikipedia yorumlarıyla eğitildi; Türkçe mesajları değerlendiremez. Canlı yayın sayfasında da bu not sabitlenmiş mesaj olarak yazar.
</details>

<details>
<summary><b>Neden 3 Kafka düğümü?</b></summary>
<br>
KRaft'ta controller'lar oylamayla (quorum) çalışır; 3 düğümle biri düşse bile kalan 2 çoğunluğu sağlar. Topic'ler replication factor 2 ile tutulduğu için veri de kaybolmaz.
</details>

<details>
<summary><b>Neden iki topic var?</b></summary>
<br>
<code>comments.raw</code> gelen yorumları taşır ve iki tüketicisi vardır: Spark ve canlı yayın sayfası. <code>comments.moderation</code> Spark'ın kararlarını sayfaya geri taşır; sayfa toksik mesajı bu sayede siler.
</details>

<details>
<summary><b>Model nerede eğitiliyor?</b></summary>
<br>
Spark MLlib ile, akışla aynı Spark imajında (<code>trainer</code> servisi). Başka yerde (ör. Colab) eğitilecekse Spark 4.3.x <code>PipelineModel</code> olmalı, ham <code>comment_text</code> almalı ve <code>probability</code> / <code>prediction</code> üretmeli.
</details>

<details>
<summary><b>Sohbet çok hızlı akıyor, okunmuyor.</b></summary>
<br>
<code>.env</code> içinde <code>RATE=1</code> yap. Temiz bir demo için önce <code>docker compose down -v</code>, sonra <code>docker compose up -d</code>.
</details>

<details>
<summary><b>Klasör yapısı</b></summary>
<br>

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
├── reports/                # eda, metrics, ablation raporları ve grafikler
└── docs/                   # proje raporu (PDF), diyagramlar, Gantt, ekran görüntüleri
```

</details>

## Proje

Sakarya Üniversitesi, Yazılım Mühendisliği · **Data Analytics** dönem projesi · Yusuf Okur.
Ayrıntılı dokümantasyon (veri seti, yöntemler, akış şemaları, zaman çizelgesi, bulgular):
[docs/Project_Documentation.pdf](docs/Project_Documentation.pdf).

Veri seti: Jigsaw / Conversation AI, *Toxic Comment Classification Challenge* (Kaggle).
