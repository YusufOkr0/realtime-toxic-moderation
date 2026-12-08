"""Keşifsel veri analizi (Spark).

Ham veri setinin kalitesini kontrol eder, etiket dağılımını ve metin özelliklerini çıkarır.
Çıktılar: reports/eda.md ve reports/figures/*.png

    docker compose run --rm trainer python training/eda.py
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pyspark.sql import functions as F

from training.common import LABELS, REPORTS_DIR, TARGET, get_spark, read_raw

FIG_DIR = os.path.join(REPORTS_DIR, "figures")
CLEAN_COLOR, TOXIC_COLOR = "#257de0", "#f47230"
INK, INK_2 = "#191919", "#666666"


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in rows]
    return "\n".join(lines)


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=12)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#cccccc")
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.set_axisbelow(True)


def main():
    spark = get_spark("toxic-eda")
    df = read_raw(spark)

    # Metin özellikleri: yalnızca analiz için, veri değiştirilmez.
    text = F.col("comment_text")
    df = df.select(
        "*",
        F.length(text).alias("n_chars"),
        F.size(F.split(F.trim(text), r"\s+")).alias("n_words"),
        text.rlike("\n").cast("int").alias("has_newline"),
        text.rlike(r"https?://|www\.").cast("int").alias("has_url"),
        text.rlike(r"\b\d{1,3}(\.\d{1,3}){3}\b").cast("int").alias("has_ip"),
        (F.length(F.regexp_replace(text, "[^A-Z]", "")) / F.greatest(F.length(text), F.lit(1)) > 0.5)
        .cast("int").alias("mostly_caps"),
    ).cache()

    # 1) Veri kalitesi ---------------------------------------------------------
    q = df.agg(
        F.count("*").alias("rows"),
        *[F.sum(F.col(c).isNull().cast("int")).alias(f"null_{c}") for c in ["id", "comment_text", *LABELS]],
        F.sum((F.trim(text) == "").cast("int")).alias("empty_text"),
        (F.count("*") - F.countDistinct("id")).alias("dup_id"),
        (F.count("*") - F.countDistinct("comment_text")).alias("dup_text"),
    ).first().asDict()
    n = q["rows"]

    # 2) Etiket dağılımı -------------------------------------------------------
    sums = df.agg(*[F.sum(c).alias(c) for c in [*LABELS, TARGET]]).first().asDict()
    hidden = df.filter((F.col("toxic") == 0) & (F.col(TARGET) == 1)).count()
    per_row = (
        df.filter(F.col(TARGET) == 1)
        .groupBy(sum(F.col(c) for c in LABELS).alias("k")).count().orderBy("k").collect()
    )

    # 3) Sınıflara göre metin özellikleri ---------------------------------------
    by_class = {
        r[TARGET]: r.asDict()
        for r in df.groupBy(TARGET).agg(
            F.count("*").alias("count"),
            F.percentile_approx("n_chars", [0.5, 0.9, 0.99]).alias("chars_q"),
            F.percentile_approx("n_words", [0.5, 0.9]).alias("words_q"),
            *[F.avg(c).alias(c) for c in ["has_newline", "has_url", "has_ip", "mostly_caps"]],
        ).collect()
    }

    # Uzunluk histogramı: log10(karakter) ekseninde 0.05'lik kutular
    hist = (
        df.groupBy(TARGET, (F.floor(F.log10("n_chars") * 20) / 20).alias("bin")).count()
        .toPandas().sort_values("bin")
    )

    # ---------------------------------------------------------------- grafikler
    os.makedirs(FIG_DIR, exist_ok=True)

    # Şekil 1: etiket yaygınlığı
    names = sorted(LABELS, key=lambda c: sums[c]) + [TARGET]
    vals = [sums[c] / n * 100 for c in names]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bars = ax.barh(names, vals, height=0.6,
                   color=[CLEAN_COLOR] * len(LABELS) + [TOXIC_COLOR], edgecolor="white", linewidth=2)
    for b, v in zip(bars, vals):
        ax.text(b.get_width() + 0.2, b.get_y() + b.get_height() / 2, f"%{v:.2f}", va="center", fontsize=9, color=INK)
    ax.set_xlabel("Yorumların yüzdesi", color=INK_2, fontsize=9)
    ax.grid(axis="x", color="#eeeeee")
    style(ax, f"Etiket yaygınlığı (n = {n:,})  ·  turuncu: hedef etiket is_toxic")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "label_prevalence.png"), dpi=150)
    plt.close(fig)

    # Şekil 2: yorum uzunluğu dağılımı (her sınıf kendi içinde normalize)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for cls, color, name in [(0, CLEAN_COLOR, "Temiz"), (1, TOXIC_COLOR, "Toksik")]:
        h = hist[hist[TARGET] == cls]
        ax.step(10 ** h["bin"], h["count"] / h["count"].sum() * 100, where="post", color=color, linewidth=2,
                label=f"{name} (ortanca {by_class[cls]['chars_q'][0]} karakter)")
    ax.set_xscale("log")
    ax.set_xlabel("Yorum uzunluğu (karakter, log ölçek)", color=INK_2, fontsize=9)
    ax.set_ylabel("Sınıf içindeki yüzde", color=INK_2, fontsize=9)
    ax.grid(axis="y", color="#eeeeee")
    ax.legend(frameon=False, fontsize=9)
    style(ax, "Yorum uzunluğu dağılımı: toksik yorumlar daha kısa")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "length_distribution.png"), dpi=150)
    plt.close(fig)

    # Şekil 3: metin özellikleri
    feats = [("has_newline", "Satır sonu"), ("has_ip", "IP adresi"), ("has_url", "URL"), ("mostly_caps", "ÇOĞU BÜYÜK HARF")]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    w = 0.38
    for i, (cls, color, name) in enumerate([(0, CLEAN_COLOR, "Temiz"), (1, TOXIC_COLOR, "Toksik")]):
        xs = [j + (i - 0.5) * w for j in range(len(feats))]
        ys = [by_class[cls][f] * 100 for f, _ in feats]
        ax.bar(xs, ys, width=w, color=color, edgecolor="white", linewidth=2, label=name)
        for x, y in zip(xs, ys):
            ax.text(x, y + 1, f"%{y:.1f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(feats)), [lbl for _, lbl in feats])
    ax.set_ylabel("Yorumların yüzdesi", color=INK_2, fontsize=9)
    ax.grid(axis="y", color="#eeeeee")
    ax.legend(frameon=False, fontsize=9)
    style(ax, "Metin özellikleri: sınıfa göre görülme oranı")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "text_features.png"), dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------- rapor
    nulls = {k[5:]: v for k, v in q.items() if k.startswith("null_")}
    c0, c1 = by_class[0], by_class[1]
    report = f"""# Keşifsel Veri Analizi

Kaynak: Kaggle, *Jigsaw Toxic Comment Classification Challenge* (`train.csv`).
Wikipedia tartışma sayfası yorumları. Analiz Spark ile yapıldı (`training/eda.py`).

## Veri kalitesi

{md_table(["Kontrol", "Sonuç"], [
    ["Satır sayısı", f"{n:,}"],
    ["Eksik (null) değer", ", ".join(f"{k}: {v}" for k, v in nulls.items())],
    ["Boş yorum", q["empty_text"]],
    ["Tekrar eden id", q["dup_id"]],
    ["Tekrar eden yorum metni", q["dup_text"]],
])}

## Etiket dağılımı

{md_table(["Etiket", "Pozitif", "Oran"], [[c, f"{sums[c]:,}", f"%{sums[c] / n * 100:.2f}"] for c in [*LABELS, TARGET]])}

- Hedef etiket **`is_toxic`** = 6 etiketten herhangi biri 1 ise 1.
- `toxic = 0` olduğu halde başka bir etiketi 1 olan yorum sayısı: **{hidden}**. Yalnızca `toxic` sütunu
  hedef alınsaydı bu yorumlar temiz sayılırdı.
- Toksik yorumlarda aynı anda kaç etiket var: {", ".join(f"{r['k']} etiket: {r['count']:,}" for r in per_row)}.
- Veri dengesiz (yaklaşık 9'a 1). Bu yüzden modelde sınıf ağırlığı kullanılacak ve sonuçlar F1 ile PR-AUC ile de raporlanacak.

![Etiket yaygınlığı](figures/label_prevalence.png)

## Metin özellikleri

{md_table(["Özellik", "Temiz", "Toksik"], [
    ["Yorum sayısı", f"{c0['count']:,}", f"{c1['count']:,}"],
    ["Karakter (ortanca / p90 / p99)", " / ".join(map(str, c0["chars_q"])), " / ".join(map(str, c1["chars_q"]))],
    ["Kelime (ortanca / p90)", " / ".join(map(str, c0["words_q"])), " / ".join(map(str, c1["words_q"]))],
    ["Satır sonu içeren", f"%{c0['has_newline'] * 100:.1f}", f"%{c1['has_newline'] * 100:.1f}"],
    ["IP adresi içeren", f"%{c0['has_ip'] * 100:.1f}", f"%{c1['has_ip'] * 100:.1f}"],
    ["URL içeren", f"%{c0['has_url'] * 100:.1f}", f"%{c1['has_url'] * 100:.1f}"],
    ["Çoğu büyük harf (> %50)", f"%{c0['mostly_caps'] * 100:.1f}", f"%{c1['mostly_caps'] * 100:.1f}"],
])}

![Uzunluk dağılımı](figures/length_distribution.png)

![Metin özellikleri](figures/text_features.png)

## Ön işlemeye etkisi

Temizlik adımları ayrı bir betikte değil, **Spark MLlib Pipeline'ın ilk aşamasında** yapılır. Böylece
eğitim verisi ve canlı akıştan gelen yorumlar birebir aynı işlemden geçer:

- satır sonları boşluğa çevrilir,
- URL'ler ve IP adresleri tek bir simgeye çevrilir (Wikipedia'da IP adresi anonim kullanıcı imzasıdır, anlam taşımaz),
- metin küçük harfe çevrilir ve kelimelere ayrılır.
"""
    with open(os.path.join(REPORTS_DIR, "eda.md"), "w", encoding="utf-8") as f:
        f.write(report)
    print(report)
    spark.stop()


if __name__ == "__main__":
    main()
