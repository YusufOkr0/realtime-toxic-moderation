"""Proje zaman çizelgesi (Gantt şeması).

    docker compose run --rm trainer python docs/gantt.py       # Türkçe -> docs/images/gantt.png
    docker compose run --rm trainer python docs/gantt.py en    # İngilizce -> docs/images/report/gantt_en.png

Haftaları değiştirmek için TASKS listesini düzenleyip yeniden çalıştırın.
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# (Türkçe ad, İngilizce ad, başlangıç haftası, bitiş haftası)  — bitiş dahil
TASKS = [
    ("Senaryo ve veri seti seçimi", "Scenario and dataset selection", 3, 4),
    ("Kafka (KRaft) + Spark kurulumu, Docker Compose", "Kafka (KRaft) + Spark setup, Docker Compose", 4, 5),
    ("Keşifsel veri analizi ve veri bölme", "Exploratory data analysis and data split", 5, 6),
    ("Producer", "Kafka producer", 6, 6),
    ("Spark Structured Streaming tüketicisi", "Spark Structured Streaming consumer", 7, 8),
    ("Ön işleme ve özellikler (MLlib Pipeline)", "Pre-processing and features (MLlib Pipeline)", 8, 9),
    ("Model eğitimi, ablasyon, değerlendirme", "Model training, ablation, evaluation", 9, 11),
    ("Canlı dashboard + canlı yayın arayüzü", "Live dashboard + live stream UI", 10, 12),
    ("Uçtan uca entegrasyon ve test", "End-to-end integration and testing", 12, 13),
    ("Dokümantasyon", "Documentation", 12, 14),
    ("Sunum ve yükleme", "Presentation and submission", 14, 14),
]
MILESTONES = [(8, "Vize", "Midterm"), (11, "Quiz", "Quiz")]
FIRST, LAST = 3, 14
BLUE, ORANGE, INK, INK_2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#eeeeee"


def main(lang: str):
    en = lang == "en"
    names = [t[1] if en else t[0] for t in TASKS]
    fig, ax = plt.subplots(figsize=(11, 4.6) if en else (11, 5.2))
    for i, (*_, start, end) in enumerate(TASKS):
        ax.barh(i, end - start + 1, left=start - 0.5, height=0.55, color=BLUE)
    for week, tr, eng in MILESTONES:
        ax.axvline(week, color=ORANGE, linewidth=1.5, linestyle="--", zorder=0)
        ax.text(week, -0.95, eng if en else tr, color=ORANGE, ha="center", fontsize=9,
                bbox=dict(facecolor="white", edgecolor="none", pad=2))
    ax.set_yticks(range(len(TASKS)), names, fontsize=9.5, color=INK)
    prefix = "W" if en else "H"
    ax.set_xticks(range(FIRST, LAST + 1), [f"{prefix}{w}" for w in range(FIRST, LAST + 1)], fontsize=9, color=INK_2)
    ax.set_xlim(FIRST - 0.5, LAST + 0.5)
    ax.set_ylim(len(TASKS) - 0.4, -1.3)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    if not en:
        ax.set_title("Proje zaman çizelgesi (hafta)", loc="left", fontsize=12, color=INK, pad=12)
    fig.tight_layout()
    out = "docs/images/report/gantt_en.png" if en else "docs/images/gantt.png"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=200 if en else 150)
    print(out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tr")
