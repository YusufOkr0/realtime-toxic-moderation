"""İngilizce rapor için grafikler -> docs/images/report/

- eda_en.png     : etiket yaygınlığı + metin özellikleri (sayılar reports/eda.md'den)
- roc_pr_en.png  : kayıtlı modelin test kümesindeki ROC ve PR eğrileri

    docker compose run --rm trainer python docs/report_figures.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pyspark.ml import PipelineModel
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array

from training.common import SPLITS_DIR, TARGET, get_spark
from training.evaluate import curves
from training.train import META_PATH, MODEL_DIR

OUT = "docs/images/report"
BLUE, ORANGE, INK, INK_2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#eeeeee"

# training/eda.py çıktısı (reports/eda.md)
LABELS = [("is_toxic (target)", 10.17), ("toxic", 9.58), ("obscene", 5.29), ("insult", 4.94),
          ("severe_toxic", 1.00), ("identity_hate", 0.88), ("threat", 0.30)]
FEATURES = [("Line break", 59.9, 53.4), ("IP address", 5.9, 8.5), ("URL", 3.4, 1.5), ("Mostly uppercase", 0.5, 8.7)]


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=10.5, color=INK, pad=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#cccccc")
    ax.tick_params(colors=INK_2, labelsize=8.5)
    ax.grid(color=GRID)
    ax.set_axisbelow(True)


def eda_figure():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.3), gridspec_kw={"width_ratios": [1, 1.1]})
    names, vals = zip(*LABELS)
    y = np.arange(len(names))
    a1.barh(y, vals, color=[ORANGE] + [BLUE] * (len(vals) - 1), height=0.6)
    a1.set_yticks(y, names)
    a1.invert_yaxis()
    for i, v in enumerate(vals):
        a1.text(v + 0.15, i, f"{v:.2f}%", va="center", fontsize=8, color=INK_2)
    a1.set_xlim(0, 12)
    a1.set_xlabel("Share of comments (%)", fontsize=8.5, color=INK_2)
    style(a1, "(a) Label prevalence (n = 159,571)")

    names, clean, toxic = zip(*FEATURES)
    x = np.arange(len(names))
    a2.bar(x - 0.19, clean, 0.38, color=BLUE, label="Clean")
    a2.bar(x + 0.19, toxic, 0.38, color=ORANGE, label="Toxic")
    for i, (c, t) in enumerate(zip(clean, toxic)):
        a2.text(i - 0.19, c + 1, f"{c}", ha="center", fontsize=7.5, color=INK_2)
        a2.text(i + 0.19, t + 1, f"{t}", ha="center", fontsize=7.5, color=INK_2)
    a2.set_xticks(x, names)
    a2.set_ylabel("Comments containing it (%)", fontsize=8.5, color=INK_2)
    a2.legend(frameon=False, fontsize=8.5)
    style(a2, "(b) Text characteristics by class")
    fig.tight_layout()
    fig.savefig(f"{OUT}/eda_en.png", dpi=200)
    plt.close(fig)


def roc_pr_figure():
    spark = get_spark("report-figures")
    threshold = json.load(open(META_PATH, encoding="utf-8"))["threshold"]
    model = PipelineModel.load(MODEL_DIR)
    pred = model.transform(spark.read.parquet(os.path.join(SPLITS_DIR, "test"))).select(
        TARGET, "rawPrediction", "prediction", vector_to_array("probability")[1].alias("p")
    ).cache()
    roc_auc = BinaryClassificationEvaluator(labelCol=TARGET, metricName="areaUnderROC").evaluate(pred)
    pr_auc = BinaryClassificationEvaluator(labelCol=TARGET, metricName="areaUnderPR").evaluate(pred)
    pdf = pred.select(TARGET, "prediction", "p").toPandas()
    spark.stop()

    y, p, yhat = pdf[TARGET].to_numpy(), pdf["p"].to_numpy(), pdf["prediction"].to_numpy()
    tp = np.sum((yhat == 1) & (y == 1))
    op_recall = tp / y.sum()
    op_precision = tp / max(yhat.sum(), 1)
    op_fpr = np.sum((yhat == 1) & (y == 0)) / np.sum(y == 0)
    fpr, tpr, rec, prec = curves(y, p)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    a1.plot(fpr, tpr, color=BLUE, linewidth=2)
    a1.plot([0, 1], [0, 1], color="#bbbbbb", linewidth=1, linestyle="--")
    a1.scatter([op_fpr], [op_recall], s=50, color=ORANGE, edgecolor="white", linewidth=1.5, zorder=3)
    a1.annotate(f"threshold {threshold}", (op_fpr, op_recall), xytext=(12, -14), textcoords="offset points", fontsize=8.5)
    a1.set_xlabel("False positive rate", fontsize=8.5, color=INK_2)
    a1.set_ylabel("True positive rate (recall)", fontsize=8.5, color=INK_2)
    style(a1, f"(a) ROC curve · AUC = {roc_auc:.3f}")
    a2.plot(rec, prec, color=BLUE, linewidth=2)
    a2.axhline(y.mean(), color="#bbbbbb", linewidth=1, linestyle="--")
    a2.text(0.02, y.mean() + 0.02, f"random classifier ({y.mean() * 100:.1f}%)", fontsize=7.5, color=INK_2)
    a2.scatter([op_recall], [op_precision], s=50, color=ORANGE, edgecolor="white", linewidth=1.5, zorder=3)
    a2.annotate(f"threshold {threshold}", (op_recall, op_precision), xytext=(-75, -16), textcoords="offset points", fontsize=8.5)
    a2.set_xlabel("Recall", fontsize=8.5, color=INK_2)
    a2.set_ylabel("Precision", fontsize=8.5, color=INK_2)
    a2.set_ylim(0, 1.02)
    style(a2, f"(b) Precision–recall curve · AUC = {pr_auc:.3f}")
    fig.tight_layout()
    fig.savefig(f"{OUT}/roc_pr_en.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    eda_figure()
    roc_pr_figure()
    print("ok")
