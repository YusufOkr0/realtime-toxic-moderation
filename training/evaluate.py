"""Kaydedilen modelin hold-out test kümesinde değerlendirilmesi (Spark).

Modeli diskten yükler (canlı akış da aynı şekilde yükleyecek) ve eğitimde hiç görülmemiş
test kümesi üzerinde metrikleri hesaplar.
Çıktılar: reports/metrics.md, reports/metrics.json, reports/figures/roc_pr_curves.png

    docker compose run --rm trainer python training/evaluate.py
"""
import json
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pyspark.ml import PipelineModel
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import CountVectorizerModel, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from training.common import LABELS, REPORTS_DIR, SPLITS_DIR, TARGET, get_spark
from training.train import META_PATH, MODEL_DIR

BLUE, ORANGE, INK, INK_2 = "#257de0", "#f47230", "#191919", "#666666"


def scores(y, pred):
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {
        "accuracy": round((tp + tn) / len(y), 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(2 * precision * recall / max(precision + recall, 1e-9), 4),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def curves(y, p):
    """ROC ve PR eğrisi noktaları (olasılığa göre azalan sırada eşik kaydırarak)."""
    order = np.argsort(-p)
    y = y[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    pos, neg = y.sum(), len(y) - y.sum()
    return fp / neg, tp / pos, tp / pos, tp / (tp + fp)  # fpr, tpr, recall, precision


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#cccccc")
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(color="#eeeeee")
    ax.set_axisbelow(True)


def main():
    spark = get_spark("toxic-evaluate")
    with open(META_PATH, encoding="utf-8") as f:
        meta = json.load(f)
    threshold = meta["threshold"]

    model = PipelineModel.load(MODEL_DIR)
    test = spark.read.parquet(os.path.join(SPLITS_DIR, "test"))

    t0 = time.time()
    pred = model.transform(test).select(
        "id", "comment_text", *LABELS, TARGET, "rawPrediction", "prediction",
        vector_to_array("probability")[1].alias("p"),
    ).cache()
    n = pred.count()
    rows_per_sec = n / (time.time() - t0)

    roc_auc = BinaryClassificationEvaluator(labelCol=TARGET, metricName="areaUnderROC").evaluate(pred)
    pr_auc = BinaryClassificationEvaluator(labelCol=TARGET, metricName="areaUnderPR").evaluate(pred)

    pdf = pred.select("comment_text", *LABELS, TARGET, "prediction", "p").toPandas()
    y, p = pdf[TARGET].to_numpy(), pdf["p"].to_numpy()

    tuned = scores(y, pdf["prediction"].to_numpy().astype(int))  # modele kaydedilmiş eşikle
    at_half = scores(y, (p >= 0.5).astype(int))
    baseline = scores(y, np.zeros_like(y))  # her yoruma "temiz" diyen model

    subtype_recall = {
        c: {"n": int(pdf[c].sum()), "recall": round(float(pdf.loc[pdf[c] == 1, "prediction"].mean()), 4)}
        for c in LABELS
    }

    # Modelin en çok "toksik" ve "temiz" yönünde ağırlık verdiği kelimeler. Vektörün başı kelime
    # sözlüğü; harf 4-gram'ları hash'lendiği için adları geri okunamaz, burada gösterilmez.
    vocab = next(s for s in model.stages if isinstance(s, CountVectorizerModel)).vocabulary
    coef = model.stages[-1].coefficients.toArray()
    word_coef = coef[: len(vocab)]
    top_toxic = [(vocab[i], round(float(word_coef[i]), 3)) for i in np.argsort(-word_coef)[:20]]
    top_clean = [(vocab[i], round(float(word_coef[i]), 3)) for i in np.argsort(word_coef)[:10]]
    has_caps = "caps_ratio" in next(s for s in model.stages if isinstance(s, VectorAssembler)).getInputCols()
    caps_line = (f"`caps_ratio` (büyük harf oranı) katsayısı {coef[-1]:.3f}; tüm özellikler arasında toksik "
                 f"yönünde {int(np.sum(coef > coef[-1])) + 1:,}. sırada." if has_caps else "")

    # ---------------------------------------------------------------- grafik
    fpr, tpr, rec, prec = curves(y, p)
    op = tuned
    op_fpr = op["confusion"]["fp"] / (op["confusion"]["fp"] + op["confusion"]["tn"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    a1.plot(fpr, tpr, color=BLUE, linewidth=2)
    a1.plot([0, 1], [0, 1], color="#bbbbbb", linewidth=1, linestyle="--")
    a1.scatter([op_fpr], [op["recall"]], s=60, color=ORANGE, edgecolor="white", linewidth=2, zorder=3)
    a1.annotate(f"eşik {threshold}", (op_fpr, op["recall"]), xytext=(12, -14), textcoords="offset points", fontsize=9, color=INK)
    a1.set_xlabel("Yanlış pozitif oranı", color=INK_2, fontsize=9)
    a1.set_ylabel("Doğru pozitif oranı (recall)", color=INK_2, fontsize=9)
    style(a1, f"ROC eğrisi · AUC = {roc_auc:.3f}")
    a2.plot(rec, prec, color=BLUE, linewidth=2)
    a2.axhline(y.mean(), color="#bbbbbb", linewidth=1, linestyle="--")
    a2.text(0.02, y.mean() + 0.02, f"rastgele tahmin (%{y.mean() * 100:.1f})", fontsize=8, color=INK_2)
    a2.scatter([op["recall"]], [op["precision"]], s=60, color=ORANGE, edgecolor="white", linewidth=2, zorder=3)
    a2.annotate(f"eşik {threshold}", (op["recall"], op["precision"]), xytext=(-60, -18), textcoords="offset points", fontsize=9, color=INK)
    a2.set_xlabel("Recall", color=INK_2, fontsize=9)
    a2.set_ylabel("Precision", color=INK_2, fontsize=9)
    a2.set_ylim(0, 1.02)
    style(a2, f"Precision-Recall eğrisi · AUC = {pr_auc:.3f}")
    fig.tight_layout()
    os.makedirs(os.path.join(REPORTS_DIR, "figures"), exist_ok=True)
    fig.savefig(os.path.join(REPORTS_DIR, "figures", "roc_pr_curves.png"), dpi=150)
    plt.close(fig)

    # ----------------------------------------------------------------- rapor
    metrics = {
        "test_rows": n, "test_positive": int(y.sum()),
        "roc_auc": round(roc_auc, 4), "pr_auc": round(pr_auc, 4),
        "threshold": threshold, "at_threshold": tuned, "at_0_5": at_half, "baseline_all_clean": baseline,
        "subtype_recall": subtype_recall, "inference_rows_per_sec": round(rows_per_sec),
    }
    with open(os.path.join(REPORTS_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    def row(name, s):
        return f"| {name} | {s['accuracy']:.4f} | {s['precision']:.4f} | {s['recall']:.4f} | {s['f1']:.4f} |"

    c = tuned["confusion"]
    samples = pdf[pdf["comment_text"].str.len() < 110].sample(8, random_state=7)
    sample_rows = "\n".join(
        f"| {t.replace(chr(10), ' ').replace('|', '/')} | {pp:.3f} | {int(pr)} | {int(yy)} |"
        for t, pp, pr, yy in zip(samples["comment_text"], samples["p"], samples["prediction"], samples[TARGET])
    )
    search = "\n".join(f"| {s['regParam']} | {s['val_pr_auc']:.4f} |" for s in meta["reg_param_search"])

    report = f"""# Model Değerlendirmesi (hold-out test kümesi)

Model: Spark MLlib Pipeline (temizlik → kelime TF-IDF + harf 4-gram TF-IDF (+ caps_ratio) → Logistic Regression),
Spark {meta['spark_version']}, `{MODEL_DIR}`. Test kümesi eğitimde ve parametre seçiminde hiç kullanılmadı.

Test kümesi: **{n:,} yorum**, bunların {int(y.sum()):,} tanesi toksik (%{y.mean() * 100:.2f}).

## Özet

| Metrik | Değer |
|---|---|
| ROC-AUC | **{roc_auc:.4f}** |
| PR-AUC | **{pr_auc:.4f}** |
| Accuracy | {tuned['accuracy']:.4f} |
| Precision | {tuned['precision']:.4f} |
| Recall | {tuned['recall']:.4f} |
| F1 (toksik sınıf) | **{tuned['f1']:.4f}** |

Karar eşiği: **{threshold}** (doğrulama kümesinde F1'i en yüksek yapan değer, modele kaydedildi).

## Karşılaştırma

| Model / eşik | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
{row("Her yoruma 'temiz' de (taban çizgisi)", baseline)}
{row("Bizim model, eşik 0.5", at_half)}
{row(f"Bizim model, eşik {threshold}", tuned)}

Taban çizgisi hiçbir toksik yorumu yakalamadığı halde %{baseline['accuracy'] * 100:.1f} accuracy alıyor. Bu yüzden
dengesiz veride accuracy tek başına yanıltıcıdır; asıl ölçüt F1 ve PR-AUC'dir.

## Karışıklık matrisi (eşik {threshold})

| | Tahmin: temiz | Tahmin: toksik |
|---|---|---|
| **Gerçek: temiz** | {c['tn']:,} | {c['fp']:,} |
| **Gerçek: toksik** | {c['fn']:,} | {c['tp']:,} |

![ROC ve PR eğrileri](figures/roc_pr_curves.png)

## Alt türlere göre yakalama oranı (recall)

| Alt tür | Testte | Yakalanan |
|---|---|---|
""" + "\n".join(f"| {k} | {v['n']:,} | %{v['recall'] * 100:.1f} |" for k, v in subtype_recall.items()) + f"""

## Modelin en çok ağırlık verdiği kelimeler

En çok **toksik** yönünde: {", ".join(f"`{w}`" for w, _ in top_toxic)}

En çok **temiz** yönünde: {", ".join(f"`{w}`" for w, _ in top_clean)}

{caps_line}

## Parametre seçimi (doğrulama kümesi)

| regParam | PR-AUC |
|---|---|
{search}

Seçilen: regParam = {meta['reg_param']}. Eğitim süresi: {meta['train_seconds']} sn. Özellik vektörü boyutu: {meta['n_features']:,}.

## Örnek tahminler

| Yorum | Olasılık | Tahmin | Gerçek |
|---|---|---|---|
{sample_rows}

Toplu tahmin hızı (test kümesi, yerel Spark): saniyede yaklaşık {rows_per_sec:,.0f} yorum.
"""
    with open(os.path.join(REPORTS_DIR, "metrics.md"), "w", encoding="utf-8") as f:
        f.write(report)
    print(report)
    print("top toxic:", top_toxic)
    spark.stop()


if __name__ == "__main__":
    main()
