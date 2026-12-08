"""Canlı analiz paneli (Streamlit): Spark'ın PostgreSQL'e yazdığı tahminleri 5 saniyede bir okur.

    streamlit run app.py   ->  http://localhost:8501
"""
import os

import pandas as pd
import psycopg
import streamlit as st

PG = {
    "host": os.getenv("PG_HOST", "postgres"),
    "dbname": os.getenv("PG_DB", "toxic"),
    "user": os.getenv("PG_USER", "toxic"),
    "password": os.getenv("PG_PASSWORD", "toxic"),
}
DISPLAY_TZ = os.getenv("DISPLAY_TZ", "Europe/Istanbul")
CLEAN_COLOR, TOXIC_COLOR = "#257de0", "#f47230"


def query(sql: str, params=None) -> pd.DataFrame:
    with psycopg.connect(**PG) as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        return pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])


SUMMARY_SQL = """
SELECT
  (SELECT count(*) FROM predictions)                                            AS total,
  count(*)                                                                      AS n,
  coalesce(sum(prediction), 0)                                                  AS toxic,
  count(*) FILTER (WHERE processed_at > now() - interval '1 minute')            AS last_minute,
  percentile_cont(0.5) WITHIN GROUP (ORDER BY extract(epoch FROM processed_at - event_time))
    FILTER (WHERE processed_at > now() - interval '1 minute')                   AS latency_s,
  count(*) FILTER (WHERE source = 'dataset' AND prediction = 1 AND true_label = 1) AS tp,
  count(*) FILTER (WHERE source = 'dataset' AND prediction = 1 AND true_label = 0) AS fp,
  count(*) FILTER (WHERE source = 'dataset' AND prediction = 0 AND true_label = 1) AS fn,
  count(*) FILTER (WHERE source = 'dataset' AND prediction = 0 AND true_label = 0) AS tn
FROM predictions
WHERE processed_at > now() - make_interval(mins => %(minutes)s)
"""

SERIES_SQL = """
SELECT date_bin(make_interval(secs => %(bin)s), processed_at, TIMESTAMPTZ '2000-01-01') AS t,
       count(*) - sum(prediction) AS temiz,
       sum(prediction)            AS toksik
FROM predictions
WHERE processed_at > now() - make_interval(mins => %(minutes)s)
  -- henüz dolmamış son aralık grafikte yanlış bir düşüş gibi görünmesin
  AND processed_at < date_bin(make_interval(secs => %(bin)s), now(), TIMESTAMPTZ '2000-01-01')
GROUP BY 1 ORDER BY 1
"""

FLAGGED_SQL = """
SELECT processed_at, text_preview, probability, true_label, source
FROM predictions
WHERE prediction = 1
ORDER BY processed_at DESC
LIMIT 15
"""

st.set_page_config(page_title="Toksik Yorum Moderasyonu", layout="wide")
st.title("Canlı Toksik Yorum Moderasyonu")
st.caption("Kafka → Spark Structured Streaming (MLlib) → PostgreSQL · panel 5 saniyede bir yenilenir")

minutes = st.selectbox("Zaman aralığı", [5, 15, 60], index=1, format_func=lambda m: f"Son {m} dakika")


@st.fragment(run_every="5s")
def live_panel(minutes: int):
    s = query(SUMMARY_SQL, {"minutes": minutes}).iloc[0]
    if s["total"] == 0:
        st.info("Henüz tahmin yok. Producer ve Spark akışı çalışınca veriler burada görünecek.")
        return

    n, toxic = int(s["n"]), int(s["toxic"])
    c = st.columns(5)
    c[0].metric("Yorum / dakika", f"{int(s['last_minute']):,}")
    c[1].metric(f"İşlenen yorum (son {minutes} dk)", f"{n:,}")
    c[2].metric("Toksik bulunan", f"{toxic:,}")
    c[3].metric("Toksik oranı", f"%{toxic / n * 100:.1f}" if n else "–")
    c[4].metric("Ortanca gecikme", f"{s['latency_s']:.1f} sn" if pd.notna(s["latency_s"]) else "–",
                help="Yorumun Kafka'ya gönderilmesiyle Spark'ın tahmini üretmesi arasındaki süre (son 1 dakika)")

    left, right = st.columns([2, 1])

    with left:
        bin_s = minutes  # aralık ne olursa olsun yaklaşık 60 nokta
        series = query(SERIES_SQL, {"minutes": minutes, "bin": bin_s})
        st.subheader(f"Yorum akışı ({bin_s} saniyelik aralıklarla)")
        if not series.empty:
            series["t"] = pd.to_datetime(series["t"], utc=True).dt.tz_convert(DISPLAY_TZ).dt.tz_localize(None)
            st.line_chart(series.set_index("t")[["temiz", "toksik"]].astype(int),
                          color=[CLEAN_COLOR, TOXIC_COLOR], x_label="Saat", y_label="Yorum sayısı")

    with right:
        st.subheader("Canlı doğruluk")
        tp, fp, fn, tn = (int(s[k]) for k in ("tp", "fp", "fn", "tn"))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        a, b = st.columns(2)
        a.metric("F1", f"{f1:.2f}")
        b.metric("Accuracy", f"{(tp + tn) / max(tp + fp + fn + tn, 1):.2f}")
        a.metric("Precision", f"{precision:.2f}", help="Toksik denenlerin ne kadarı gerçekten toksik")
        b.metric("Recall", f"{recall:.2f}", help="Gerçek toksiklerin ne kadarı yakalandı")
        a.metric("Yakalanan toksik", f"{tp:,}")
        b.metric("Kaçırılan toksik", f"{fn:,}")
        st.caption("Producer'ın taşıdığı gerçek etiketle karşılaştırma. Canlı yayından yazılan mesajlar dahil değil.")

    st.subheader("Son işaretlenen yorumlar")
    flagged = query(FLAGGED_SQL)
    if flagged.empty:
        st.write("Henüz toksik bulunan yorum yok.")
        return
    flagged["Zaman"] = pd.to_datetime(flagged["processed_at"], utc=True).dt.tz_convert(DISPLAY_TZ).dt.strftime("%H:%M:%S")
    flagged["Gerçek etiket"] = flagged["true_label"].map({1: "toksik", 0: "temiz"}).fillna("— (kullanıcı)")
    st.dataframe(
        flagged[["Zaman", "text_preview", "probability", "Gerçek etiket"]],
        hide_index=True,
        width="stretch",
        column_config={
            "text_preview": st.column_config.TextColumn("Yorum", width="large"),
            "probability": st.column_config.ProgressColumn("Olasılık", min_value=0.0, max_value=1.0, format="%.2f"),
        },
    )


live_panel(minutes)
