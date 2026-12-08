-- Spark Structured Streaming her micro-batch'te tahminleri bu tabloya ekler.
-- Streamlit dashboard bu tablodan okur.
CREATE TABLE IF NOT EXISTS predictions (
    comment_id   TEXT             NOT NULL,
    source       TEXT             NOT NULL,  -- 'dataset' (producer) | 'user' (canlı yayından yazılan)
    event_time   TIMESTAMPTZ      NOT NULL,  -- yorumun gönderildiği an
    processed_at TIMESTAMPTZ      NOT NULL,  -- Spark'ın tahmini ürettiği an
    text_preview TEXT             NOT NULL,  -- yorumun ilk 280 karakteri
    probability  DOUBLE PRECISION NOT NULL,  -- toksik olma olasılığı
    prediction   SMALLINT         NOT NULL,  -- 1 = toksik, 0 = temiz
    true_label   SMALLINT,                   -- veri setinden gelen gerçek etiket (kullanıcı mesajında NULL)
    batch_id     BIGINT           NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_predictions_processed_at ON predictions (processed_at);
