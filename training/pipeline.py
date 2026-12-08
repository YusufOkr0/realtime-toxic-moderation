"""Spark MLlib Pipeline tanımı: temizlik -> kelime ve harf 4-gram TF-IDF -> Logistic Regression.

Temizlik de pipeline'ın içinde olduğu için kaydedilen model, eğitimde ve canlı akışta
ham yorum metnine birebir aynı ön işlemeyi uygular.
Her adımın katkısı training/ablation.py ile ölçüldü (reports/ablation.md).
"""
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.feature import (
    IDF, CountVectorizer, HashingTF, NGram, Normalizer, RegexTokenizer, SQLTransformer, VectorAssembler,
)

from training.common import TARGET

# 1) Temizlik (girdi: ham comment_text)
#    - önce küçük harfe çevrilir (URL kalıbı büyük harfli adresleri de yakalasın diye)
#    - satır sonları boşluğa çevrilir
#    - URL ve IP adresleri tek bir simgeye çevrilir: adresin kendisi anlam taşımaz, sözlüğü şişirir;
#      ama "yorumda URL / IP var" bilgisi işe yarar (EDA), simge bunu korur
#    - caps_ratio: harflerin ne kadarı büyük harf. EDA'da en ayırt edici işaret buydu ve küçük harfe
#      çevirince kaybolduğu için ayrı bir sayısal özellik olarak tutulur. 5 harften kısa yorumlarda 0:
#      "OK", "NPOV" gibi kısaltmalar %100 büyük harf sayılmasın.
CLEAN_SQL = r"""
SELECT *,
  regexp_replace(
    regexp_replace(
      regexp_replace(lower(coalesce(comment_text, '')), '[\\r\\n]+', ' '),
      'https?://\\S+|www\\.\\S+', ' urltoken '),
    '\\b\\d{1,3}(\\.\\d{1,3}){3}\\b', ' iptoken ') AS clean_text,
  CASE WHEN length(regexp_replace(coalesce(comment_text, ''), '[^A-Za-z]', '')) >= 5
       THEN length(regexp_replace(comment_text, '[^A-Z]', ''))
            / length(regexp_replace(comment_text, '[^A-Za-z]', ''))
       ELSE 0.0 END AS caps_ratio
FROM __THIS__
"""


# 2) Harf 4-gram'ları için metnin ilk 800 karakteri (uzun spam yorumlar belleği şişirmesin).
CHAR_SQL = "SELECT *, substring(clean_text, 1, 800) AS char_text FROM __THIS__"


def feature_stages() -> list:
    """Ham metinden 'features' vektörünü üreten aşamalar.

    - Kelimeler: CountVectorizer(binary) + IDF. Stop-word'ler bilerek çıkarılmaz: "you" gibi kelimeler
      hakaretlerde ("you idiot") anlam taşır; çok sık geçen kelimelerin ağırlığını zaten IDF düşürür.
    - Harf 4-gram'ları: "idiot / idiotic", "fuuuck" gibi türevleri ve yazım oyunlarını yakalar.
      Sözlük yerine HashingTF kullanılır: fit gerektirmez, bellek sabittir.
    - Normalizer: her vektör uzunluğu 1 olacak şekilde ölçeklenir; uzun yorumlar baskın çıkmasın.
    """
    return [
        SQLTransformer(statement=CLEAN_SQL),
        RegexTokenizer(inputCol="clean_text", outputCol="tokens", pattern="[^a-z0-9]+"),
        CountVectorizer(inputCol="tokens", outputCol="word_tf", vocabSize=50_000, minDF=3, binary=True),
        IDF(inputCol="word_tf", outputCol="word_tfidf"),
        Normalizer(inputCol="word_tfidf", outputCol="word_vec", p=2.0),
        SQLTransformer(statement=CHAR_SQL),
        RegexTokenizer(inputCol="char_text", outputCol="chars", pattern=".", gaps=False),
        NGram(n=4, inputCol="chars", outputCol="char_ngrams"),
        HashingTF(inputCol="char_ngrams", outputCol="char_tf", numFeatures=1 << 16, binary=True),
        IDF(inputCol="char_tf", outputCol="char_tfidf", minDocFreq=5),
        Normalizer(inputCol="char_tfidf", outputCol="char_vec", p=2.0),
        VectorAssembler(inputCols=["word_vec", "char_vec", "caps_ratio"], outputCol="features"),
    ]


def classifier(reg_param: float) -> LogisticRegression:
    """Logistic Regression.

    standardization=False: varsayılan standardizasyon seyrek TF-IDF'te nadir kelimelerin cezasını
    küçültüp IDF'i etkisiz bırakıyordu (ablasyonda en büyük kazanç buradan geldi).
    Sınıf ağırlığı yok: karar eşiği zaten doğrulamada ayarlanıyor; ağırlıksız model gerçekçi olasılık verir.
    """
    return LogisticRegression(
        featuresCol="features", labelCol=TARGET, regParam=reg_param, elasticNetParam=0.0,
        maxIter=100, standardization=False,
    )
