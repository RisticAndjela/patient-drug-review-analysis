from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack, csr_matrix

from config import TEXT_COLUMN, NUMERIC_COLUMNS


def build_clustering_features(df, max_features: int = 10000):
    """Build sparse features for K-Means/GMM clustering.

    For GMM, the caller should reduce dimensionality first because GMM does not
    scale well on very high-dimensional sparse TF-IDF matrices.
    """
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        min_df=3,
        stop_words="english",
        sublinear_tf=True,
    )

    text_features = vectorizer.fit_transform(df[TEXT_COLUMN])
    numeric = df[NUMERIC_COLUMNS].fillna(0)
    numeric_scaled = StandardScaler(with_mean=False).fit_transform(numeric)
    features = hstack([text_features, csr_matrix(numeric_scaled)])

    return features, vectorizer
