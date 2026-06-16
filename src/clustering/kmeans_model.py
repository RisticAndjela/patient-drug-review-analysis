from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from config import RANDOM_STATE


def find_best_kmeans(features, min_k: int = 2, max_k: int = 10):
    """Train K-Means for several k values and choose the best by silhouette score."""
    results = []

    for k in range(min_k, max_k + 1):
        model = KMeans(
            n_clusters=k,
            n_init=20,
            max_iter=300,
            random_state=RANDOM_STATE,
        )
        labels = model.fit_predict(features)
        score = silhouette_score(features, labels)

        results.append(
            {
                "k": k,
                "score": score,
                "model": model,
                "labels": labels,
            }
        )

    return max(results, key=lambda item: item["score"]), results
