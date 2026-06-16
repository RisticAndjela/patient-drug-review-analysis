from sklearn.decomposition import TruncatedSVD
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score

from config import RANDOM_STATE


def find_best_gmm(features, min_components: int = 2, max_components: int = 10, n_components_svd: int = 100):
    """Train GMM after dimensionality reduction with TruncatedSVD."""
    reducer = TruncatedSVD(n_components=n_components_svd, random_state=RANDOM_STATE)
    reduced_features = reducer.fit_transform(features)

    results = []
    for n in range(min_components, max_components + 1):
        for covariance_type in ["diag", "tied", "full"]:
            model = GaussianMixture(
                n_components=n,
                covariance_type=covariance_type,
                random_state=RANDOM_STATE,
                n_init=3,
                max_iter=200,
                reg_covar=1e-4,
            )
            labels = model.fit_predict(reduced_features)
            score = silhouette_score(reduced_features, labels)

            results.append(
                {
                    "components": n,
                    "covariance_type": covariance_type,
                    "score": score,
                    "model": model,
                    "labels": labels,
                    "reducer": reducer,
                }
            )

    return max(results, key=lambda item: item["score"]), results
