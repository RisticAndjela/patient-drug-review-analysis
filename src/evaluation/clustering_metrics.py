import pandas as pd


def clustering_results_to_dataframe(results: list[dict], kind: str) -> pd.DataFrame:
    rows = []
    for item in results:
        row = {
            "kind": kind,
            "score": item["score"],
        }

        if "k" in item:
            row["clusters"] = item["k"]
        if "components" in item:
            row["clusters"] = item["components"]
            row["covariance_type"] = item["covariance_type"]

        rows.append(row)

    return pd.DataFrame(rows).sort_values("score", ascending=False)
