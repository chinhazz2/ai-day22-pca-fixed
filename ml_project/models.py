from sklearn.decomposition import PCA
from sklearn.feature_selection import (
    SelectKBest,
    VarianceThreshold,
    f_classif
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def build_models(k=20):
    return {
        "baseline": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=3000)
        ),

        f"pca{k}": make_pipeline(
            StandardScaler(),
            PCA(n_components=k, random_state=42),
            LogisticRegression(max_iter=3000)
        ),

        f"selectkbest{k}": make_pipeline(
            VarianceThreshold(),
            SelectKBest(score_func=f_classif, k=k),
            StandardScaler(),
            LogisticRegression(max_iter=3000)
        )
    }
