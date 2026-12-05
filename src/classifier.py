import math

import numpy as np
from sklearn.neighbors import KNeighborsClassifier

from config import METRICS, OTHER
from src.storage import vectors


class CatClassifier:
    def __init__(self, k=1, metric="cosine", max_distance=None):
        if k < 1 or metric not in METRICS:
            raise ValueError("K deve ser positivo e a métrica deve ser suportada.")
        if max_distance is not None and (not math.isfinite(max_distance) or max_distance < 0):
            raise ValueError("O limiar de distância deve ser finito e não negativo.")
        self.k = k
        self.metric = metric
        self.max_distance = max_distance
        self.model = None

    def fit(self, embeddings, labels):
        embeddings = vectors(embeddings)
        if len(embeddings) != len(labels):
            raise ValueError("Número de rótulos incompatível com os embeddings.")
        self.model = None
        if len(labels):
            self.model = KNeighborsClassifier(
                n_neighbors=min(self.k, len(labels)), metric=self.metric, algorithm="brute",
            ).fit(embeddings, labels)
        return self

    def predict(self, embeddings):
        embeddings = vectors(embeddings)
        if self.model is None or not len(embeddings):
            return np.full(len(embeddings), OTHER, dtype=object)
        labels = self.model.predict(embeddings).astype(object)
        if self.max_distance is not None:
            distances, _ = self.model.kneighbors(embeddings, n_neighbors=1)
            labels[distances[:, 0] > self.max_distance] = OTHER
        return labels
