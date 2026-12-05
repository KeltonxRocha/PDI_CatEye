import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from filelock import FileLock

from config import EMBEDDING_SIZE, OTHER, STORAGE_PATH
from src.images import image_paths, read_reference


def vectors(values):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != EMBEDDING_SIZE or not np.isfinite(values).all():
        raise ValueError("Esperada uma matriz de vetores finitos de 2048 posições.")
    return values


class VectorStorage:
    def __init__(self, path=STORAGE_PATH, embedder=None, detector=None, augmentations=3):
        self.path = Path(path)
        self.embedder = embedder
        self.detector = detector
        self.augmentations = augmentations
        self.lock = FileLock(str(self.path) + ".lock", timeout=30)

    def snapshot(self):
        try:
            with self.path.open("rb") as stream, np.load(stream, allow_pickle=False) as data:
                return vectors(data["embeddings"]), data["labels"], str(data["model_id"].item())
        except FileNotFoundError:
            return np.empty((0, EMBEDDING_SIZE), np.float32), np.array([], dtype=str), ""

    def _save(self, embeddings, labels, model_id):
        with NamedTemporaryFile(dir=self.path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                np.savez_compressed(stream, embeddings=embeddings, labels=labels, model_id=model_id)
                stream.flush()
                os.fsync(stream.fileno())
                stream.close()
                os.replace(temporary, self.path)
            finally:
                temporary.unlink(missing_ok=True)

    def add_embeddings(self, label, embeddings, model_id):
        embeddings = vectors(embeddings)
        if not len(embeddings) or not label.strip() or not model_id:
            raise ValueError("Informe uma classe, o identificador do extrator e embeddings.")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock:
            current, labels, current_model = self.snapshot()
            if len(labels) and current_model != model_id:
                raise ValueError("O Storage usa outro extrator. Use um novo Storage ou recadastre todas as referências.")
            labels = np.concatenate((labels, np.repeat(label, len(embeddings))))
            self._save(np.concatenate((current, embeddings)), labels, model_id)
        self.warn_ratio(self._stats(labels))
        return len(embeddings)

    def _add_images(self, label, paths, augmentations):
        if self.embedder is None:
            raise ValueError("Configure um extrator para cadastrar imagens.")
        paths = image_paths(paths)
        if not paths:
            raise ValueError("Nenhuma imagem encontrada para cadastro.")
        crops = (read_reference(path, self.detector) for path in paths)
        return self.add_embeddings(label, self.embedder.embed(crops, augmentations), self.embedder.model_id)

    def add_cat(self, name, image_paths):
        name = name.strip()
        if not name or name.casefold() == OTHER:
            raise ValueError("Informe um nome não vazio e diferente de 'outra'.")
        return self._add_images(name, image_paths, self.augmentations)

    def add_other(self, image_paths):
        return self._add_images(OTHER, image_paths, 0)

    def remove_cat(self, name):
        name = name.strip()
        if name.casefold() == OTHER:
            raise ValueError("A classe 'outra' é reservada.")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock:
            embeddings, labels, model_id = self.snapshot()
            keep = labels != name
            removed = int((~keep).sum())
            if removed:
                self._save(embeddings[keep], labels[keep], model_id)
        return removed

    @staticmethod
    def _stats(labels):
        names, counts = np.unique(labels, return_counts=True)
        classes = dict(zip(names.tolist(), counts.tolist()))
        other = classes.get(OTHER, 0)
        ratio = other / len(labels) if len(labels) else 0.0
        return {"classes": classes, "total": len(labels), "outra": other,
                "proporcao_outra": ratio, "proporcao_adequada": 0.15 <= ratio <= 0.25}

    @staticmethod
    def warn_ratio(stats):
        if not stats["proporcao_adequada"]:
            logging.warning("Classe 'outra': %.1f%% dos embeddings. Faixa recomendada: 15%% a 25%%.",
                            stats["proporcao_outra"] * 100)

    def list_cats(self):
        return [name for name in self.get_stats()["classes"] if name != OTHER]

    def get_stats(self):
        return self._stats(self.snapshot()[1])
