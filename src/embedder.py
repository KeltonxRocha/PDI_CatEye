import logging
from pathlib import Path

import cv2
import numpy as np

from config import CNN_SIZE, EMBEDDING_SIZE, MODEL_DIR
from src.images import digest


def build_backbone(weights="imagenet"):
    from tensorflow import keras

    keras.backend.clear_session()
    return keras.applications.InceptionV3(
        include_top=False, weights=weights, pooling="avg",
        input_shape=(CNN_SIZE, CNN_SIZE, 3),
    )


def rgb_input(crop):
    resized = cv2.resize(crop, (CNN_SIZE, CNN_SIZE))
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)


def augmentation():
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    return ImageDataGenerator(
        horizontal_flip=True, vertical_flip=True, rotation_range=30,
        width_shift_range=0.2, height_shift_range=0.2, shear_range=0.2,
        zoom_range=0.15, brightness_range=[0.8, 1.2],
    )


class CatEmbedder:
    def __init__(self, model_path=None, *, model=None):
        from tensorflow import keras

        if model is not None:
            self.model = model
            self.model_id = None
        else:
            path = Path(model_path) if model_path is not None else MODEL_DIR / "embedder.keras"
            if path.is_file():
                self.model = keras.models.load_model(path, compile=False)
                self.model_id = digest(path)
            elif model_path is None:
                logging.warning("Extrator fine-tuned ausente. Usando InceptionV3 ImageNet.")
                self.model = build_backbone()
                self.model_id = "inceptionv3-imagenet-avg-v1"
            else:
                raise FileNotFoundError(path)
        if self.model.output_shape != (None, EMBEDDING_SIZE):
            raise ValueError("O extrator deve retornar um vetor de 2048 posições por imagem.")

    def embed(self, crops, augmentations=0):
        from tensorflow.keras.applications.inception_v3 import preprocess_input

        if augmentations < 0:
            raise ValueError("O número de variações deve ser não negativo.")
        generator = augmentation() if augmentations else None
        images = []
        batches = []
        for crop in crops:
            rgb = rgb_input(crop)
            variants = (generator.random_transform(rgb.copy()) for _ in range(augmentations))
            for image in (rgb, *variants):
                images.append(image)
                if len(images) == 32:
                    batches.append(np.asarray(self.model(preprocess_input(np.stack(images)), training=False)))
                    images.clear()
        if images:
            batches.append(np.asarray(self.model(preprocess_input(np.stack(images)), training=False)))
        return np.concatenate(batches) if batches else np.empty((0, EMBEDDING_SIZE), np.float32)
