import json
import logging
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from config import CNN_SIZE, OTHER
from src.embedder import augmentation, build_backbone
from src.images import class_paths, digest, read_reference


def build_classifier(classes, weights="imagenet"):
    from tensorflow import keras

    backbone = build_backbone(weights)
    # conv2d_45 and its predecessors are frozen in the Keras topological order.
    cutoff = backbone.layers.index(backbone.get_layer("conv2d_45"))
    for index, layer in enumerate(backbone.layers):
        layer.trainable = index > cutoff
    outputs = keras.layers.Dense(len(classes), activation="softmax", name="identidade")(backbone.output)
    classifier = keras.Model(backbone.input, outputs, name="cat_classifier")
    return classifier, backbone


def prepare_dataset(dataset, stage, detector, seed):
    import cv2

    rng = np.random.default_rng(seed)
    hashes = {}
    seen = {}
    for label, paths in class_paths(dataset).items():
        unique = []
        for path in paths:
            checksum = digest(path)
            if checksum in seen:
                if seen[checksum] != label:
                    raise ValueError(f"Imagem idêntica aparece em classes diferentes: {path}")
                continue
            seen[checksum] = label
            unique.append((path, checksum))
        if len(unique) <= 5:
            logging.warning("Classe %s descartada: %d imagens únicas.", label, len(unique))
            continue
        with TemporaryDirectory(dir=stage) as directory:
            accepted = []
            for path, checksum in unique:
                try:
                    crop = read_reference(path, detector)
                except (OSError, ValueError) as exc:
                    logging.warning("Imagem descartada: %s", exc)
                    continue
                destination = Path(directory) / f"{len(accepted)}.png"
                resized = cv2.resize(crop, (CNN_SIZE, CNN_SIZE))
                if not cv2.imwrite(str(destination), resized):
                    raise OSError(f"Falha ao gravar {destination}")
                accepted.append((destination, checksum))
            if len(accepted) <= 5:
                logging.warning("Classe %s descartada: %d imagens válidas.", label, len(accepted))
                continue
            validation_size = int(round(len(accepted) * 0.2))
            for index, item in enumerate(rng.permutation(len(accepted))):
                source, checksum = accepted[item]
                split = "validation" if index < validation_size else "train"
                target = stage / split / label
                target.mkdir(parents=True, exist_ok=True)
                shutil.move(source, target / source.name)
                hashes[checksum] = split
    labels = sorted(p.name for p in (stage / "train").iterdir()) if hashes else []
    if OTHER not in labels or len(labels) < 2:
        raise ValueError("O treino requer 'outra' e pelo menos um gato com mais de cinco imagens válidas por classe.")
    return labels, hashes


def train(dataset, output, detector=None, epochs=26, checkpoint_epoch=None, seed=42):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from tensorflow import keras
    from tensorflow.keras.applications.inception_v3 import preprocess_input
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    if epochs < 1 or checkpoint_epoch is not None and not 1 <= checkpoint_epoch <= epochs:
        raise ValueError("Informe épocas positivas e uma época de exportação dentro do treino.")
    output = Path(output)
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    if any(checkpoints.iterdir()) or (output / "training.json").exists():
        raise ValueError("Escolha um diretório de saída sem treino anterior.")
    with TemporaryDirectory(prefix="cat-training-") as directory:
        stage = Path(directory)
        labels, hashes = prepare_dataset(dataset, stage, detector, seed)
        keras.utils.set_random_seed(seed)
        classifier, backbone = build_classifier(labels)
        classifier.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-5),
            loss=keras.losses.CategoricalCrossentropy(), metrics=["accuracy"],
        )
        training_generator = augmentation()
        training_generator.preprocessing_function = preprocess_input
        validation_generator = ImageDataGenerator(preprocessing_function=preprocess_input)
        options = dict(target_size=(CNN_SIZE, CNN_SIZE), batch_size=32, classes=labels,
                       class_mode="categorical", seed=seed)
        training = training_generator.flow_from_directory(stage / "train", **options)
        validation = validation_generator.flow_from_directory(stage / "validation", shuffle=False, **options)
        history = classifier.fit(training, validation_data=validation, epochs=epochs, callbacks=[
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.1, patience=5),
            keras.callbacks.ModelCheckpoint(
                str(checkpoints / "epoch-{epoch:03d}.weights.h5"), save_weights_only=True,
            ),
        ]).history
    epoch = checkpoint_epoch or int(np.argmin(history["val_loss"])) + 1
    classifier.load_weights(checkpoints / f"epoch-{epoch:03d}.weights.h5")
    classifier.save(output / "classifier.keras")
    backbone.save(output / "embedder.keras")
    manifest = {"classes": labels, "exported_epoch": epoch, "history": history, "image_sha256": hashes}
    (output / "training.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    for key, title in (("accuracy", "Acurácia"), ("loss", "Entropia cruzada")):
        figure, axis = plt.subplots()
        axis.plot(range(1, epochs + 1), history[key], label="Treino")
        axis.plot(range(1, epochs + 1), history[f"val_{key}"], label="Validação")
        axis.set(xlabel="Época", ylabel=title)
        axis.legend()
        figure.tight_layout()
        figure.savefig(output / f"{key}.png")
        plt.close(figure)
    return {"output": str(output), "exported_epoch": epoch, "classes": labels}
