import hashlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def image_paths(inputs):
    paths = set()
    for item in map(Path, inputs):
        if item.is_dir():
            paths.update(p.resolve() for p in item.rglob("*")
                         if p.is_file() and p.suffix.lower() in EXTENSIONS)
        elif item.is_file():
            paths.add(item.resolve())
        else:
            raise ValueError(f"Caminho de imagem inexistente: {item}")
    return sorted(paths)


def read_image(path):
    with Image.open(path) as image:
        rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def read_reference(path, detector):
    image = read_image(path)
    if detector is None:
        return image
    detections = detector.detect(image)
    if len(detections) != 1:
        raise ValueError(f"{path}: esperado exatamente um gato, encontrados {len(detections)}.")
    return detections[0][0]


def class_paths(directory):
    return {folder.name: image_paths([folder]) for folder in sorted(Path(directory).iterdir())
            if folder.is_dir() and not folder.name.startswith(".")}


def digest(path):
    sha = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()
