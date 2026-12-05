from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import OTHER
from src.images import read_image
from src.video_processor import process_video
from src.voting import TemporalVoting


def annotate(frame, detections):
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=max(12, min(frame.shape[:2]) // 35))
    for box, label in detections:
        x1, y1, x2, y2 = box
        color = "#fbd38d" if label == OTHER else "#68e4a5"
        draw.rectangle((x1, y1, x2 - 1, y2 - 1), outline=color, width=2)
        left, top, right, bottom = font.getbbox(label)
        x = max(0, min(x1, image.width - (right - left + 6)))
        y = max(0, y1 - (bottom - top + 6))
        draw.rectangle((x, y, x + right - left + 6, y + bottom - top + 6), fill=color)
        draw.text((x + 3 - left, y + 3 - top), label, font=font, fill="#15221c")
    return image


class RecognitionPipeline:
    def __init__(self, detector, embedder, storage, classifier):
        self.detector = detector
        self.embedder = embedder
        self.storage = storage
        self.classifier = classifier

    def _refresh(self):
        embeddings, labels, model_id = self.storage.snapshot()
        if len(labels) and self.embedder.model_id != model_id:
            raise ValueError("O extrator atual é incompatível com os embeddings cadastrados.")
        self.classifier.fit(embeddings, labels)

    def _predict(self, frame):
        detections = self.detector.detect(frame)
        if not detections:
            return []
        if self.classifier.model is None:
            return [(box, OTHER) for _, box in detections]
        embeddings = self.embedder.embed(crop for crop, _ in detections)
        return [(box, str(label)) for (_, box), label in zip(detections, self.classifier.predict(embeddings))]

    def predict_image(self, input_path, output_path):
        destination = Path(output_path)
        if Path(input_path).resolve() == destination.resolve():
            raise ValueError("A imagem de saída deve ter um caminho diferente do original.")
        self._refresh()
        frame = read_image(input_path)
        detections = self._predict(frame)
        destination.parent.mkdir(parents=True, exist_ok=True)
        annotate(frame, detections).save(destination)
        return {"output": str(destination), "width": frame.shape[1], "height": frame.shape[0],
                "detections": [{"bbox": list(box), "label": label} for box, label in detections]}

    def predict_video(self, input_path, output_path, fps=20, window=60):
        self._refresh()
        voting = TemporalVoting(window)

        def annotate_frame(frame):
            detections = voting.update(self._predict(frame))
            if not detections:
                return frame
            return cv2.cvtColor(np.asarray(annotate(frame, detections)), cv2.COLOR_RGB2BGR)

        return process_video(input_path, output_path, fps, annotate_frame)
