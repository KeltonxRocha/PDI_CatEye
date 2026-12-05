import cv2
import numpy as np

from config import CAT_CLASS, DETECTOR_SIZE


class CatDetector:
    def __init__(self, weights="yolov8n.pt", confidence=0.25, device=None):
        from ultralytics import YOLO

        if not 0 < confidence <= 1:
            raise ValueError("A confiança deve estar em (0, 1].")
        self.model = YOLO(str(weights))
        self.confidence = confidence
        self.device = device

    def detect(self, image):
        """Retorna pares (recorte BGR, caixa xyxy na resolução original)."""
        height, width = image.shape[:2]
        resized = cv2.resize(image, (DETECTOR_SIZE, DETECTOR_SIZE))
        result = self.model.predict(
            resized, imgsz=DETECTOR_SIZE, classes=[CAT_CLASS],
            conf=self.confidence, device=self.device, verbose=False,
        )[0]
        detections = []
        scale = np.array([width, height]) / DETECTOR_SIZE
        for box in result.boxes.xyxy.cpu().numpy().reshape(-1, 2, 2):
            start, end = box * scale
            x1, y1 = np.clip(np.floor(start), 0, [width, height]).astype(int)
            x2, y2 = np.clip(np.ceil(end), 0, [width, height]).astype(int)
            if x2 > x1 and y2 > y1:
                detections.append((image[y1:y2, x1:x2], tuple(map(int, (x1, y1, x2, y2)))))
        return detections
