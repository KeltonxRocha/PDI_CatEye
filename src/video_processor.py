import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2


def sampled_frames(capture, native_fps, target_fps):
    """Seleciona o primeiro frame disponível em cada instante de amostragem."""
    sample_number = 0
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            return
        if index * target_fps + 1e-9 >= sample_number * native_fps:
            yield frame
            sample_number += 1
        index += 1


def process_video(input_path, output_path, target_fps, annotate):
    if not math.isfinite(target_fps) or target_fps <= 0:
        raise ValueError("FPS alvo deve ser finito e positivo.")
    destination = Path(output_path)
    if Path(input_path).resolve() == destination.resolve():
        raise ValueError("O vídeo de saída deve ter um caminho diferente do original.")
    if destination.suffix.lower() not in {".mp4", ".avi"}:
        raise ValueError("Use .mp4 ou .avi para o vídeo anotado.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(input_path))
    writer = None
    frames = 0
    temporary = None
    try:
        if not capture.isOpened():
            raise ValueError(f"Não foi possível abrir o vídeo: {input_path}")
        native = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(native) or native <= 0:
            raise ValueError("O vídeo não informa um FPS nativo válido.")
        fps = min(target_fps, native)
        for frame in sampled_frames(capture, native, fps):
            if writer is None:
                height, width = frame.shape[:2]
                if width % 2 or height % 2:
                    raise ValueError("O codificador OpenCV exige resolução par para preservar todos os pixels.")
                codec = "mp4v" if destination.suffix.lower() == ".mp4" else "MJPG"
                with NamedTemporaryFile(dir=destination.parent, suffix=destination.suffix, delete=False) as stream:
                    temporary = Path(stream.name)
                writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*codec),
                                         fps, (width, height))
                if not writer.isOpened():
                    raise ValueError(f"Não foi possível gravar o vídeo: {destination}")
            writer.write(annotate(frame))
            frames += 1
        if not frames:
            raise ValueError("O vídeo não contém frames decodificáveis.")
        writer.release()
        writer = None
        os.replace(temporary, destination)
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return {"output": str(destination), "fps": fps, "frames": frames}
