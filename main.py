import argparse
import json
import logging
import sys
from contextlib import redirect_stdout
from pathlib import Path

from config import DEFAULT_COSINE_MAX_DISTANCE, METRICS, MODEL_DIR, STORAGE_PATH


def detector_options(parser):
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--device", help="Dispositivo YOLO, por exemplo cpu ou 0.")


def storage_options(parser):
    parser.add_argument("--storage", type=Path, default=STORAGE_PATH)


def parser_for_cli():
    parser = argparse.ArgumentParser(description="Detecção e reconhecimento individual de gatos.")
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="Ajusta a InceptionV3.")
    train.add_argument("--dataset", type=Path, required=True)
    train.add_argument("--output", type=Path, default=MODEL_DIR)
    train.add_argument("--epochs", type=int, default=26)
    train.add_argument("--export-epoch", type=int)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--crop-with-yolo", action="store_true")
    detector_options(train)

    for command in ("add-cat", "add-other"):
        add = commands.add_parser(command)
        if command == "add-cat":
            add.add_argument("--name", required=True)
            add.add_argument("--augmentations", type=int, default=3)
        add.add_argument("--images", nargs="+", required=True)
        add.add_argument("--cropped", action="store_true")
        add.add_argument("--embedder", type=Path)
        storage_options(add)
        detector_options(add)

    remove = commands.add_parser("remove-cat")
    remove.add_argument("--name", required=True)
    storage_options(remove)
    storage_options(commands.add_parser("list-cats"))

    for command in ("predict-image", "predict-video"):
        predict = commands.add_parser(command)
        predict.add_argument("--input", type=Path, required=True)
        predict.add_argument("--output", type=Path, required=True)
        predict.add_argument("--embedder", type=Path)
        predict.add_argument("--k", type=int, default=1)
        predict.add_argument("--metric", choices=METRICS, default="cosine")
        distance = predict.add_mutually_exclusive_group()
        distance.add_argument("--max-distance", type=float, help="Limite para aceitar uma identidade. Padrão com cosseno: 0,24.")
        distance.add_argument("--no-distance-limit", action="store_true", help="Aceita o rótulo do KNN sem limite de distância.")
        storage_options(predict)
        detector_options(predict)
        if command == "predict-video":
            predict.add_argument("--fps", type=float, default=20)
            predict.add_argument("--voting-window", type=int, default=60)

    from scripts.evaluate_knn import configure_arguments

    configure_arguments(commands.add_parser("evaluate"))
    return parser


def run(args):
    if args.command == "evaluate":
        from scripts.evaluate_knn import run as evaluate

        return evaluate(args)

    from src.detector import CatDetector

    if args.command == "train":
        from src.train_cnn import train

        detector = CatDetector(confidence=args.confidence, device=args.device) if args.crop_with_yolo else None
        return train(args.dataset, args.output, detector, args.epochs, args.export_epoch, args.seed)

    from src.storage import VectorStorage

    storage = VectorStorage(args.storage)
    if args.command == "remove-cat":
        removed = storage.remove_cat(args.name)
        stats = storage.get_stats()
        storage.warn_ratio(stats)
        return {"removed": removed, "stats": stats}
    if args.command == "list-cats":
        stats = storage.get_stats()
        storage.warn_ratio(stats)
        return stats

    from src.embedder import CatEmbedder

    embedder = CatEmbedder(args.embedder)
    detector = None if getattr(args, "cropped", False) else CatDetector(
        confidence=args.confidence, device=args.device,
    )
    if args.command in {"add-cat", "add-other"}:
        storage = VectorStorage(args.storage, embedder, detector, getattr(args, "augmentations", 0))
        added = (storage.add_cat(args.name, args.images) if args.command == "add-cat"
                 else storage.add_other(args.images))
        return {"added": added, "stats": storage.get_stats()}

    from src.classifier import CatClassifier
    from src.pipeline import RecognitionPipeline

    max_distance = args.max_distance
    if max_distance is None and args.metric == "cosine" and not args.no_distance_limit:
        max_distance = DEFAULT_COSINE_MAX_DISTANCE
    pipeline = RecognitionPipeline(detector, embedder, storage, CatClassifier(args.k, args.metric, max_distance))
    if args.command == "predict-image":
        return pipeline.predict_image(args.input, args.output)
    return pipeline.predict_video(args.input, args.output, args.fps, args.voting_window)


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = parser_for_cli()
    try:
        args = parser.parse_args()
        with redirect_stdout(sys.stderr):
            result = run(args)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Erro: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
