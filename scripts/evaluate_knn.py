import argparse
import csv
import json
import logging
from pathlib import Path

KS = (1, 3, 5)


def read_split(directory, detector, seen, *, test=False):
    import numpy as np

    from src.images import class_paths, digest, read_reference

    images, labels, count = [], [], 0
    for label, paths in class_paths(directory).items():
        for path in paths:
            checksum = digest(path)
            if checksum in seen:
                raise ValueError(f"Imagem duplicada ou compartilhada entre treino, referência e teste: {path}")
            seen.add(checksum)
            count += 1
            try:
                image = read_reference(path, detector)
            except (ValueError, OSError) as exc:
                if not test:
                    raise
                logging.warning("Imagem de teste contabilizada como erro: %s", exc)
                continue
            images.append(image)
            labels.append(label)
    return images, np.asarray(labels, dtype=str), count


def evaluate(model_dir, reference, test, output, detector=None):
    import numpy as np

    from config import METRICS, OTHER
    from src.classifier import CatClassifier
    from src.embedder import CatEmbedder
    from src.train_cnn import build_classifier

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model_dir, output = Path(model_dir), Path(output)
    metadata = json.loads((model_dir / "training.json").read_text(encoding="utf-8"))
    checkpoints = sorted(
        ((int(path.name.split(".")[0].split("-")[1]), path)
         for path in (model_dir / "checkpoints").glob("epoch-*.weights.h5")),
        key=lambda item: item[0],
    )
    if not checkpoints:
        raise ValueError("Nenhum checkpoint por época encontrado.")
    seen = set(metadata["image_sha256"])
    refs, ref_labels, _ = read_split(reference, detector, seen)
    queries, query_labels, attempted = read_split(test, detector, seen, test=True)
    if len(refs) < max(KS) or OTHER not in ref_labels or len(set(ref_labels)) < 2 or attempted == 0:
        raise ValueError("Forneça pelo menos cinco referências de um gato conhecido e da classe 'outra' em conjunto, e imagens de teste.")
    query_labels = np.where(np.isin(query_labels, ref_labels), query_labels, OTHER)
    classifier, backbone = build_classifier(metadata["classes"], weights=None)
    embedder = CatEmbedder(model=backbone)
    rows = []
    for epoch, path in checkpoints:
        classifier.load_weights(path)
        reference_vectors = embedder.embed(refs)
        query_vectors = embedder.embed(queries)
        for k in KS:
            for metric in METRICS:
                knn = CatClassifier(k, metric).fit(reference_vectors, ref_labels)
                correct = int(np.count_nonzero(knn.predict(query_vectors) == query_labels))
                rows.append({"epoch": epoch, "k": k, "metric": metric, "accuracy": correct / attempted,
                             "correct": correct, "attempted": attempted, "usable": len(queries)})
    output.mkdir(parents=True, exist_ok=True)
    with (output / "results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for k in KS:
        figure, axis = plt.subplots()
        for metric in METRICS:
            series = [row for row in rows if row["k"] == k and row["metric"] == metric]
            axis.plot([row["epoch"] for row in series], [row["accuracy"] for row in series],
                      marker=".", label=metric)
        axis.set(title=f"K = {k}", xlabel="Época", ylabel="Acurácia", ylim=(0, 1.02))
        axis.legend()
        figure.tight_layout()
        figure.savefig(output / f"accuracy-k{k}.png")
        plt.close(figure)
    return {"output": str(output), "best": max(rows, key=lambda row: row["accuracy"])}


def configure_arguments(parser):
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--crop-with-yolo", action="store_true")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--device")


def run(args):
    detector = None
    if args.crop_with_yolo:
        from src.detector import CatDetector

        detector = CatDetector(confidence=args.confidence, device=args.device)
    return evaluate(args.model_dir, args.reference, args.test, args.output, detector)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Avalia o KNN nos checkpoints da InceptionV3.")
    configure_arguments(parser)
    print(json.dumps(run(parser.parse_args()), ensure_ascii=False, indent=2))
