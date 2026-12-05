import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.voting import TemporalVoting, iou


class VotingTests(unittest.TestCase):
    def test_iou(self):
        self.assertAlmostEqual(iou((0, 0, 10, 10), (5, 0, 15, 10)), 1 / 3)
        self.assertEqual(iou((0, 0, 1, 1), (1, 1, 2, 2)), 0)
        self.assertEqual(iou((0, 0, 5, 5), (0, 0, 5, 5)), 1)

    def test_majority_and_expiration_on_empty_frames(self):
        box = (0, 0, 10, 10)
        voting = TemporalVoting(2)
        voting.update([(box, "Luna")])
        voting.update([(box, "Luna")])
        self.assertEqual(voting.update([((1, 0, 11, 10), "outra")])[0][1], "Luna")
        voting.update([])
        voting.update([])
        self.assertEqual(voting.update([(box, "outra")])[0][1], "outra")

    def test_strict_threshold_and_overlapping_detections(self):
        box = (0, 0, 10, 10)
        voting = TemporalVoting(2)
        for _ in range(2):
            voting.update([(box, "Luna")])
        exact_threshold = (0, 0, 7, 10)
        self.assertEqual(voting.update([(exact_threshold, "outra")])[0][1], "outra")
        voting = TemporalVoting(2)
        for _ in range(2):
            voting.update([(box, "Luna")])
        near = (1, 0, 11, 10)
        self.assertEqual(voting.update([(box, "outra"), (near, "Nina")]),
                         [(box, "Luna"), (near, "Nina")])


class StorageTests(unittest.TestCase):
    def test_dynamic_registration_and_knn(self):
        import numpy as np

        from config import EMBEDDING_SIZE, METRICS
        from src.classifier import CatClassifier
        from src.storage import VectorStorage

        luna, other = np.eye(2, EMBEDDING_SIZE, dtype=np.float32)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "vectors.npz"
            storage = VectorStorage(path)
            knn = CatClassifier()
            self.assertEqual(knn.fit(*storage.snapshot()[:2]).predict([luna]).tolist(), ["outra"])
            storage.add_embeddings("Luna", [luna] * 4, "test-model")
            storage.add_embeddings("outra", [other], "test-model")
            reloaded = VectorStorage(path)
            self.assertEqual(reloaded.list_cats(), ["Luna"])
            self.assertEqual(reloaded.get_stats()["proporcao_outra"], 0.2)
            for metric in METRICS:
                model = CatClassifier(metric=metric).fit(*reloaded.snapshot()[:2])
                self.assertEqual(model.predict([luna, other]).tolist(), ["Luna", "outra"])
            self.assertEqual(reloaded.remove_cat("Luna"), 4)
            self.assertEqual(reloaded.list_cats(), [])
            self.assertEqual(reloaded.remove_cat("Luna"), 0)
            self.assertEqual(CatClassifier(5).fit(*reloaded.snapshot()[:2]).predict([luna])[0], "outra")

    def test_model_spaces_cannot_mix(self):
        import numpy as np

        from src.storage import VectorStorage

        with TemporaryDirectory() as directory:
            storage = VectorStorage(Path(directory) / "vectors.npz")
            storage.add_embeddings("Luna", np.ones((1, 2048)), "model-a")
            with self.assertRaises(ValueError):
                storage.add_embeddings("Nina", np.ones((1, 2048)), "model-b")
            self.assertEqual(storage.get_stats()["total"], 1)


class VideoTests(unittest.TestCase):
    def test_sampling_and_output_dimensions(self):
        import cv2
        import numpy as np

        from src.video_processor import process_video

        with TemporaryDirectory() as directory:
            for native, target, expected_frames in ((30, 20, 20), (10, 20, 10), (30, 15, 15), (30, 10, 10)):
                source = Path(directory) / f"input-{native}.avi"
                destination = Path(directory) / f"output-{native}-{target}.avi"
                writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), native, (80, 60))
                self.assertTrue(writer.isOpened())
                for index in range(native):
                    writer.write(np.full((60, 80, 3), index, np.uint8))
                writer.release()
                result = process_video(source, destination, target, lambda frame: frame)
                self.assertEqual(result["frames"], expected_frames)
                self.assertEqual(result["fps"], min(native, target))
                capture = cv2.VideoCapture(str(destination))
                try:
                    self.assertEqual(capture.get(cv2.CAP_PROP_FRAME_COUNT), expected_frames)
                    self.assertEqual(capture.get(cv2.CAP_PROP_FPS), min(native, target))
                    self.assertEqual(capture.read()[1].shape, (60, 80, 3))
                finally:
                    capture.release()


class EmbeddingTests(unittest.TestCase):
    def test_inception_embedding_and_layer_boundary(self):
        import numpy as np

        from src.embedder import CatEmbedder
        from src.train_cnn import build_classifier

        classifier, backbone = build_classifier(["Luna", "outra"], weights=None)
        embedder = CatEmbedder(model=backbone)
        cutoff = backbone.layers.index(backbone.get_layer("conv2d_45"))
        self.assertTrue(all(not layer.trainable for layer in backbone.layers[:cutoff + 1]))
        self.assertTrue(all(layer.trainable for layer in backbone.layers[cutoff + 1:]))
        self.assertEqual(classifier.output_shape, (None, 2))
        embeddings = embedder.embed([np.zeros((45, 80, 3), np.uint8)], augmentations=1)
        self.assertEqual(embeddings.shape, (2, 2048))
        self.assertTrue(np.isfinite(embeddings).all())


if __name__ == "__main__":
    unittest.main()
