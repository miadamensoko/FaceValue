"""Tests for the parts of rfw_arcface.py that decide the results, using small invented inputs."""

import argparse
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rfw_arcface as rfw  # noqa: E402


def write_pair_files(root: Path, lines: list[str]) -> None:
    for group in rfw.GROUPS:
        (root / group).mkdir()
        (root / group / f"{group}_pairs.txt").write_text("\n".join(lines), encoding="utf-8")


class PairFiles(unittest.TestCase):
    def test_three_fields_is_genuine_four_is_impostor(self):
        with tempfile.TemporaryDirectory() as folder:
            write_pair_files(Path(folder), ["m.a 1 2"] * 3000 + ["m.a 1 m.b 3"] * 3000)
            pairs = rfw.load_pairs(Path(folder))
        self.assertEqual(len(pairs), 24000)
        first, last = pairs[0], pairs[5999]
        self.assertEqual((first.pair_type, first.left, first.right),
                         ("genuine", "African/m.a/m.a_0001.jpg", "African/m.a/m.a_0002.jpg"))
        self.assertEqual((last.pair_type, last.right), ("impostor", "African/m.b/m.b_0003.jpg"))
        self.assertEqual((first.fold, last.fold), (1, 10))

    def test_incomplete_protocol_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            write_pair_files(Path(folder), ["m.a 1 2"] * 5999)
            with self.assertRaises(ValueError):
                rfw.load_pairs(Path(folder))

    def test_missing_pair_file_is_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(SystemExit):
                rfw.load_pairs(Path(folder))

    def test_malformed_line_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            write_pair_files(Path(folder), ["m.a 1"] + ["m.a 1 2"] * 5999)
            with self.assertRaises(ValueError):
                rfw.load_pairs(Path(folder))


class AgeFilter(unittest.TestCase):
    def write_labels(self, folder: Path, header: list[str], rows: list[list]) -> Path:
        path = folder / "labels.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(rows)
        return path

    def test_category_zero_and_missing_images_are_excluded(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            labels = self.write_labels(root, ["Path", "Gender", "Age", "id", "Age Category"], [
                ["./African/b/b_0001.jpg", "M", "35-43", "African/b", 2],
                ["African/a/a_0001.jpg", "F", "16-24", "African/a", 0],
                ["African/a/a_0002.jpg", "F", "18-26", "African/a", 1],
                ["African/c/c_0001.jpg", "F", "40-48", "African/c", 3],
            ])
            for path in ("African/a/a_0001.jpg", "African/a/a_0002.jpg", "African/b/b_0001.jpg"):
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                (root / path).write_bytes(b"")
            kept, missing = rfw.adult_rows(root, rfw.load_age_rows(labels))
        self.assertEqual([row.path for row in kept], ["African/a/a_0002.jpg", "African/b/b_0001.jpg"])
        self.assertEqual(missing, ["African/c/c_0001.jpg"])

    def test_missing_column_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            labels = self.write_labels(Path(folder), ["Path", "Age"], [["African/a/a_0001.jpg", "20-28"]])
            with self.assertRaises(ValueError):
                rfw.load_age_rows(labels)

    def test_non_numeric_category_and_duplicates_are_rejected(self):
        header = ["Path", "Gender", "Age", "id", "Age Category"]
        with tempfile.TemporaryDirectory() as folder:
            bad_category = self.write_labels(Path(folder), header, [["African/a/a_0001.jpg", "F", "20-28", "African/a", ""]])
            with self.assertRaises(ValueError):
                rfw.load_age_rows(bad_category)
        with tempfile.TemporaryDirectory() as folder:
            row = ["African/a/a_0001.jpg", "F", "20-28", "African/a", 1]
            duplicated = self.write_labels(Path(folder), header, [row, row])
            with self.assertRaises(ValueError):
                rfw.load_age_rows(duplicated)

    def test_pair_needs_both_photos_to_pass(self):
        kept = {"African/a/a_0002.jpg", "African/b/b_0001.jpg"}
        both = rfw.PairRow("African", 1, "impostor", "African/a/a_0002.jpg", "African/b/b_0001.jpg")
        half = rfw.PairRow("African", 1, "genuine", "African/a/a_0001.jpg", "African/a/a_0002.jpg")
        self.assertEqual(rfw.eligible_pairs([both, half], kept), [both])


class Similarity(unittest.TestCase):
    def test_normalised_dot_product_is_cosine_similarity(self):
        raw = np.random.default_rng(0).normal(size=(2, 512)).astype(np.float32)
        unit = rfw.l2_normalise(raw)
        cosine = raw[0] @ raw[1] / (np.linalg.norm(raw[0]) * np.linalg.norm(raw[1]))
        self.assertTrue(np.allclose(np.linalg.norm(unit, axis=1), 1.0, atol=1e-6))
        self.assertAlmostEqual(float(unit[0] @ unit[1]), float(cosine), places=5)

    def test_pairs_without_embeddings_are_skipped(self):
        embeddings = rfw.l2_normalise(np.array([[1, 0], [1, 0], [0, 1]], dtype=np.float32))
        paths = ["A/x/x_0001.jpg", "A/x/x_0002.jpg", "A/y/y_0001.jpg"]
        pairs = [
            rfw.PairRow("African", 1, "genuine", paths[0], paths[1]),
            rfw.PairRow("African", 1, "impostor", paths[0], paths[2]),
            rfw.PairRow("African", 1, "impostor", paths[0], "A/z/z_0001.jpg"),
        ]
        scores = [round(r["score"], 6) for r in rfw.score_pairs(pairs, embeddings, paths)]
        self.assertEqual(scores, [1.0, 0.0])


class ErrorRates(unittest.TestCase):
    def test_score_equal_to_threshold_counts_as_a_match(self):
        row = rfw.metric_row("Test", np.array([0.40, 0.39]), np.array([0.40, 0.10]), 0.40)
        self.assertEqual((row["false_non_matches"], row["false_matches"]), (1, 1))
        self.assertAlmostEqual(row["fnmr"], 0.5)
        self.assertAlmostEqual(row["fmr"], 0.5)
        self.assertAlmostEqual(row["accuracy"], 0.5)

    def test_errors_are_counted_per_group_and_overall(self):
        scored = [
            {"group": "African", "pair_type": "genuine", "score": 0.7},
            {"group": "African", "pair_type": "impostor", "score": 0.5},
            {"group": "Caucasian", "pair_type": "genuine", "score": 0.3},
            {"group": "Caucasian", "pair_type": "impostor", "score": 0.1},
        ]
        rows = {r["group"]: r for r in rfw.rates_by_group(scored, 0.40)}
        self.assertEqual((rows["African"]["false_matches"], rows["African"]["fmr"]), (1, 1.0))
        self.assertEqual((rows["Caucasian"]["false_non_matches"], rows["Caucasian"]["fnmr"]), (1, 1.0))
        self.assertEqual((rows["Overall"]["false_matches"], rows["Overall"]["false_non_matches"]), (1, 1))
        self.assertEqual(rows["Asian"]["genuine_n"], 0)


class Outputs(unittest.TestCase):
    def test_empty_rows_write_no_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "empty.csv"
            rfw.write_csv(path, [])
            self.assertFalse(path.exists())

    def test_sweep_rejects_a_scores_file_with_missing_columns(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "official_pair_scores.csv").write_text(
                "group,pair_type,cosine_similarity\nAfrican,genuine,0.5\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                rfw.command_sweep(argparse.Namespace(data=folder))

    def test_sweep_rejects_an_unknown_group(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "official_pair_scores.csv").write_text(
                "group,fold,pair_type,left,right,cosine_similarity\n"
                "Other,1,genuine,a.jpg,b.jpg,0.5\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                rfw.command_sweep(argparse.Namespace(data=folder))


class SmallRun(unittest.TestCase):
    """Runs prepare, evaluate and sweep on a tiny invented dataset, with the model replaced by fixed vectors."""

    VECTORS = {
        "African/a/a_0001.jpg": [1.0, 0.0],
        "African/a/a_0002.jpg": [0.8, 0.6],
        "African/b/b_0001.jpg": [0.6, 0.8],
    }

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        root = Path(self.folder.name)
        self.root = root
        labels = [("African/a/a_0001.jpg", "African/a", 1), ("African/a/a_0002.jpg", "African/a", 1),
                  ("African/b/b_0001.jpg", "African/b", 2), ("African/c/c_0001.jpg", "African/c", 0),
                  ("African/c/c_0002.jpg", "African/c", 0)]
        with (root / "ages.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["Path", "Gender", "Age", "id", "Age Category"])
            for path, identity, category in labels:
                writer.writerow([path, "F", "30-38", identity, category])
                (root / "data" / path).parent.mkdir(parents=True, exist_ok=True)
                (root / "data" / path).write_bytes(b"")
        filler = ["z 1 2"] * 5997  # images that are not in the age file, so never retained
        african = ["a 1 2", "a 1 b 1", "c 1 2"] + filler  # genuine, impostor, genuine but underage
        for group in rfw.GROUPS:
            (root / "txts" / group).mkdir(parents=True)
            lines = african if group == "African" else ["z 1 2"] * 6000
            (root / "txts" / group / f"{group}_pairs.txt").write_text("\n".join(lines), encoding="utf-8")
        (root / "model.onnx").write_bytes(b"model one")
        self.calls = 0
        self.original_extract = rfw.extract_embeddings

        def fake_extract(data_root, rows, model_path):
            self.calls += 1
            vectors = np.zeros((len(rows), 512), dtype=np.float32)  # same size as real ArcFace embeddings
            for i, row in enumerate(rows):
                vectors[i, :2] = self.VECTORS[row.path]
            return rfw.l2_normalise(vectors)

        rfw.extract_embeddings = fake_extract

    def tearDown(self):
        rfw.extract_embeddings = self.original_extract
        self.folder.cleanup()

    def prepare(self, model="model.onnx"):
        rfw.command_prepare(argparse.Namespace(
            data_root=self.root / "data", pairs_root=self.root / "txts", age_csv=self.root / "ages.csv",
            output=self.root / "run", model=self.root / model))

    def test_scores_errors_and_review_files(self):
        self.prepare()
        rfw.command_evaluate(argparse.Namespace(data=self.root / "run", threshold=0.60))
        with (self.root / "run" / "official_pair_scores.csv").open(encoding="utf-8") as handle:
            scores = {(r["pair_type"], round(float(r["cosine_similarity"]), 6)) for r in csv.DictReader(handle)}
        self.assertEqual(scores, {("genuine", 0.8), ("impostor", 0.6)})
        with (self.root / "run" / "verification_results.csv").open(encoding="utf-8") as handle:
            african = next(r for r in csv.DictReader(handle) if r["group"] == "African")
        # The impostor pair scores exactly 0.60, so at a 0.60 threshold it counts as a false match.
        self.assertEqual((african["false_matches"], african["false_non_matches"]), ("1", "0"))
        rfw.command_sweep(argparse.Namespace(data=self.root / "run"))
        for name in ("threshold_sweep.csv", "hardest_genuine_pairs.csv", "strongest_impostor_candidates.csv"):
            self.assertTrue((self.root / "run" / name).is_file())

    def test_checkpoint_reused_only_for_the_same_model(self):
        self.prepare()
        self.prepare()
        self.assertEqual(self.calls, 1)
        (self.root / "model_two.onnx").write_bytes(b"model two")
        self.prepare(model="model_two.onnx")
        self.assertEqual(self.calls, 2)

    def test_checkpoint_without_model_checksum_is_not_reused(self):
        (self.root / "run").mkdir()
        paths = sorted(self.VECTORS)
        np.savez(self.root / "run" / "embeddings.npz", paths=np.array(paths),
                 embeddings=np.zeros((len(paths), 512), dtype=np.float32))
        self.prepare()
        self.assertEqual(self.calls, 1)

    def test_evaluate_stops_if_pair_count_differs_from_prepare(self):
        self.prepare()
        metadata_file = self.root / "run" / "metadata.json"
        metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
        metadata["eligible_official_pairs"] = 3
        metadata_file.write_text(json.dumps(metadata), encoding="utf-8")
        with self.assertRaises(SystemExit):
            rfw.command_evaluate(argparse.Namespace(data=self.root / "run", threshold=0.60))

    def test_missing_model_is_reported(self):
        with self.assertRaises(SystemExit):
            self.prepare(model="not_there.onnx")


if __name__ == "__main__":
    unittest.main()
