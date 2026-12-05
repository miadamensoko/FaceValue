"""Audit ArcFace verification errors by group on age-filtered Racial Faces in the Wild (RFW)."""

import argparse
import csv
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

GROUPS = ("African", "Asian", "Caucasian", "Indian")
# Where InsightFace saves the buffalo_l ArcFace model on first use; --model can point elsewhere.
MODEL_PATH = Path.home() / ".insightface" / "models" / "buffalo_l" / "w600k_r50.onnx"
MINIMUM_AGE_CATEGORY = 1  # Sarridis et al.'s automated estimates; category 0 is the youngest
BATCH_SIZE = 32
THRESHOLDS = [0.30, 0.40, 0.50, 0.60]
REVIEW_COUNT = 100


@dataclass(frozen=True)
class AgeRow:
    path: str
    identity: str
    age_category: int


@dataclass(frozen=True)
class PairRow:
    group: str
    fold: int
    pair_type: str  # "genuine" (same person) or "impostor" (different people)
    left: str
    right: str


def normalise_rel_path(value: str) -> str:
    path = value.strip().replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path


def load_age_rows(age_csv: Path) -> list[AgeRow]:
    rows = []
    with age_csv.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = {"Path", "id", "Age Category"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Age CSV is missing columns: {sorted(missing)}")
        for raw in reader:
            try:
                category = int(raw["Age Category"])
            except ValueError:
                raise ValueError(f"Age Category is not a whole number for {raw['Path']!r} in {age_csv}") from None
            rows.append(AgeRow(normalise_rel_path(raw["Path"]), normalise_rel_path(raw["id"]), category))
    if len({row.path for row in rows}) != len(rows):
        raise ValueError(f"{age_csv} lists the same image more than once.")
    return rows


def image_rel(group: str, identity: str, index: str) -> str:
    return f"{group}/{identity}/{identity}_{int(index):04d}.jpg"


def load_pairs(pairs_root: Path) -> list[PairRow]:
    pairs = []
    for group in GROUPS:
        source = pairs_root / group / f"{group}_pairs.txt"
        if not source.is_file():
            raise SystemExit(f"RFW pair file not found: {source}")
        lines = [line.split() for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
        # Each group should hold RFW's full protocol: 6,000 pairs in ten folds of 600.
        if len(lines) != 6000:
            raise ValueError(f"Expected 6,000 pairs in {source}, found {len(lines)}")
        for position, fields in enumerate(lines):
            fold = position // 600 + 1
            if len(fields) == 3:
                identity, a, b = fields
                pairs.append(PairRow(group, fold, "genuine", image_rel(group, identity, a), image_rel(group, identity, b)))
            elif len(fields) == 4:
                id_a, a, id_b, b = fields
                pairs.append(PairRow(group, fold, "impostor", image_rel(group, id_a, a), image_rel(group, id_b, b)))
            else:
                raise ValueError(f"Unrecognised pair line in {source}: {' '.join(fields)}")
    return pairs


def adult_rows(data_root: Path, age_rows: list[AgeRow]) -> tuple[list[AgeRow], list[str]]:
    # An image is retained only if it passes the age filter and actually exists in the dataset.
    kept, missing = [], []
    for row in age_rows:
        if row.age_category < MINIMUM_AGE_CATEGORY:
            continue
        if (data_root / row.path).is_file():
            kept.append(row)
        else:
            missing.append(row.path)
    return sorted(kept, key=lambda row: row.path), missing


def eligible_pairs(pairs: list[PairRow], kept_paths: set[str]) -> list[PairRow]:
    # A pair is only evaluated if both of its photographs passed the age filter.
    return [pair for pair in pairs if pair.left in kept_paths and pair.right in kept_paths]


def l2_normalise(features: np.ndarray) -> np.ndarray:
    # Unit-length embeddings make a dot product equal to cosine similarity.
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.maximum(norms, 1e-12)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def extract_embeddings(data_root: Path, rows: list[AgeRow], model_path: Path) -> np.ndarray:
    import cv2
    import insightface

    # RFW images are already aligned 112 x 112 crops, so I skip face detection,
    # which could fail or shift the crop, and use the recognition model directly.
    model = insightface.model_zoo.get_model(str(model_path), providers=["CPUExecutionProvider"])
    model.prepare(ctx_id=-1)

    embeddings = np.empty((len(rows), 512), dtype=np.float32)
    for start in range(0, len(rows), BATCH_SIZE):
        images = []
        for row in rows[start : start + BATCH_SIZE]:
            image = cv2.imread(str(data_root / row.path))
            if image is None:
                # Stop rather than skip, so no face silently drops out of the counts.
                raise RuntimeError(f"Could not read {data_root / row.path}")
            if image.shape[:2] != (112, 112):
                image = cv2.resize(image, (112, 112), interpolation=cv2.INTER_AREA)
            images.append(image)
        features = np.asarray(model.get_feat(images), dtype=np.float32)
        embeddings[start : start + len(images)] = l2_normalise(features)
        print(f"Embedded {start + len(images):,}/{len(rows):,}", end="\r", flush=True)
    print()
    return embeddings


def command_prepare(args) -> None:
    data_root = Path(args.data_root).expanduser().resolve()
    pairs_root = Path(args.pairs_root).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    model_path = Path(args.model).expanduser().resolve()
    if not model_path.is_file():
        raise SystemExit(f"ArcFace model not found at {model_path}. Use --model to give its location.")
    model_sha256 = file_sha256(model_path)

    retained, missing = adult_rows(data_root, load_age_rows(Path(args.age_csv)))
    if not retained:
        raise SystemExit(f"No images passed the age filter under {data_root}. Check --data-root.")
    paths = [row.path for row in retained]
    kept = eligible_pairs(load_pairs(pairs_root), set(paths))

    print(f"Retained images: {len(retained):,} from {len({row.identity for row in retained}):,} identities")
    if missing:
        print(f"Warning: {len(missing):,} images passed the age filter but are missing from the dataset "
              f"and were excluded (first: {missing[0]})")
    for group in GROUPS:
        genuine = sum(p.group == group and p.pair_type == "genuine" for p in kept)
        impostor = sum(p.group == group and p.pair_type == "impostor" for p in kept)
        print(f"  {group}: {genuine:,} genuine pairs, {impostor:,} impostor pairs")

    # Embedding every image takes hours on a laptop, so an earlier run is reused, but only if it
    # covers exactly the same images, with one 512-number embedding each, from the same model file.
    checkpoint = output / "embeddings.npz"
    reuse = False
    if checkpoint.is_file():
        with np.load(checkpoint) as saved:
            reuse = (
                "model_sha256" in saved
                and str(saved["model_sha256"]) == model_sha256
                and list(saved["paths"]) == paths
                and saved["embeddings"].shape == (len(paths), 512)
            )
        if not reuse:
            print("Saved embeddings don't match the current images or model, so they will be recomputed.")
    if reuse:
        print("Reusing saved embeddings.")
    else:
        embeddings = extract_embeddings(data_root, retained, model_path)
        np.savez_compressed(checkpoint, embeddings=embeddings, paths=np.array(paths), model_sha256=model_sha256)

    metadata = {
        "dataset": "RFW, age-filtered",
        "python": sys.version.split()[0],
        "data_root": str(data_root),
        "pairs_root": str(pairs_root),
        "age_rule": f"Automated Age Category >= {MINIMUM_AGE_CATEGORY} (Sarridis et al.); estimates, not verified ages",
        "retained_images": len(retained),
        "retained_identities": len({row.identity for row in retained}),
        "eligible_official_pairs": len(kept),
        "recognition_model": f"InsightFace buffalo_l, {model_path.name} (ArcFace ResNet-50, WebFace600K)",
        "model_sha256": model_sha256,
        "missing_images": len(missing),
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def score_pairs(pairs: list[PairRow], embeddings: np.ndarray, paths: list[str]) -> list[dict]:
    index = {path: i for i, path in enumerate(paths)}
    rows = []
    for pair in pairs:
        if pair.left in index and pair.right in index:
            score = float(np.dot(embeddings[index[pair.left]], embeddings[index[pair.right]]))
            rows.append({"group": pair.group, "fold": pair.fold, "pair_type": pair.pair_type,
                         "left": pair.left, "right": pair.right, "score": score})
    return rows


def metric_row(group: str, genuine: np.ndarray, impostor: np.ndarray, threshold: float) -> dict:
    # A pair counts as a match when its score is at or above the threshold.
    false_non_matches = int(np.sum(genuine < threshold))
    false_matches = int(np.sum(impostor >= threshold))
    total = len(genuine) + len(impostor)
    return {
        "threshold": threshold,
        "group": group,
        "genuine_n": len(genuine),
        "false_non_matches": false_non_matches,
        "fnmr": false_non_matches / len(genuine) if len(genuine) else float("nan"),
        "impostor_n": len(impostor),
        "false_matches": false_matches,
        "fmr": false_matches / len(impostor) if len(impostor) else float("nan"),
        "accuracy": (total - false_non_matches - false_matches) / total if total else float("nan"),
    }


def rates_by_group(scored: list[dict], threshold: float) -> list[dict]:
    results = []
    for group in (*GROUPS, "Overall"):
        rows = [r for r in scored if group == "Overall" or r["group"] == group]
        genuine = np.array([r["score"] for r in rows if r["pair_type"] == "genuine"])
        impostor = np.array([r["score"] for r in rows if r["pair_type"] == "impostor"])
        results.append(metric_row(group, genuine, impostor, threshold))
    return results


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        print(f"Nothing to write to {path.name}.")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def print_rates(results: list[dict]) -> None:
    for r in results:
        print(f"{r['threshold']:.2f}  {r['group']:<10}  FNMR {r['fnmr']:7.2%}  "
              f"FMR {r['fmr']:7.3%}  ({r['false_matches']} false matches)")


def command_evaluate(args) -> None:
    run_dir = Path(args.data).expanduser().resolve()
    if not (run_dir / "embeddings.npz").is_file() or not (run_dir / "metadata.json").is_file():
        raise SystemExit(f"No embeddings or metadata in {run_dir}. Run prepare first.")
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    with np.load(run_dir / "embeddings.npz") as saved:
        embeddings = saved["embeddings"].astype(np.float32)
        paths = [str(p) for p in saved["paths"]]
    pairs = load_pairs(Path(metadata["pairs_root"]))
    scored = score_pairs(pairs, embeddings, paths)
    if not scored:
        raise SystemExit("No official pairs matched the saved embeddings. Check pairs_root in metadata.json.")
    # Pairs are left out only when a photo was not retained (age filter or missing image), and
    # the number left must match what prepare counted; anything else means the inputs have changed.
    print(f"Scored {len(scored):,} of {len(pairs):,} official pairs; "
          f"{len(pairs) - len(scored):,} excluded because a photo was not retained.")
    if len(scored) != metadata["eligible_official_pairs"]:
        raise SystemExit(f"Scored {len(scored):,} pairs but prepare counted {metadata['eligible_official_pairs']:,}. "
                         "Run prepare again.")

    write_csv(run_dir / "official_pair_scores.csv", [
        {"group": r["group"], "fold": r["fold"], "pair_type": r["pair_type"],
         "left": r["left"], "right": r["right"], "cosine_similarity": f"{r['score']:.8f}"}
        for r in scored
    ])
    results = rates_by_group(scored, args.threshold)
    write_csv(run_dir / "verification_results.csv", results)
    print_rates(results)


def command_sweep(args) -> None:
    run_dir = Path(args.data).expanduser().resolve()
    scores_file = run_dir / "official_pair_scores.csv"
    if not scores_file.is_file():
        raise SystemExit(f"No pair scores in {run_dir}. Run evaluate first.")
    with scores_file.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = {"group", "fold", "pair_type", "left", "right", "cosine_similarity"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{scores_file.name} is missing columns: {sorted(missing)}")
        scored = [{**row, "score": float(row["cosine_similarity"])} for row in reader]
    if not scored:
        raise SystemExit(f"{scores_file.name} contains no pairs.")
    # A row with an unknown group or pair type would be counted in the overall figures but no group, so stop instead.
    for row in scored:
        if row["group"] not in GROUPS or row["pair_type"] not in ("genuine", "impostor"):
            raise ValueError(f"Unexpected group or pair type in {scores_file.name}: {row['group']}, {row['pair_type']}")

    results = []
    for threshold in THRESHOLDS:
        results += rates_by_group(scored, threshold)
    write_csv(run_dir / "threshold_sweep.csv", results)
    print_rates(results)

    # After finding mislabelled identities in BFW, I check the most extreme pairs by eye
    # before treating them as model errors.
    genuine = sorted((r for r in scored if r["pair_type"] == "genuine"), key=lambda r: r["score"])
    impostor = sorted((r for r in scored if r["pair_type"] == "impostor"), key=lambda r: r["score"], reverse=True)
    for filename, rows in (("hardest_genuine_pairs.csv", genuine), ("strongest_impostor_candidates.csv", impostor)):
        write_csv(run_dir / filename, [
            {"rank": rank, "group": r["group"], "fold": r["fold"], "pair_type": r["pair_type"], "left": r["left"],
             "right": r["right"], "cosine_similarity": r["cosine_similarity"]}
            for rank, r in enumerate(rows[:REVIEW_COUNT], start=1)
        ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare", help="filter RFW by age and extract ArcFace embeddings")
    prepare.add_argument("--data-root", required=True, help="RFW test/data folder")
    prepare.add_argument("--pairs-root", required=True, help="RFW test/txts folder")
    prepare.add_argument("--age-csv", required=True, help="Sarridis et al.'s rfw_gender_age_labels.csv")
    prepare.add_argument("--output", required=True)
    prepare.add_argument("--model", default=str(MODEL_PATH), help="ArcFace w600k_r50.onnx file")
    prepare.set_defaults(func=command_prepare)

    evaluate = commands.add_parser("evaluate", help="score the official pairs at one threshold")
    evaluate.add_argument("--data", required=True, help="folder written by prepare")
    evaluate.add_argument("--threshold", type=float, default=0.60)
    evaluate.set_defaults(func=command_evaluate)

    sweep = commands.add_parser("sweep", help="compare error rates across thresholds")
    sweep.add_argument("--data", required=True, help="folder written by prepare and evaluate")
    sweep.set_defaults(func=command_sweep)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
