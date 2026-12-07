"""
SafeWatch Human vs. Animal Detection — Candidate Model Validation Harness
Implements Section 7 integration criteria from SafeWatch_Model_Status_README.md:
  1. Evaluates false-positive animal detections on person-only hard-negative images.
  2. Evaluates true-positive animal detection rate on separate animal-containing images.
  3. Measures per-frame inference latency and records confidence/NMS thresholds & checkpoint info.
  4. Emits a structured JSON validation report with an explicit integration-gate verdict.

Usage:
  python scripts/validate_animal_model.py \
      --model app/models/dl/object_detection_yolox_2022nov.onnx \
      --negatives-dir Photos \
      --positives-dir path/to/animal_test_images \
      --conf 0.40 --nms 0.45 --max-fp-rate 0.05 --min-recall 0.80
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
import cv2

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import DATA_DIR, MODELS_DIR
from app.vision.optional_detectors import OptionalDetectorsManager

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _collect_images(directory: Path) -> list[Path]:
    if not directory or not directory.exists():
        return []
    return sorted(
        p for p in directory.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def evaluate_animal_model(
    model_path: Path,
    negatives_dir: Path | None = None,
    positives_dir: Path | None = None,
    conf_threshold: float = 0.40,
    nms_threshold: float = 0.45,
    input_size: tuple[int, int] = (640, 640),
    max_fp_rate: float = 0.05,
    min_recall: float = 0.80,
) -> dict:
    manager = OptionalDetectorsManager(
        model_path=model_path,
        conf_threshold=conf_threshold,
        nms_threshold=nms_threshold,
        input_size=input_size,
        auto_load=True,
    )
    if not manager.is_loaded:
        raise RuntimeError(f"Failed to load candidate model {model_path}: {manager.error_message}")

    latencies_ms: list[float] = []

    # 1. Hard-negative (person-only) evaluation
    neg_images = _collect_images(negatives_dir) if negatives_dir else []
    neg_fp_images = []
    for idx, img_path in enumerate(neg_images):
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        t0 = time.perf_counter()
        dets = manager.detect(
            frame,
            enable_animal=True,
            frame_count=idx * OptionalDetectorsManager.PROCESS_EVERY_N_FRAMES,
            confidence_threshold=conf_threshold,
            nms_threshold=nms_threshold,
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        if dets:
            neg_fp_images.append({
                "image": str(img_path),
                "false_detections": [
                    {"label": d["label"], "confidence": round(d["confidence"], 4)}
                    for d in dets
                ],
            })

    # 2. Positive (animal-containing) evaluation
    pos_images = _collect_images(positives_dir) if positives_dir else []
    pos_missed_images = []
    pos_detected = 0
    for idx, img_path in enumerate(pos_images):
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        t0 = time.perf_counter()
        dets = manager.detect(
            frame,
            enable_animal=True,
            frame_count=(len(neg_images) + idx) * OptionalDetectorsManager.PROCESS_EVERY_N_FRAMES,
            confidence_threshold=conf_threshold,
            nms_threshold=nms_threshold,
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        if dets:
            pos_detected += 1
        else:
            pos_missed_images.append(str(img_path))

    neg_total = len(neg_images)
    neg_fp_count = len(neg_fp_images)
    fp_rate = (neg_fp_count / neg_total) if neg_total > 0 else None

    pos_total = len(pos_images)
    recall = (pos_detected / pos_total) if pos_total > 0 else None

    avg_latency_ms = round(sum(latencies_ms) / len(latencies_ms), 2) if latencies_ms else 0.0

    # Integration gate requires BOTH negative and positive test sets to be evaluated and pass
    neg_passed = fp_rate is not None and fp_rate <= max_fp_rate
    pos_passed = recall is not None and recall >= min_recall
    cleared_for_integration = bool(neg_passed and pos_passed)

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_identity": {
            "path": str(model_path),
            "name": model_path.name,
            "input_size": list(input_size),
        },
        "thresholds": {
            "confidence_threshold": conf_threshold,
            "nms_threshold": nms_threshold,
            "max_allowed_fp_rate": max_fp_rate,
            "min_required_recall": min_recall,
        },
        "person_only_hard_negatives": {
            "total_images": neg_total,
            "false_positive_images": neg_fp_count,
            "false_positive_rate": round(fp_rate, 4) if fp_rate is not None else None,
            "passed": neg_passed,
            "failures": neg_fp_images,
        },
        "animal_positive_test_set": {
            "total_images": pos_total,
            "detected_images": pos_detected,
            "missed_images": len(pos_missed_images),
            "recall": round(recall, 4) if recall is not None else None,
            "passed": pos_passed,
            "missed_samples": pos_missed_images,
        },
        "runtime": {
            "frames_evaluated": len(latencies_ms),
            "avg_latency_ms": avg_latency_ms,
        },
        "integration_gate": {
            "cleared_for_integration": cleared_for_integration,
            "status": "CLEARED" if cleared_for_integration else "PENDING_VALIDATION",
        },
    }


def main():
    parser = argparse.ArgumentParser(description="SafeWatch Candidate Animal Model Validation Harness")
    parser.add_argument(
        "--model",
        type=Path,
        default=MODELS_DIR / "dl" / "object_detection_yolox_2022nov.onnx",
        help="Path to candidate ONNX model",
    )
    parser.add_argument("--negatives-dir", type=Path, default=None, help="Directory of person-only hard-negative images")
    parser.add_argument("--positives-dir", type=Path, default=None, help="Directory of animal-containing test images")
    parser.add_argument("--conf", type=float, default=0.40, help="Confidence threshold")
    parser.add_argument("--nms", type=float, default=0.45, help="NMS threshold")
    parser.add_argument("--input-size", type=int, default=640, help="Square model input size (default 640)")
    parser.add_argument("--max-fp-rate", type=float, default=0.05, help="Maximum allowed FP rate on person-only images")
    parser.add_argument("--min-recall", type=float, default=0.80, help="Minimum required recall on animal test images")
    parser.add_argument(
        "--output-report",
        type=Path,
        default=DATA_DIR / "animal_model_validation_report.json",
        help="Destination JSON validation report path",
    )
    args = parser.parse_args()

    report = evaluate_animal_model(
        model_path=args.model,
        negatives_dir=args.negatives_dir,
        positives_dir=args.positives_dir,
        conf_threshold=args.conf,
        nms_threshold=args.nms,
        input_size=(args.input_size, args.input_size),
        max_fp_rate=args.max_fp_rate,
        min_recall=args.min_recall,
    )

    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report["integration_gate"], indent=2))
    print(f"Full report written to {args.output_report}")


if __name__ == "__main__":
    main()
