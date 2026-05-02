from __future__ import annotations

from pathlib import Path
from uuid import uuid4
import sys

from flask import Flask, jsonify, render_template, request

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from src.config import settings
    from src.services import ImageClassificationService
else:
    from .config import settings
    from .services import ImageClassificationService


LABELS_FILE = Path(__file__).resolve().parent.parent / "labels.txt"
FALLBACK_LABELS = [
    "tiger",
    "sunflower",
    "laptop",
    "golden retriever",
    "airplane",
]


def load_default_labels() -> list[str]:
    if LABELS_FILE.exists():
        labels = [line.strip() for line in LABELS_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
        if labels:
            return labels
    return FALLBACK_LABELS


def parse_labels(raw_labels: str, default_labels: list[str]) -> list[str]:
    labels = [line.strip() for line in raw_labels.splitlines() if line.strip()]
    return labels or default_labels


def save_uploaded_image(uploaded) -> Path:
    suffix = Path(uploaded.filename).suffix or ".png"
    save_path = settings.upload_dir / f"{uuid4().hex}{suffix}"
    uploaded.save(save_path)
    return save_path


def create_app() -> Flask:
    app = Flask(
        __name__,
        template_folder=str(Path(__file__).resolve().parent.parent / "templates"),
        static_folder=str(Path(__file__).resolve().parent.parent / "static"),
    )

    service = ImageClassificationService()

    @app.get("/health")
    def health():
        return jsonify({"status": "ok", "system": "description-enhanced-image-classifier"})

    @app.get("/")
    def index():
        default_labels = load_default_labels()
        return render_template(
            "index.html",
            labels="\n".join(default_labels),
            baseline_predictions=None,
            enhanced_predictions=None,
            image_name=None,
            deepseek_status=None,
        )

    @app.post("/predict")
    def predict():
        default_labels = load_default_labels()
        uploaded = request.files.get("image")
        raw_labels = request.form.get("labels", "")

        if uploaded is None or uploaded.filename == "":
            return render_template(
                "index.html",
                labels=raw_labels or "\n".join(default_labels),
                baseline_predictions=[],
                enhanced_predictions=[],
                image_name=None,
                deepseek_status=None,
                error="请先上传一张图片。",
            )

        labels = parse_labels(raw_labels, default_labels)
        save_path = save_uploaded_image(uploaded)
        result = service.compare(save_path, labels)

        return render_template(
            "index.html",
            labels="\n".join(labels),
            baseline_predictions=result.baseline_predictions,
            enhanced_predictions=result.enhanced_predictions,
            image_name=save_path.name,
            deepseek_status=result.deepseek_status,
            error=None,
        )

    @app.post("/api/predict")
    def api_predict():
        default_labels = load_default_labels()
        uploaded = request.files.get("image")
        raw_labels = request.form.get("labels", "")

        if uploaded is None or uploaded.filename == "":
            return jsonify({"error": "请先上传一张图片。"}), 400

        labels = parse_labels(raw_labels, default_labels)
        save_path = save_uploaded_image(uploaded)
        result = service.compare(save_path, labels)
        return jsonify(result.to_dict())

    return app


def main() -> None:
    create_app().run(debug=True)


if __name__ == "__main__":
    main()
