from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional

from .classifier import ClipClassifier
from .config import settings
from .prompt_enhancer import PromptEnhancer
from .schemas import ComparisonResult, PredictionItem


class ImageClassificationService:
    def __init__(
        self,
        classifier: Optional[ClipClassifier] = None,
        enhancer: Optional[PromptEnhancer] = None,
    ) -> None:
        self.classifier = classifier or ClipClassifier()
        self.enhancer = enhancer or PromptEnhancer()

    def build_baseline_prompts(self, labels: Iterable[str]) -> dict[str, list[str]]:
        return {label: [f"a photo of a {label}"] for label in labels}

    def predict_baseline(
        self,
        image_path: Path,
        labels: List[str],
        top_k: Optional[int] = None,
    ) -> List[PredictionItem]:
        prompt_map = self.build_baseline_prompts(labels)
        return self._predict(image_path, prompt_map, top_k)

    def predict_enhanced(
        self,
        image_path: Path,
        labels: List[str],
        top_k: Optional[int] = None,
    ) -> List[PredictionItem]:
        prompt_map = self.enhancer.enhance_labels(labels)
        return self._predict(image_path, prompt_map, top_k)

    def compare(
        self,
        image_path: Path,
        labels: List[str],
        top_k: Optional[int] = None,
    ) -> ComparisonResult:
        baseline_predictions = self.predict_baseline(image_path, labels, top_k)
        enhanced_predictions = self.predict_enhanced(image_path, labels, top_k)
        return ComparisonResult(
            image_path=image_path,
            labels=labels,
            baseline_predictions=baseline_predictions,
            enhanced_predictions=enhanced_predictions,
            deepseek_status=self.enhancer.get_last_status(),
        )

    def _predict(
        self,
        image_path: Path,
        prompt_map: dict[str, list[str]],
        top_k: Optional[int] = None,
    ) -> List[PredictionItem]:
        predictions = self.classifier.predict(image_path, prompt_map, top_k or settings.top_k)
        return [PredictionItem.from_dict(item) for item in predictions]
