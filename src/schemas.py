from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, List


@dataclass(frozen=True)
class PredictionItem:
    label: str
    score: float
    prompts: List[str]

    @classmethod
    def from_dict(cls, data: dict) -> "PredictionItem":
        return cls(
            label=str(data["label"]),
            score=float(data["score"]),
            prompts=list(data.get("prompts", [])),
        )

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ComparisonResult:
    image_path: Path
    labels: List[str]
    baseline_predictions: List[PredictionItem]
    enhanced_predictions: List[PredictionItem]
    deepseek_status: dict[str, Any]

    def to_dict(self) -> dict:
        return {
            "image_path": str(self.image_path),
            "labels": self.labels,
            "baseline_predictions": [item.to_dict() for item in self.baseline_predictions],
            "enhanced_predictions": [item.to_dict() for item in self.enhanced_predictions],
            "deepseek_status": self.deepseek_status,
        }


@dataclass(frozen=True)
class ImageSample:
    path: Path
    label: str
