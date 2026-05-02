from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional
import sys

import open_clip
import torch
from PIL import Image

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from src.config import settings
else:
    from .config import settings


class ClipClassifier:
    def __init__(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            settings.clip_model_name,
            pretrained=settings.clip_pretrained,
        )
        self.tokenizer = open_clip.get_tokenizer(settings.clip_model_name)
        self.model = self.model.to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def predict(
        self,
        image_path: Path,
        prompt_map: Dict[str, List[str]],
        top_k: Optional[int] = None,
    ) -> List[dict]:
        image = self.preprocess(Image.open(image_path).convert("RGB")).unsqueeze(0).to(self.device)

        categories = list(prompt_map.keys())
        all_prompts: List[str] = []
        category_spans: List[tuple[str, int, int]] = []
        start = 0

        for category in categories:
            prompts = prompt_map[category]
            all_prompts.extend(prompts)
            end = start + len(prompts)
            category_spans.append((category, start, end))
            start = end

        image_features = self.model.encode_image(image)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        text = self.tokenizer(all_prompts).to(self.device)
        text_features = self.model.encode_text(text)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        prototypes = []
        for _, start, end in category_spans:
            prototype = text_features[start:end].mean(dim=0, keepdim=True)
            prototype = prototype / prototype.norm(dim=-1, keepdim=True)
            prototypes.append(prototype)

        prototype_tensor = torch.cat(prototypes, dim=0)
        similarities = (100.0 * image_features @ prototype_tensor.T).softmax(dim=-1).squeeze(0)
        category_scores = list(zip(categories, similarities.tolist()))

        category_scores.sort(key=lambda item: item[1], reverse=True)
        limit = top_k or settings.top_k
        return [
            {"label": label, "score": round(score, 4), "prompts": prompt_map[label]}
            for label, score in category_scores[:limit]
        ]
