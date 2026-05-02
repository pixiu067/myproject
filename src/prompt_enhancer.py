from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, TypedDict
import sys

import httpx
from openai import OpenAI

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from src.config import settings
else:
    from .config import settings


class DeepSeekStatus(TypedDict):
    attribute_success: bool
    description_success: bool
    used_cache: bool
    used_fallback: bool
    message: str


class PromptEnhancer:
    CACHE_PREFIX = "clip_balanced_v6::"

    def __init__(self, cache_path: Optional[Path] = None) -> None:
        self.cache_path = cache_path or settings.prompt_cache_path
        self.cache = self._load_cache()
        self.deepseek_client = OpenAI(
            api_key=settings.deepseek_api_key,
            base_url=settings.deepseek_base_url,
            http_client=httpx.Client(trust_env=False, timeout=30),
        )
        self.last_status: DeepSeekStatus = self._new_status()

    def _new_status(self) -> DeepSeekStatus:
        return {
            "attribute_success": False,
            "description_success": False,
            "used_cache": False,
            "used_fallback": False,
            "message": "尚未调用 DeepSeek。",
        }

    def get_last_status(self) -> DeepSeekStatus:
        return dict(self.last_status)  # type: ignore[return-value]

    def enhance_labels(self, labels: List[str]) -> Dict[str, List[str]]:
        self.last_status = self._new_status()
        normalized_labels = [label.strip() for label in labels if label.strip()]
        label_set_key = self._label_set_key(normalized_labels)
        results: Dict[str, List[str]] = {}
        missing_labels: List[str] = []

        for label in normalized_labels:
            cached = self.cache.get(self._cache_key(label, label_set_key))
            if cached:
                self.last_status["used_cache"] = True
                results[label] = self._normalize_prompts(cached, label, normalized_labels)
            else:
                missing_labels.append(label)

        if missing_labels:
            attributes = self._generate_visual_attributes(normalized_labels)
            generated = self._generate_contrastive_descriptions(missing_labels, normalized_labels, attributes)
            for label in missing_labels:
                prompts = self._normalize_prompts(generated.get(label, []), label, normalized_labels)
                if len(prompts) <= 1:
                    self.last_status["used_fallback"] = True
                    prompts = self._fallback_prompts(label, normalized_labels)
                elif prompts[1:] == self._fallback_prompts(label, normalized_labels)[1:len(prompts)]:
                    self.last_status["used_fallback"] = True
                self.cache[self._cache_key(label, label_set_key)] = prompts
                results[label] = prompts

        self._save_cache()
        self.last_status["message"] = self._build_status_message()
        return results

    def _build_status_message(self) -> str:
        if self.last_status["description_success"]:
            return "DeepSeek 调用成功，已生成增强提示词。"
        if self.last_status["used_cache"] and not self.last_status["used_fallback"]:
            return "使用缓存中的增强提示词，本次未调用 DeepSeek。"
        if self.last_status["used_fallback"]:
            return "DeepSeek 未生成有效增强提示词，已使用本地兜底提示词。"
        return "DeepSeek 调用未成功，未生成增强提示词。"

    def _generate_visual_attributes(self, labels: List[str]) -> List[str]:
        try:
            response = self.deepseek_client.chat.completions.create(
                model=settings.deepseek_model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You design compact contrastive visual attributes for zero-shot CLIP classification. "
                            "Return only a JSON object. Do not include explanations, markdown, or extra text."
                        ),
                    },
                    {
                        "role": "user",
                        "content": self._build_attribute_prompt(labels),
                    },
                ],
                temperature=0.2,
                response_format={"type": "json_object"},
            )
            content = response.choices[0].message.content or "{}"
            payload = self._parse_mapping(content)
            attributes = payload.get("attributes", []) if isinstance(payload, dict) else []
            normalized = self._normalize_attributes(attributes)
            self.last_status["attribute_success"] = True
            return normalized
        except Exception as exc:
            self.last_status["message"] = f"DeepSeek 属性生成失败：{exc}"
            self.last_status["used_fallback"] = True
            return self._fallback_attributes()

    def _generate_contrastive_descriptions(
        self,
        labels: List[str],
        all_labels: List[str],
        attributes: List[str],
    ) -> Dict[str, List[str]]:
        try:
            response = self.deepseek_client.chat.completions.create(
                model=settings.deepseek_model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You write compact contrastive prompts for CLIP image classification. "
                            "Return only a JSON-compatible dictionary. "
                            "Do not include explanations, markdown, comments, or additional text."
                        ),
                    },
                    {
                        "role": "user",
                        "content": self._build_description_prompt(labels, all_labels, attributes),
                    },
                ],
                temperature=0.3,
                response_format={"type": "json_object"},
            )
            content = response.choices[0].message.content or "{}"
            payload = self._parse_mapping(content)
            if not isinstance(payload, dict):
                self.last_status["used_fallback"] = True
                return {}
            normalized = {
                label: self._normalize_prompts(payload.get(label, []), label, all_labels)
                for label in labels
            }
            self.last_status["description_success"] = any(len(prompts) > 1 for prompts in normalized.values())
            if not self.last_status["description_success"]:
                self.last_status["used_fallback"] = True
            return normalized
        except Exception as exc:
            self.last_status["message"] = f"DeepSeek 描述生成失败：{exc}"
            self.last_status["used_fallback"] = True
            return {}

    def _build_attribute_prompt(self, labels: List[str]) -> str:
        class_list = ", ".join(f"'{label}'" for label in labels)
        return (
            "You select balanced visual cues for zero-shot CLIP classification. "
            "The cues must include both category identity and candidate-set discrimination.\n\n"
            f"Candidate categories: [{class_list}]\n\n"
            "List exactly 6 visual axes: 3 identity axes and 3 contrastive axes. "
            "Identity axes describe stable visible traits that make an image look like the target category itself. "
            "Contrastive axes separate visually confusable candidates in this exact label set. "
            "Good axes are visible in one image: body proportion, muzzle length, face flatness, ear position, tail shape, coat length, coat texture, color pattern, distinctive markings, head shape, or silhouette. "
            "Avoid pure shared attributes, behavior, personality, history, habitat, hidden anatomy, movement/gait, numeric size, or rare expert-only details.\n\n"
            "Return only JSON in this exact format:\n"
            "{\"attributes\": [\"identity visual axis 1\", \"identity visual axis 2\", \"identity visual axis 3\", \"contrastive visual axis 1\", \"contrastive visual axis 2\", \"contrastive visual axis 3\"]}"
        )

    def _build_description_prompt(self, labels: List[str], all_labels: List[str], attributes: List[str]) -> str:
        target_list = ", ".join(f"'{label}'" for label in labels)
        candidate_list = ", ".join(f"'{label}'" for label in all_labels)
        attribute_text = "\n".join(f"- {attribute}" for attribute in attributes)
        return (
            "Create balanced CLIP prompt suffixes for zero-shot image classification. "
            "Each suffix will be appended after 'a photo of a {category}'. "
            "The final prompts must both anchor the category identity and separate it from confusable candidates.\n\n"
            f"All candidate categories: [{candidate_list}]\n"
            f"Target categories to describe: [{target_list}]\n\n"
            f"Balanced visual axes:\n{attribute_text}\n\n"
            "Your task:\n"
            "For each target category, write exactly 4 suffixes with this structure:\n"
            "- 2 identity suffixes: stable visible features that commonly define the category itself.\n"
            "- 2 contrastive suffixes: visible features that separate it from the most confusable candidates in this exact candidate list.\n\n"
            "The identity suffixes should keep CLIP anchored to the correct animal/breed/species. "
            "The contrastive suffixes should reduce confusion with similar candidates. "
            "Do not make all suffixes only contrastive, and do not make all suffixes generic.\n\n"
            "Strict rules:\n"
            "1. Output exactly 4 suffixes per target category.\n"
            "2. Each suffix must be short, natural English, 3 to 10 words.\n"
            "3. Each suffix must be visible in a normal image: coat length, coat texture, color pattern, face shape, muzzle length, ear shape, tail shape, leg length, body scale, body proportion, distinctive marking, or silhouette.\n"
            "4. If the target can be confused with a visibly smaller, larger, shorter-legged, longer-legged, flatter-faced, or longer-muzzled candidate, at least one suffix must include body scale or body proportion, such as 'medium large athletic body', 'small compact body', 'very short legs and long body', or 'deep chest and long legs'.\n"
            "5. A shared trait is allowed only as an identity suffix if it is important for the category; contrastive suffixes must be more specific.\n"
            "6. Avoid unstable subjective traits and hidden cues: personality, behavior, origin, use, history, temperament, exact weight, webbed feet, dewclaws, or gait.\n"
            "7. Do not mention competing category names inside a suffix.\n"
            "8. Do not use meta text such as 'distinguish from similar candidates', 'characteristic body build', 'visible parts that distinguish it', or 'emphasizing dominant visible colors'.\n\n"
            "For example, for a short-faced dog among small and medium dogs, use both identity and contrast:\n"
            "- with a medium large athletic dog body\n"
            "- with deep chest and long strong legs\n"
            "- with a black mask and square muzzle\n"
            "- with short smooth coat and tall stance\n\n"
            "Return only a JSON object using original category names as keys:\n"
            "{\n"
            "  \"category name\": [\n"
            "    \"with stable category identity cue\",\n"
            "    \"with another basic visible trait\",\n"
            "    \"with a candidate-specific difference\",\n"
            "    \"with another contrastive visible cue\"\n"
            "  ]\n"
            "}"
        )

    def _parse_mapping(self, content: str) -> dict:
        text = content.strip()
        if not text:
            return {}

        try:
            payload = json.loads(text)
            return payload if isinstance(payload, dict) else {}
        except json.JSONDecodeError:
            pass

        extracted = self._extract_dict_text(text)
        if extracted and extracted != text:
            try:
                payload = json.loads(extracted)
                return payload if isinstance(payload, dict) else {}
            except json.JSONDecodeError:
                pass

        try:
            payload = ast.literal_eval(extracted or text)
            return payload if isinstance(payload, dict) else {}
        except (SyntaxError, ValueError):
            return {}

    def _extract_dict_text(self, text: str) -> str:
        fenced = re.search(r"```(?:json|python)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
        if fenced:
            return fenced.group(1).strip()

        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return text[start : end + 1].strip()
        return text

    def _normalize_attributes(self, attributes: List[str]) -> List[str]:
        cleaned = [attribute.strip() for attribute in attributes if isinstance(attribute, str) and attribute.strip()]
        if len(cleaned) >= 6:
            return cleaned[:6]
        if len(cleaned) >= 5:
            return cleaned[:5]
        return self._fallback_attributes()

    def _normalize_prompts(self, prompts: List[str], label: str, all_labels: Optional[List[str]] = None) -> List[str]:
        anchored_prompts = [f"a photo of a {label}"]
        for prompt in prompts:
            if not isinstance(prompt, str):
                continue
            suffix = self._clean_prompt_suffix(prompt, label, all_labels)
            if suffix:
                anchored_prompts.append(f"a photo of a {label} {suffix}")
            if len(anchored_prompts) >= 5:
                break

        if len(anchored_prompts) == 1:
            anchored_prompts.extend(self._fallback_prompts(label, all_labels)[1:5])
        return anchored_prompts[:5]

    def _clean_prompt_suffix(self, prompt: str, label: str, all_labels: Optional[List[str]] = None) -> str:
        cleaned = prompt.strip().rstrip(".")
        if not cleaned:
            return ""

        lowered = cleaned.lower()
        label_lower = label.lower()
        prefixes = [
            f"a photo of a {label_lower}",
            f"a photo of an {label_lower}",
            f"a photo of {label_lower}",
            f"an image of a {label_lower}",
            f"an image of an {label_lower}",
            f"an image of {label_lower}",
            label_lower,
        ]
        for prefix in prefixes:
            if lowered.startswith(prefix):
                cleaned = cleaned[len(prefix):].strip(" ,.;:-")
                lowered = cleaned.lower()
                break

        if self._mentions_other_candidate(cleaned, label, all_labels):
            return ""

        banned_terms = [
            "known for",
            "commonly used",
            "origin",
            "history",
            "temperament",
            "personality",
            "friendly",
            "loyal",
            "intelligent",
            "hunting",
            "working",
            "weighing",
            "kilogram",
            "pound",
            "gentle expression",
            "happy expression",
            "sad expression",
            "smiling expression",
            "webbed feet",
            "dewclaw",
            "dewclaws",
            "high-stepping",
            "gait",
            "emphasizing dominant",
            "visible colors, markings, or patterns",
            "characteristic body build",
            "body build, proportions, or structural shape",
            "visible parts that distinguish",
            "distinguish it from similar",
            "distinctive surface, coat, texture, or material appearance",
            "stable category identity cue",
            "another basic visible trait",
            "candidate-specific difference",
            "contrastive visible cue",
        ]
        if any(term in lowered for term in banned_terms):
            return ""

        weak_shared_phrases = [
            "with a muscular body",
            "with muscular body",
            "with a short smooth coat",
            "with short smooth coat",
            "with a broad head",
            "with broad head",
            "with a strong jaw",
            "with strong jaw",
            "with a wide powerful jaw",
            "with wide powerful jaw",
            "with large eyes",
            "with a large eyes",
        ]
        if lowered in weak_shared_phrases:
            return ""

        words = cleaned.split()
        if len(words) > 12:
            cleaned = " ".join(words[:12]).strip(" ,.;:-")

        if cleaned and not cleaned.lower().startswith(("with", "showing", "featuring", "in")):
            cleaned = f"with {cleaned[0].lower()}{cleaned[1:]}"
        return cleaned

    def _mentions_other_candidate(self, suffix: str, label: str, all_labels: Optional[List[str]]) -> bool:
        if not suffix or not all_labels:
            return False
        suffix_lower = suffix.lower()
        label_lower = label.lower()
        for candidate in all_labels:
            candidate_lower = candidate.lower().strip()
            if not candidate_lower or candidate_lower == label_lower:
                continue
            if re.search(rf"\\b{re.escape(candidate_lower)}\\b", suffix_lower):
                return True
        return False

    def _fallback_attributes(self) -> List[str]:
        return [
            "overall object type and silhouette",
            "fine-grained surface, coat, texture, or material difference",
            "distinctive visible parts and part shapes",
            "body build, proportions, or structural shape",
            "dominant visible colors, markings, or patterns",
        ]

    def _fallback_prompts(self, label: str, all_labels: Optional[List[str]] = None) -> List[str]:
        label_lower = label.lower()
        is_likely_generic = any(
            generic in label_lower
            for generic in ["dog", "cat", "bird", "fish", "car", "vehicle", "flower", "plant", "animal", "object"]
        ) and len(label.split()) <= 2

        if is_likely_generic:
            return [
                f"a photo of a {label}",
                f"a photo of a generic {label} without specific breed or type features",
                f"a photo of a {label} with general non-specific appearance",
                f"a photo of a {label} that does not match any particular breed, model, or species",
                f"a photo of a {label} showing common typical features only",
                f"a photo of a {label} without distinctive identifying characteristics",
            ]
        else:
            return [
                f"a photo of a {label}",
                f"a photo of a {label} with its most recognizable breed-specific or type-specific silhouette",
                f"a photo of a {label} showing visible parts that distinguish it from similar candidate categories",
                f"a photo of a {label} with distinctive surface, coat, texture, or material appearance",
                f"a photo of a {label} with a characteristic body build, proportions, or structural shape",
                f"a photo of a {label} emphasizing dominant visible colors, markings, or patterns",
            ]

    def _cache_key(self, label: str, label_set_key: str) -> str:
        return f"{self.CACHE_PREFIX}{label_set_key}::{label}"

    def _label_set_key(self, labels: List[str]) -> str:
        joined = "||".join(sorted(labels))
        return hashlib.md5(joined.encode("utf-8")).hexdigest()[:12]

    def _load_cache(self) -> Dict[str, List[str]]:
        if not self.cache_path.exists():
            return {}
        return json.loads(self.cache_path.read_text(encoding="utf-8"))

    def _save_cache(self) -> None:
        self.cache_path.write_text(
            json.dumps(self.cache, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
