from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from src.config import settings
    from src.schemas import ImageSample, PredictionItem
    from src.services import ImageClassificationService
else:
    from .config import settings
    from .schemas import ImageSample, PredictionItem
    from .services import ImageClassificationService


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_image_folder(
    dataset_dir: Path,
    max_per_class: Optional[int] = None,
    sample_seed: int = 42,
) -> List[ImageSample]:
    if not dataset_dir.exists():
        raise FileNotFoundError(f"数据集目录不存在：{dataset_dir}")
    if not dataset_dir.is_dir():
        raise NotADirectoryError(f"数据集路径不是目录：{dataset_dir}")

    rng = random.Random(sample_seed)
    samples: List[ImageSample] = []
    for class_dir in sorted(path for path in dataset_dir.iterdir() if path.is_dir()):
        label = class_dir.name.replace("_", " ")
        image_paths = [
            image_path
            for image_path in sorted(class_dir.rglob("*"))
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS
        ]
        if max_per_class is not None and max_per_class > 0 and len(image_paths) > max_per_class:
            image_paths = sorted(rng.sample(image_paths, max_per_class))
        for image_path in image_paths:
            samples.append(ImageSample(path=image_path, label=label))

    if not samples:
        raise ValueError(
            "没有找到图片。请使用 datasets/数据集名/类别名/图片文件 的目录结构，"
            "支持 jpg、jpeg、png、bmp、webp。"
        )
    return samples


def summarize(rows: List[dict], top_k: int) -> dict:
    total = len(rows)
    if total == 0:
        return {"total": 0, "top1_accuracy": 0.0, f"top{top_k}_accuracy": 0.0}

    top1_correct = sum(1 for row in rows if row["top1"] == row["true_label"])
    topk_correct = sum(1 for row in rows if row["hit_top_k"])
    return {
        "total": total,
        "top1_correct": top1_correct,
        "topk_correct": topk_correct,
        "top1_accuracy": round(top1_correct / total, 4),
        f"top{top_k}_accuracy": round(topk_correct / total, 4),
    }


def predictions_to_row(
    method_name: str,
    sample: ImageSample,
    predictions: List[PredictionItem],
) -> dict:
    predicted_labels = [item.label for item in predictions]
    scores = {item.label: item.score for item in predictions}
    top1 = predicted_labels[0] if predicted_labels else ""
    return {
        "method": method_name,
        "image": str(sample.path),
        "true_label": sample.label,
        "top1": top1,
        "hit_top1": top1 == sample.label,
        "hit_top_k": sample.label in predicted_labels,
        "predictions": " | ".join(f"{label}:{scores[label]}" for label in predicted_labels),
    }


def evaluate_method(
    service: ImageClassificationService,
    samples: List[ImageSample],
    labels: List[str],
    method_name: str,
    top_k: int,
) -> tuple[List[dict], dict]:
    rows: List[dict] = []
    start_time = time.perf_counter()

    for index, sample in enumerate(samples, start=1):
        if method_name == "baseline":
            predictions = service.predict_baseline(sample.path, labels, top_k)
        else:
            predictions = service.predict_enhanced(sample.path, labels, top_k)

        row = predictions_to_row(method_name, sample, predictions)
        rows.append(row)
        print(
            f"[{method_name}] {index}/{len(samples)} "
            f"true={sample.label} top1={row['top1']}"
        )

    metrics = summarize(rows, top_k)
    metrics["method"] = method_name
    metrics["elapsed_seconds"] = round(time.perf_counter() - start_time, 2)
    return rows, metrics


def save_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def run_experiment(
    dataset_dir: Path,
    top_k: int,
    methods: List[str],
    max_per_class: Optional[int] = None,
    sample_seed: int = 42,
) -> Path:
    samples = load_image_folder(dataset_dir, max_per_class=max_per_class, sample_seed=sample_seed)
    labels = sorted({sample.label for sample in samples})
    if max_per_class is not None and max_per_class > 0:
        print(f"抽样模式：每类最多 {max_per_class} 张，随机种子 {sample_seed}，实际图片数 {len(samples)}。")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = settings.results_dir / f"{dataset_dir.name}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    service = ImageClassificationService()
    all_rows: List[dict] = []
    all_metrics: List[dict] = []
    deepseek_status = None

    if "baseline" in methods:
        baseline_prompts = service.build_baseline_prompts(labels)
        save_json(output_dir / "baseline_prompts.json", baseline_prompts)
        rows, metrics = evaluate_method(service, samples, labels, "baseline", top_k)
        all_rows.extend(rows)
        all_metrics.append(metrics)
        save_csv(output_dir / "baseline_predictions.csv", rows)

    if "enhanced" in methods:
        enhanced_prompts = service.enhancer.enhance_labels(labels)
        deepseek_status = service.enhancer.get_last_status()
        print(f"DeepSeek 调用状态：{deepseek_status['message']}")
        print(
            "DeepSeek 详情："
            f"属性生成={'成功' if deepseek_status['attribute_success'] else '失败/未调用'}，"
            f"描述生成={'成功' if deepseek_status['description_success'] else '失败/未调用'}，"
            f"使用缓存={'是' if deepseek_status['used_cache'] else '否'}，"
            f"使用兜底={'是' if deepseek_status['used_fallback'] else '否'}"
        )
        save_json(output_dir / "deepseek_status.json", deepseek_status)
        save_json(output_dir / "enhanced_prompts.json", enhanced_prompts)
        rows, metrics = evaluate_method(service, samples, labels, "enhanced", top_k)
        all_rows.extend(rows)
        all_metrics.append(metrics)
        save_csv(output_dir / "enhanced_predictions.csv", rows)

    save_csv(output_dir / "all_predictions.csv", all_rows)
    save_csv(output_dir / "metrics.csv", all_metrics)
    save_json(output_dir / "metrics.json", all_metrics)
    save_json(
        output_dir / "dataset_summary.json",
        {
            "dataset_dir": str(dataset_dir),
            "class_count": len(labels),
            "image_count": len(samples),
            "labels": labels,
            "top_k": top_k,
            "methods": methods,
            "max_per_class": max_per_class,
            "sample_seed": sample_seed,
            "deepseek_status": deepseek_status,
        },
    )

    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="批量评估 CLIP 原始提示词与增强描述提示词的图像分类效果。")
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="数据集目录，格式为 datasets/数据集名/类别名/图片文件。",
    )
    parser.add_argument("--top-k", type=int, default=5, help="计算 Top-K 准确率，默认 5。")
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=None,
        help="每个类别最多随机抽取多少张图片；不填则使用全部图片。",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=42,
        help="随机抽样种子，默认 42，保证每次抽到同一批图片。",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=["baseline", "enhanced"],
        default=["baseline", "enhanced"],
        help="要运行的实验方法，默认同时运行 baseline 和 enhanced。",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = run_experiment(
        args.dataset,
        args.top_k,
        args.methods,
        max_per_class=args.max_per_class,
        sample_seed=args.sample_seed,
    )
    print(f"实验完成，结果已保存到：{output_dir}")
    
    if not {"baseline", "enhanced"}.issubset(set(args.methods)):
        print("\n仅运行了单一方法，跳过 baseline/enhanced 对比分析报告和 GUI。")
        return

    # 自动生成分析报告并显示 GUI
    print("\n正在生成分析报告...")
    try:
        import subprocess
        # 生成文本报告
        subprocess.run([sys.executable, "analyze_results.py", "--result-dir", str(output_dir)], 
                      check=False, cwd=Path(__file__).parent.parent)
        # 显示 GUI
        print("正在启动 GUI 界面...")
        subprocess.Popen([sys.executable, "gui_visualize.py"], 
                        cwd=Path(__file__).parent.parent)
        print("✅ GUI 界面已启动")
    except Exception as e:
        print(f"注意：自动显示失败 ({e})，请手动运行: python gui_visualize.py")



if __name__ == "__main__":
    main()
