"""
结果分析脚本

分析 CLIP baseline 和 enhanced 方法的实验结果，生成详细的统计报告。

使用方法：
    python analyze_results.py --result-dir .\artifacts\results\oxford_pets_test_20260501_015310
"""

import argparse
import json
from pathlib import Path
from analysis_utils import *


def generate_report(result_dir: Path) -> str:
    """生成完整的分析报告"""
    # 加载数据
    baseline_preds = load_predictions(result_dir / 'baseline_predictions.csv')
    enhanced_preds = load_predictions(result_dir / 'enhanced_predictions.csv')
    metrics = load_metrics(result_dir / 'metrics.csv')
    
    with open(result_dir / 'dataset_summary.json', 'r', encoding='utf-8') as f:
        dataset_info = json.load(f)
    
    # 计算各项指标
    baseline_confidence = calculate_confidence_stats(baseline_preds)
    enhanced_confidence = calculate_confidence_stats(enhanced_preds)
    
    baseline_per_class = calculate_per_class_accuracy(baseline_preds)
    enhanced_per_class = calculate_per_class_accuracy(enhanced_preds)
    
    baseline_confusion = calculate_confusion_pairs(baseline_preds)
    enhanced_confusion = calculate_confusion_pairs(enhanced_preds)
    
    comparison = compare_methods(baseline_preds, enhanced_preds)
    score_improvements = calculate_score_improvements(baseline_preds, enhanced_preds)
    
    # 生成报告
    report = []
    report.append("=" * 80)
    report.append("CLIP 增强描述实验结果分析报告")
    report.append("=" * 80)
    report.append("")
    
    # 1. 数据集信息
    report.append("1. 数据集信息")
    report.append("-" * 80)
    report.append(f"数据集路径: {dataset_info['dataset_dir']}")
    report.append(f"类别数量: {dataset_info['class_count']}")
    report.append(f"图片数量: {dataset_info['image_count']}")
    report.append(f"类别列表: {', '.join(dataset_info['labels'])}")
    report.append(f"Top-K: {dataset_info['top_k']}")
    report.append("")
    
    # 2. 整体准确率对比
    report.append("2. 整体准确率对比")
    report.append("-" * 80)
    
    b_metrics = metrics['baseline']
    e_metrics = metrics['enhanced']
    
    report.append(f"{'指标':<20} {'Baseline':<20} {'Enhanced':<20} {'提升':<15}")
    report.append("-" * 80)
    
    b_top1 = float(b_metrics['top1_accuracy'])
    e_top1 = float(e_metrics['top1_accuracy'])
    top1_improvement = e_top1 - b_top1
    report.append(f"{'Top-1 准确率':<20} {b_top1:.4f} ({b_top1*100:.2f}%){'':<3} {e_top1:.4f} ({e_top1*100:.2f}%){'':<3} {top1_improvement:+.4f} ({top1_improvement*100:+.2f}%)")
    
    b_top5 = float(b_metrics['top5_accuracy'])
    e_top5 = float(e_metrics['top5_accuracy'])
    top5_improvement = e_top5 - b_top5
    report.append(f"{'Top-5 准确率':<20} {b_top5:.4f} ({b_top5*100:.2f}%){'':<3} {e_top5:.4f} ({e_top5*100:.2f}%){'':<3} {top5_improvement:+.4f} ({top5_improvement*100:+.2f}%)")
    
    report.append(f"{'正确预测数':<20} {b_metrics['top1_correct']:<20} {e_metrics['top1_correct']:<20} {int(e_metrics['top1_correct']) - int(b_metrics['top1_correct']):+d}")
    report.append(f"{'测试时间(秒)':<20} {b_metrics['elapsed_seconds']:<20} {e_metrics['elapsed_seconds']:<20} {float(e_metrics['elapsed_seconds']) - float(b_metrics['elapsed_seconds']):+.2f}")
    report.append("")
    
    # 3. 预测改进分析
    report.append("3. 预测改进分析")
    report.append("-" * 80)
    report.append(f"两种方法都预测正确: {comparison['both_correct']} 张")
    report.append(f"两种方法都预测错误: {comparison['both_incorrect']} 张")
    report.append(f"Enhanced 修正了 Baseline 的错误: {comparison['improvement_count']} 张 ✓")
    report.append(f"Enhanced 把 Baseline 的正确预测改错: {comparison['regression_count']} 张 ✗")
    report.append(f"净提升: {comparison['net_improvement']:+d} 张")
    report.append("")
    
    if comparison['improvements']:
        report.append("Enhanced 修正的案例:")
        for i, item in enumerate(comparison['improvements'][:10], 1):
            report.append(f"  {i}. {Path(item['image']).name}")
            report.append(f"     真实: {item['true_label']}")
            report.append(f"     Baseline: {item['baseline_pred']} ✗")
            report.append(f"     Enhanced: {item['enhanced_pred']} ✓")
        if len(comparison['improvements']) > 10:
            report.append(f"  ... 还有 {len(comparison['improvements']) - 10} 个案例")
        report.append("")
    
    if comparison['regressions']:
        report.append("Enhanced 退化的案例:")
        for i, item in enumerate(comparison['regressions'][:5], 1):
            report.append(f"  {i}. {Path(item['image']).name}")
            report.append(f"     真实: {item['true_label']}")
            report.append(f"     Baseline: {item['baseline_pred']} ✓")
            report.append(f"     Enhanced: {item['enhanced_pred']} ✗")
        report.append("")
    
    # 4. 置信度分析
    report.append("4. 置信度分析")
    report.append("-" * 80)
    report.append(f"{'方法':<15} {'预测类型':<15} {'平均置信度':<15} {'最小值':<15} {'最大值':<15}")
    report.append("-" * 80)
    
    report.append(f"{'Baseline':<15} {'正确预测':<15} {baseline_confidence['correct']['mean']:.4f}{'':<11} {baseline_confidence['correct']['min']:.4f}{'':<11} {baseline_confidence['correct']['max']:.4f}")
    report.append(f"{'Baseline':<15} {'错误预测':<15} {baseline_confidence['incorrect']['mean']:.4f}{'':<11} {baseline_confidence['incorrect']['min']:.4f}{'':<11} {baseline_confidence['incorrect']['max']:.4f}")
    report.append(f"{'Enhanced':<15} {'正确预测':<15} {enhanced_confidence['correct']['mean']:.4f}{'':<11} {enhanced_confidence['correct']['min']:.4f}{'':<11} {enhanced_confidence['correct']['max']:.4f}")
    report.append(f"{'Enhanced':<15} {'错误预测':<15} {enhanced_confidence['incorrect']['mean']:.4f}{'':<11} {enhanced_confidence['incorrect']['min']:.4f}{'':<11} {enhanced_confidence['incorrect']['max']:.4f}")
    report.append("")
    
    # 5. 真实标签分数提升分析
    report.append("5. 真实标签分数提升分析")
    report.append("-" * 80)
    report.append(f"平均分数变化: {score_improvements['mean_diff']:+.4f}")
    report.append(f"分数提升的图片数: {score_improvements['positive_count']} ({score_improvements['positive_count']/len(baseline_preds)*100:.1f}%)")
    report.append(f"分数下降的图片数: {score_improvements['negative_count']} ({score_improvements['negative_count']/len(baseline_preds)*100:.1f}%)")
    report.append(f"分数不变的图片数: {score_improvements['unchanged_count']} ({score_improvements['unchanged_count']/len(baseline_preds)*100:.1f}%)")
    report.append(f"平均提升幅度: {score_improvements['mean_positive_diff']:+.4f}")
    report.append(f"平均下降幅度: {score_improvements['mean_negative_diff']:+.4f}")
    report.append(f"最大提升: {score_improvements['max_improvement']:+.4f}")
    report.append(f"最大下降: {score_improvements['max_regression']:+.4f}")
    report.append("")
    
    # 6. 每个类别的准确率
    report.append("6. 每个类别的准确率对比")
    report.append("-" * 80)
    report.append(f"{'类别':<20} {'Baseline':<25} {'Enhanced':<25} {'提升':<15}")
    report.append("-" * 80)
    
    for label in sorted(baseline_per_class.keys()):
        b_acc = baseline_per_class[label]['accuracy']
        e_acc = enhanced_per_class[label]['accuracy']
        diff = e_acc - b_acc
        b_count = baseline_per_class[label]['correct']
        b_total = baseline_per_class[label]['total']
        e_count = enhanced_per_class[label]['correct']
        e_total = enhanced_per_class[label]['total']
        
        report.append(f"{label:<20} {b_acc:.4f} ({b_count}/{b_total}){'':<13} {e_acc:.4f} ({e_count}/{e_total}){'':<13} {diff:+.4f} ({diff*100:+.2f}%)")
    report.append("")
    
    # 7. 混淆分析
    report.append("7. 最常见的混淆对 (Baseline)")
    report.append("-" * 80)
    if baseline_confusion:
        for (true_label, pred_label), count in baseline_confusion[:10]:
            report.append(f"  {true_label} → {pred_label}: {count} 次")
    else:
        report.append("  无混淆（所有预测都正确）")
    report.append("")
    
    report.append("8. 最常见的混淆对 (Enhanced)")
    report.append("-" * 80)
    if enhanced_confusion:
        for (true_label, pred_label), count in enhanced_confusion[:10]:
            report.append(f"  {true_label} → {pred_label}: {count} 次")
    else:
        report.append("  无混淆（所有预测都正确）")
    report.append("")
    
    # 9. 结论
    report.append("9. 结论")
    report.append("-" * 80)
    
    if top1_improvement > 0:
        report.append(f"✓ Enhanced 方法在 Top-1 准确率上提升了 {top1_improvement*100:.2f}%")
    elif top1_improvement < 0:
        report.append(f"✗ Enhanced 方法在 Top-1 准确率上下降了 {abs(top1_improvement)*100:.2f}%")
    else:
        report.append(f"= Enhanced 方法在 Top-1 准确率上与 Baseline 持平")
    
    if comparison['improvement_count'] > comparison['regression_count']:
        report.append(f"✓ Enhanced 修正了 {comparison['improvement_count']} 个错误，仅引入了 {comparison['regression_count']} 个新错误")
    
    if score_improvements['positive_count'] > score_improvements['negative_count']:
        report.append(f"✓ 在 {score_improvements['positive_count']} 张图片上提升了真实标签的分数")
    
    report.append("")
    report.append("=" * 80)
    
    return '\n'.join(report)


def save_detailed_analysis(result_dir: Path, comparison: Dict, score_improvements: Dict):
    """保存详细分析数据到 JSON"""
    analysis = {
        'improvements': comparison['improvements'],
        'regressions': comparison['regressions'],
        'score_improvements': score_improvements['details']
    }
    
    output_path = result_dir / 'detailed_analysis.json'
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(analysis, ensure_ascii=False, indent=2, fp=f)
    
    print(f"详细分析数据已保存到: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='分析 CLIP 实验结果')
    parser.add_argument(
        '--result-dir',
        type=Path,
        required=True,
        help='结果目录路径，例如: .\artifacts\results\oxford_pets_test_20260501_015310'
    )
    parser.add_argument(
        '--output',
        type=Path,
        help='报告输出路径（默认保存到结果目录）'
    )
    
    args = parser.parse_args()
    
    if not args.result_dir.exists():
        print(f"错误：结果目录不存在: {args.result_dir}")
        return
    
    print("正在分析实验结果...")
    report = generate_report(args.result_dir)
    
    # 保存报告
    output_path = args.output or (args.result_dir / 'analysis_report.txt')
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(report)
    
    print(f"\n报告已保存到: {output_path}")
    print("\n" + "=" * 80)
    print(report)
    
    # 保存详细分析数据
    baseline_preds = load_predictions(args.result_dir / 'baseline_predictions.csv')
    enhanced_preds = load_predictions(args.result_dir / 'enhanced_predictions.csv')
    comparison = compare_methods(baseline_preds, enhanced_preds)
    score_improvements = calculate_score_improvements(baseline_preds, enhanced_preds)
    save_detailed_analysis(args.result_dir, comparison, score_improvements)


if __name__ == '__main__':
    main()
