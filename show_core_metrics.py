from pathlib import Path
from analysis_utils import *

result_dir = Path('artifacts/results/oxford_pets_test_20260501_015310')
baseline_preds = load_predictions(result_dir / 'baseline_predictions.csv')
enhanced_preds = load_predictions(result_dir / 'enhanced_predictions.csv')
comparison = compare_methods(baseline_preds, enhanced_preds)
score_improvements = calculate_score_improvements(baseline_preds, enhanced_preds)
baseline_per_class = calculate_per_class_accuracy(baseline_preds)
enhanced_per_class = calculate_per_class_accuracy(enhanced_preds)
metrics = load_metrics(result_dir / 'metrics.csv')

print('=' * 80)
print('核心改进指标总结')
print('=' * 80)
print()

print('【准确率对比】')
b_acc = float(metrics['baseline']['top1_accuracy']) * 100
e_acc = float(metrics['enhanced']['top1_accuracy']) * 100
print(f'  Baseline:  {b_acc:.2f}%')
print(f'  Enhanced:  {e_acc:.2f}%')
print(f'  提升:      {e_acc - b_acc:+.2f}%')
print()

print('【预测改进】')
print(f'  修正的错误:  {comparison["improvement_count"]} 个')
print(f'  引入的错误:  {comparison["regression_count"]} 个')
print(f'  净提升:      {comparison["net_improvement"]:+d} 个')
print()

print('【分数变化】')
print(f'  分数提升:    {score_improvements["positive_count"]} 张 ({score_improvements["positive_count"]/len(baseline_preds)*100:.1f}%)')
print(f'  分数下降:    {score_improvements["negative_count"]} 张 ({score_improvements["negative_count"]/len(baseline_preds)*100:.1f}%)')
print(f'  平均变化:    {score_improvements["mean_diff"]:+.4f}')
print(f'  最大提升:    {score_improvements["max_improvement"]:+.4f}')
print(f'  最大下降:    {score_improvements["max_regression"]:+.4f}')
print()

print('【每个类别的表现】')
for label in sorted(baseline_per_class.keys()):
    b = baseline_per_class[label]
    e = enhanced_per_class[label]
    diff = (e['accuracy'] - b['accuracy']) * 100
    symbol = '✓' if diff > 0 else '✗' if diff < 0 else '='
    print(f'  {label:15s}  {b["correct"]}/{b["total"]} → {e["correct"]}/{e["total"]}  ({diff:+.2f}%) {symbol}')
print()

print('【修正的案例】')
for i, item in enumerate(comparison['improvements'], 1):
    print(f'  {i}. {Path(item["image"]).name}')
    print(f'     真实: {item["true_label"]}')
    print(f'     Baseline: {item["baseline_pred"]} ✗  →  Enhanced: {item["enhanced_pred"]} ✓')
print()

if comparison['regressions']:
    print('【退化的案例】')
    for i, item in enumerate(comparison['regressions'], 1):
        print(f'  {i}. {Path(item["image"]).name}')
        print(f'     真实: {item["true_label"]}')
        print(f'     Baseline: {item["baseline_pred"]} ✓  →  Enhanced: {item["enhanced_pred"]} ✗')
    print()

print('=' * 80)
