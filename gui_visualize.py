import tkinter as tk
from tkinter import ttk, scrolledtext
from pathlib import Path
from analysis_utils import *
import json

# 自动找最新的结果目录
results_dir = Path('artifacts/results')
result_dir = max(results_dir.glob('*'), key=lambda p: p.stat().st_mtime)
print(f"正在显示结果: {result_dir.name}")

# 加载数据
baseline_preds = load_predictions(result_dir / 'baseline_predictions.csv')
enhanced_preds = load_predictions(result_dir / 'enhanced_predictions.csv')
comparison = compare_methods(baseline_preds, enhanced_preds)
score_improvements = calculate_score_improvements(baseline_preds, enhanced_preds)
baseline_per_class = calculate_per_class_accuracy(baseline_preds)
enhanced_per_class = calculate_per_class_accuracy(enhanced_preds)
metrics = load_metrics(result_dir / 'metrics.csv')
dataset_info = json.load(open(result_dir / 'dataset_summary.json', 'r', encoding='utf-8'))
deepseek_status = dataset_info.get('deepseek_status')
if deepseek_status is None and (result_dir / 'deepseek_status.json').exists():
    deepseek_status = json.load(open(result_dir / 'deepseek_status.json', 'r', encoding='utf-8'))
baseline_prompts = json.load(open(result_dir / 'baseline_prompts.json', 'r', encoding='utf-8'))
enhanced_prompts = json.load(open(result_dir / 'enhanced_prompts.json', 'r', encoding='utf-8'))

# 创建窗口
root = tk.Tk()
root.title('CLIP 增强描述实验结果分析')
root.geometry('1200x800')

# 主框架
main_frame = tk.Frame(root, bg='white')
main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

# 标题
dataset_name = dataset_info['dataset_dir'].replace('\\', '/').split('/')[-1]
tk.Label(main_frame, text='🎯 CLIP 增强描述实验结果分析', 
         font=('Arial', 20, 'bold'), bg='white', fg='#667eea').pack(pady=(0,10))
tk.Label(main_frame, text=f'数据集: {dataset_name} | 类别: {dataset_info["class_count"]} | 图片: {dataset_info["image_count"]}',
         font=('Arial', 11), bg='white', fg='#64748b').pack(pady=(0,20))

# 创建标签页
notebook = ttk.Notebook(main_frame)
notebook.pack(fill=tk.BOTH, expand=True)

# 标签页 1: 核心指标
tab1 = tk.Frame(notebook, bg='white')
notebook.add(tab1, text='📊 核心指标')
info_text = scrolledtext.ScrolledText(tab1, font=('Consolas', 11))
info_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

b_top1 = float(metrics["baseline"]["top1_accuracy"]) * 100
e_top1 = float(metrics["enhanced"]["top1_accuracy"]) * 100
top1_diff = e_top1 - b_top1

b_top5 = float(metrics["baseline"]["top5_accuracy"]) * 100
e_top5 = float(metrics["enhanced"]["top5_accuracy"]) * 100
top5_diff = e_top5 - b_top5
content = "=" * 80 + "\n核心改进指标总结\n" + "=" * 80 + "\n\n"
if deepseek_status:
    content += "【DeepSeek 调用状态】\n"
    content += f"  状态: {deepseek_status.get('message', '未知')}\n"
    content += f"  属性生成: {'成功' if deepseek_status.get('attribute_success') else '失败/未调用'}\n"
    content += f"  描述生成: {'成功' if deepseek_status.get('description_success') else '失败/未调用'}\n"
    content += f"  使用缓存: {'是' if deepseek_status.get('used_cache') else '否'}\n"
    content += f"  使用兜底: {'是' if deepseek_status.get('used_fallback') else '否'}\n\n"
content += "【准确率对比】\n"
content += f"  Top-1 准确率:\n"
content += f"    Baseline:  {b_top1:.4f}%\n"
content += f"    Enhanced:  {e_top1:.4f}%\n"
content += f"    提升:      {top1_diff:+.4f}%\n\n"
content += f"  Top-5 准确率:\n"
content += f"    Baseline:  {b_top5:.4f}%\n"
content += f"    Enhanced:  {e_top5:.4f}%\n"
content += f"    提升:      {top5_diff:+.4f}%\n\n"
content += f'【预测改进】\n  修正的错误:  {comparison["improvement_count"]} 个\n  引入的错误:  {comparison["regression_count"]} 个\n  净提升:      {comparison["net_improvement"]:+d} 个\n\n'
content += f'【分数变化】\n  分数提升:    {score_improvements["positive_count"]} 张 ({score_improvements["positive_count"]/len(baseline_preds)*100:.1f}%)\n  分数下降:    {score_improvements["negative_count"]} 张 ({score_improvements["negative_count"]/len(baseline_preds)*100:.1f}%)\n  平均变化:    {score_improvements["mean_diff"]:+.4f}\n  最大提升:    {score_improvements["max_improvement"]:+.4f}\n  最大下降:    {score_improvements["max_regression"]:+.4f}\n\n'
content += '【每个类别的表现】\n'
for label in sorted(baseline_per_class.keys()):
    b = baseline_per_class[label]
    e = enhanced_per_class[label]
    diff = (e['accuracy'] - b['accuracy']) * 100
    symbol = '✓' if diff > 0 else '✗' if diff < 0 else '='
    content += f'  {label:15s}  {b["correct"]}/{b["total"]} → {e["correct"]}/{e["total"]}  ({diff:+.4f}%) {symbol}\n'

content += '\n【修正的案例】\n'
for i, item in enumerate(comparison['improvements'], 1):
    content += f'  {i}. {Path(item["image"]).name}\n     真实: {item["true_label"]}\n     Baseline: {item["baseline_pred"]} ✗  →  Enhanced: {item["enhanced_pred"]} ✓\n'

if comparison['regressions']:
    content += '\n【退化的案例】\n'
    for i, item in enumerate(comparison['regressions'], 1):
        content += f'  {i}. {Path(item["image"]).name}\n     真实: {item["true_label"]}\n     Baseline: {item["baseline_pred"]} ✓  →  Enhanced: {item["enhanced_pred"]} ✗\n'

content += '\n' + '=' * 80 + '\n'
info_text.insert(tk.END, content)
info_text.config(state=tk.DISABLED)

# 标签页 2: 提示词对比
tab2 = tk.Frame(notebook, bg='white')
notebook.add(tab2, text='💬 提示词对比')
prompts_text = scrolledtext.ScrolledText(tab2, font=('Consolas', 10))
prompts_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

prompts_content = '=' * 100 + '\nBaseline vs Enhanced 提示词对比\n' + '=' * 100 + '\n\n'
for label in sorted(baseline_prompts.keys()):
    prompts_content += f'【{label}】\n' + '-' * 100 + '\n'
    prompts_content += 'Baseline 提示词:\n'
    for prompt in baseline_prompts[label]:
        prompts_content += f'  • {prompt}\n'
    prompts_content += '\nEnhanced 提示词:\n'
    for prompt in enhanced_prompts[label]:
        prompts_content += f'  • {prompt}\n'
    prompts_content += '\n'

prompts_content += '=' * 100 + '\n'
prompts_text.insert(tk.END, prompts_content)
prompts_text.config(state=tk.DISABLED)

print('✅ GUI 界面已启动')
root.mainloop()
