"""
结果分析脚本 - 核心分析函数

提供各种统计分析功能
"""

import csv
from pathlib import Path
from typing import Dict, List, Tuple


def load_predictions(csv_path: Path) -> List[Dict]:
    """加载预测结果 CSV"""
    with open(csv_path, 'r', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def load_metrics(csv_path: Path) -> Dict:
    """加载指标 CSV"""
    with open(csv_path, 'r', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
        return {row['method']: row for row in rows}


def parse_predictions(pred_str: str) -> Dict[str, float]:
    """解析预测字符串，返回 {label: score} 字典"""
    result = {}
    for item in pred_str.split(' | '):
        if ':' in item:
            label, score = item.rsplit(':', 1)
            result[label] = float(score)
    return result


def calculate_confidence_stats(predictions: List[Dict]) -> Dict:
    """计算置信度统计"""
    correct_confidences = []
    incorrect_confidences = []
    
    for pred in predictions:
        pred_scores = parse_predictions(pred['predictions'])
        top1_label = pred['top1']
        top1_score = pred_scores.get(top1_label, 0.0)
        
        if pred['hit_top1'] == 'True':
            correct_confidences.append(top1_score)
        else:
            incorrect_confidences.append(top1_score)
    
    def stats(values):
        if not values:
            return {'mean': 0, 'min': 0, 'max': 0, 'median': 0, 'count': 0}
        sorted_vals = sorted(values)
        return {
            'mean': sum(values) / len(values),
            'min': min(values),
            'max': max(values),
            'median': sorted_vals[len(sorted_vals) // 2],
            'count': len(values)
        }
    
    return {
        'correct': stats(correct_confidences),
        'incorrect': stats(incorrect_confidences),
        'all': stats(correct_confidences + incorrect_confidences)
    }


def calculate_per_class_accuracy(predictions: List[Dict]) -> Dict[str, Dict]:
    """计算每个类别的准确率"""
    class_stats = {}
    
    for pred in predictions:
        true_label = pred['true_label']
        if true_label not in class_stats:
            class_stats[true_label] = {'total': 0, 'correct': 0}
        
        class_stats[true_label]['total'] += 1
        if pred['hit_top1'] == 'True':
            class_stats[true_label]['correct'] += 1
    
    for label in class_stats:
        total = class_stats[label]['total']
        correct = class_stats[label]['correct']
        class_stats[label]['accuracy'] = correct / total if total > 0 else 0
    
    return class_stats


def calculate_confusion_pairs(predictions: List[Dict]) -> List[Tuple[str, str, int]]:
    """计算混淆对（真实标签 → 预测标签）"""
    confusion = {}
    
    for pred in predictions:
        if pred['hit_top1'] == 'False':
            true_label = pred['true_label']
            pred_label = pred['top1']
            key = (true_label, pred_label)
            confusion[key] = confusion.get(key, 0) + 1
    
    # 按出现次数排序
    return sorted(confusion.items(), key=lambda x: x[1], reverse=True)


def compare_methods(baseline_preds: List[Dict], enhanced_preds: List[Dict]) -> Dict:
    """对比两种方法的差异"""
    improvements = []
    regressions = []
    both_correct = 0
    both_incorrect = 0
    
    for b_pred, e_pred in zip(baseline_preds, enhanced_preds):
        b_correct = b_pred['hit_top1'] == 'True'
        e_correct = e_pred['hit_top1'] == 'True'
        
        if b_correct and e_correct:
            both_correct += 1
        elif not b_correct and not e_correct:
            both_incorrect += 1
        elif not b_correct and e_correct:
            improvements.append({
                'image': b_pred['image'],
                'true_label': b_pred['true_label'],
                'baseline_pred': b_pred['top1'],
                'enhanced_pred': e_pred['top1']
            })
        elif b_correct and not e_correct:
            regressions.append({
                'image': b_pred['image'],
                'true_label': b_pred['true_label'],
                'baseline_pred': b_pred['top1'],
                'enhanced_pred': e_pred['top1']
            })
    
    return {
        'improvements': improvements,
        'regressions': regressions,
        'both_correct': both_correct,
        'both_incorrect': both_incorrect,
        'improvement_count': len(improvements),
        'regression_count': len(regressions),
        'net_improvement': len(improvements) - len(regressions)
    }


def calculate_score_improvements(baseline_preds: List[Dict], enhanced_preds: List[Dict]) -> Dict:
    """计算分数提升统计"""
    score_diffs = []
    
    for b_pred, e_pred in zip(baseline_preds, enhanced_preds):
        true_label = b_pred['true_label']
        
        b_scores = parse_predictions(b_pred['predictions'])
        e_scores = parse_predictions(e_pred['predictions'])
        
        b_true_score = b_scores.get(true_label, 0.0)
        e_true_score = e_scores.get(true_label, 0.0)
        
        score_diffs.append({
            'image': b_pred['image'],
            'true_label': true_label,
            'baseline_score': b_true_score,
            'enhanced_score': e_true_score,
            'diff': e_true_score - b_true_score
        })
    
    diffs = [item['diff'] for item in score_diffs]
    positive_diffs = [d for d in diffs if d > 0]
    negative_diffs = [d for d in diffs if d < 0]
    
    return {
        'mean_diff': sum(diffs) / len(diffs) if diffs else 0,
        'positive_count': len(positive_diffs),
        'negative_count': len(negative_diffs),
        'unchanged_count': len(diffs) - len(positive_diffs) - len(negative_diffs),
        'mean_positive_diff': sum(positive_diffs) / len(positive_diffs) if positive_diffs else 0,
        'mean_negative_diff': sum(negative_diffs) / len(negative_diffs) if negative_diffs else 0,
        'max_improvement': max(diffs) if diffs else 0,
        'max_regression': min(diffs) if diffs else 0,
        'details': score_diffs
    }
