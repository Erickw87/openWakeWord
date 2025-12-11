#!/usr/bin/env python3
# Copyright 2025. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Evaluate trained wake word model on training and test samples.

This script tests the trained model against all training and test samples
to analyze model performance and identify potential issues.
"""

import argparse
import os
import sys
from pathlib import Path
import numpy as np
import scipy.io.wavfile
from tqdm import tqdm
import json
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Add parent directory to path to import openwakeword
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from openwakeword.model import Model


def evaluate_audio_file(model, audio_path, target_model_name=None):
    """
    评估单个音频文件的唤醒词得分

    Args:
        model: openWakeWord Model 实例
        audio_path: 音频文件路径
        target_model_name: 目标模型名称（如果为 None，使用第一个模型）

    Returns:
        dict: 评估结果
    """
    try:
        # 读取音频
        sr, audio = scipy.io.wavfile.read(audio_path)

        if sr != 16000:
            return {
                'success': False,
                'error': f'Sample rate must be 16000 Hz, got {sr}',
                'path': audio_path
            }

        # 转换为 int16
        if audio.dtype != np.int16:
            audio = audio.astype(np.int16)

        # 如果是多声道，取第一个声道
        if len(audio.shape) > 1:
            audio = audio[:, 0]

        # 重置模型状态
        model.reset()

        # 以 1280 样本为单位进行预测
        chunk_size = 1280
        all_predictions = defaultdict(list)

        for i in range(0, len(audio), chunk_size):
            chunk = audio[i:i+chunk_size]

            # 如果最后一块不足 chunk_size，填充
            if len(chunk) < chunk_size:
                chunk = np.pad(chunk, (0, chunk_size - len(chunk)), mode='constant')

            predictions = model.predict(chunk)

            for model_name, score in predictions.items():
                all_predictions[model_name].append(score)

        # 计算统计信息
        result = {
            'success': True,
            'path': audio_path,
            'duration': len(audio) / sr,
            'predictions': {}
        }

        for model_name, scores in all_predictions.items():
            result['predictions'][model_name] = {
                'max_score': float(np.max(scores)),
                'mean_score': float(np.mean(scores)),
                'median_score': float(np.median(scores)),
                'std_score': float(np.std(scores)),
                'scores': scores  # 保留完整分数用于分析
            }

        return result

    except Exception as e:
        return {
            'success': False,
            'error': str(e),
            'path': audio_path
        }


def evaluate_directory(model, directory, target_model_name=None, max_samples=None,
                       sample_type="unknown", pattern="*.wav"):
    """
    评估目录中的所有样本

    Args:
        model: openWakeWord Model 实例
        directory: 样本目录
        target_model_name: 目标模型名称
        max_samples: 最大评估样本数（用于快速测试）
        sample_type: 样本类型（train/test/recorded）
        pattern: 文件匹配模式

    Returns:
        dict: 评估统计信息
    """
    directory_path = Path(directory)
    audio_files = list(directory_path.glob(pattern))

    if not audio_files:
        print(f"Warning: No audio files found in {directory}")
        return None

    if max_samples:
        audio_files = audio_files[:max_samples]

    print(f"\n评估 {sample_type} 样本:")
    print(f"  目录: {directory}")
    print(f"  样本数: {len(audio_files)}")

    results = []
    failed = 0

    for audio_file in tqdm(audio_files, desc=f"处理 {sample_type}"):
        result = evaluate_audio_file(model, str(audio_file), target_model_name)
        results.append(result)

        if not result['success']:
            failed += 1

    # 计算统计信息
    stats = {
        'type': sample_type,
        'directory': directory,
        'total': len(audio_files),
        'success': len(audio_files) - failed,
        'failed': failed,
        'results': results
    }

    # 按类型分类样本（TTS vs 录制）
    tts_results = [r for r in results if r['success'] and 'recorded_' not in Path(r['path']).name]
    recorded_results = [r for r in results if r['success'] and 'recorded_' in Path(r['path']).name]

    stats['tts_count'] = len(tts_results)
    stats['recorded_count'] = len(recorded_results)

    return stats


def analyze_results(stats_list, target_model_name, output_dir=None):
    """
    分析评估结果并生成报告

    Args:
        stats_list: 评估统计列表
        target_model_name: 目标模型名称
        output_dir: 输出目录（用于保存图表）
    """
    print("\n" + "=" * 70)
    print("📊 评估结果分析")
    print("=" * 70)

    for stats in stats_list:
        if not stats:
            continue

        sample_type = stats['type']
        results = [r for r in stats['results'] if r['success']]

        if not results:
            print(f"\n{sample_type}: 没有有效结果")
            continue

        # 分离 TTS 和录制样本
        tts_results = [r for r in results if 'recorded_' not in Path(r['path']).name]
        recorded_results = [r for r in results if 'recorded_' in Path(r['path']).name]

        print(f"\n【{sample_type.upper()}】")
        print(f"总样本: {stats['total']}, 成功: {stats['success']}, 失败: {stats['failed']}")
        print(f"  TTS 样本: {len(tts_results)}")
        print(f"  录制样本: {len(recorded_results)}")

        # 分析每种类型
        for label, sample_results in [("TTS样本", tts_results), ("录制样本", recorded_results)]:
            if not sample_results:
                continue

            # 提取目标模型的得分
            max_scores = []
            mean_scores = []

            for r in sample_results:
                if target_model_name in r['predictions']:
                    max_scores.append(r['predictions'][target_model_name]['max_score'])
                    mean_scores.append(r['predictions'][target_model_name]['mean_score'])

            if not max_scores:
                print(f"\n  {label}: 没有找到模型 '{target_model_name}' 的预测")
                continue

            # 计算统计数据
            max_scores = np.array(max_scores)
            mean_scores = np.array(mean_scores)

            # 计算激活率（不同阈值）
            thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
            activation_rates = {}
            for thresh in thresholds:
                activation_rates[thresh] = np.sum(max_scores >= thresh) / len(max_scores) * 100

            print(f"\n  {label} ({len(sample_results)} 个):")
            print(f"    最大得分:")
            print(f"      均值: {np.mean(max_scores):.4f} ± {np.std(max_scores):.4f}")
            print(f"      中位数: {np.median(max_scores):.4f}")
            print(f"      范围: [{np.min(max_scores):.4f}, {np.max(max_scores):.4f}]")
            print(f"    平均得分:")
            print(f"      均值: {np.mean(mean_scores):.4f} ± {np.std(mean_scores):.4f}")

            print(f"    激活率 (最大得分 >= 阈值):")
            for thresh in thresholds:
                print(f"      ≥ {thresh}: {activation_rates[thresh]:.1f}%")

            # 找出低分样本（可能有问题）
            low_score_threshold = 0.3
            low_score_samples = [r for r in sample_results
                                if r['predictions'][target_model_name]['max_score'] < low_score_threshold]

            if low_score_samples:
                print(f"\n    ⚠️  低分样本 (< {low_score_threshold}): {len(low_score_samples)} 个")
                print(f"    前 5 个低分样本:")
                sorted_low = sorted(low_score_samples,
                                   key=lambda x: x['predictions'][target_model_name]['max_score'])
                for i, r in enumerate(sorted_low[:5], 1):
                    score = r['predictions'][target_model_name]['max_score']
                    filename = Path(r['path']).name
                    print(f"      {i}. {filename}: {score:.4f}")

        # 对比 TTS vs 录制样本
        if tts_results and recorded_results:
            tts_max = [r['predictions'][target_model_name]['max_score']
                      for r in tts_results if target_model_name in r['predictions']]
            rec_max = [r['predictions'][target_model_name]['max_score']
                      for r in recorded_results if target_model_name in r['predictions']]

            print(f"\n  对比分析:")
            print(f"    TTS 样本平均得分: {np.mean(tts_max):.4f}")
            print(f"    录制样本平均得分: {np.mean(rec_max):.4f}")
            print(f"    差异: {np.mean(rec_max) - np.mean(tts_max):.4f}")

            if np.mean(rec_max) < np.mean(tts_max):
                print(f"    ⚠️  录制样本得分低于 TTS 样本！")
                print(f"        可能原因:")
                print(f"        - 录制样本权重不足")
                print(f"        - 录制质量问题")
                print(f"        - 样本多样性不足")

    # 生成图表
    if output_dir:
        generate_plots(stats_list, target_model_name, output_dir)


def generate_plots(stats_list, target_model_name, output_dir):
    """生成可视化图表"""
    os.makedirs(output_dir, exist_ok=True)

    for stats in stats_list:
        if not stats:
            continue

        sample_type = stats['type']
        results = [r for r in stats['results'] if r['success']]

        if not results:
            continue

        # 分离 TTS 和录制样本
        tts_results = [r for r in results if 'recorded_' not in Path(r['path']).name]
        recorded_results = [r for r in results if 'recorded_' in Path(r['path']).name]

        # 提取得分
        tts_scores = [r['predictions'][target_model_name]['max_score']
                     for r in tts_results if target_model_name in r['predictions']]
        rec_scores = [r['predictions'][target_model_name]['max_score']
                     for r in recorded_results if target_model_name in r['predictions']]

        if not tts_scores and not rec_scores:
            continue

        # 创建对比图
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f'{sample_type.upper()} - 得分分布', fontsize=16)

        # 直方图 - TTS
        if tts_scores:
            axes[0, 0].hist(tts_scores, bins=50, alpha=0.7, color='blue', edgecolor='black')
            axes[0, 0].axvline(np.mean(tts_scores), color='red', linestyle='--',
                              label=f'Mean: {np.mean(tts_scores):.3f}')
            axes[0, 0].axvline(0.5, color='green', linestyle='--', label='Threshold: 0.5')
            axes[0, 0].set_xlabel('Max Score')
            axes[0, 0].set_ylabel('Frequency')
            axes[0, 0].set_title(f'TTS Samples (n={len(tts_scores)})')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)

        # 直方图 - 录制
        if rec_scores:
            axes[0, 1].hist(rec_scores, bins=30, alpha=0.7, color='orange', edgecolor='black')
            axes[0, 1].axvline(np.mean(rec_scores), color='red', linestyle='--',
                              label=f'Mean: {np.mean(rec_scores):.3f}')
            axes[0, 1].axvline(0.5, color='green', linestyle='--', label='Threshold: 0.5')
            axes[0, 1].set_xlabel('Max Score')
            axes[0, 1].set_ylabel('Frequency')
            axes[0, 1].set_title(f'Recorded Samples (n={len(rec_scores)})')
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)

        # 箱线图对比
        if tts_scores or rec_scores:
            data_to_plot = []
            labels = []
            if tts_scores:
                data_to_plot.append(tts_scores)
                labels.append('TTS')
            if rec_scores:
                data_to_plot.append(rec_scores)
                labels.append('Recorded')

            bp = axes[1, 0].boxplot(data_to_plot, labels=labels, patch_artist=True)
            for patch, color in zip(bp['boxes'], ['lightblue', 'lightyellow']):
                patch.set_facecolor(color)
            axes[1, 0].axhline(0.5, color='green', linestyle='--', label='Threshold: 0.5')
            axes[1, 0].set_ylabel('Max Score')
            axes[1, 0].set_title('Score Comparison')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)

        # CDF 曲线
        if tts_scores:
            sorted_tts = np.sort(tts_scores)
            cdf_tts = np.arange(1, len(sorted_tts) + 1) / len(sorted_tts)
            axes[1, 1].plot(sorted_tts, cdf_tts, label='TTS', linewidth=2)

        if rec_scores:
            sorted_rec = np.sort(rec_scores)
            cdf_rec = np.arange(1, len(sorted_rec) + 1) / len(sorted_rec)
            axes[1, 1].plot(sorted_rec, cdf_rec, label='Recorded', linewidth=2)

        axes[1, 1].axvline(0.5, color='green', linestyle='--', label='Threshold: 0.5')
        axes[1, 1].set_xlabel('Max Score')
        axes[1, 1].set_ylabel('Cumulative Probability')
        axes[1, 1].set_title('Cumulative Distribution')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        output_path = os.path.join(output_dir, f'evaluation_{sample_type}.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"\n  图表已保存: {output_path}")


def save_detailed_report(stats_list, target_model_name, output_file):
    """保存详细的 JSON 报告"""
    report = {
        'model': target_model_name,
        'datasets': []
    }

    for stats in stats_list:
        if not stats:
            continue

        # 简化结果（移除完整的得分数组）
        simplified_results = []
        for r in stats['results']:
            if r['success']:
                simplified_r = {
                    'path': r['path'],
                    'filename': Path(r['path']).name,
                    'duration': r['duration'],
                    'is_recorded': 'recorded_' in Path(r['path']).name
                }

                if target_model_name in r['predictions']:
                    pred = r['predictions'][target_model_name]
                    simplified_r['scores'] = {
                        'max': pred['max_score'],
                        'mean': pred['mean_score'],
                        'median': pred['median_score'],
                        'std': pred['std_score']
                    }

                simplified_results.append(simplified_r)

        dataset_report = {
            'type': stats['type'],
            'directory': stats['directory'],
            'total_samples': stats['total'],
            'tts_samples': stats['tts_count'],
            'recorded_samples': stats['recorded_count'],
            'results': simplified_results
        }

        report['datasets'].append(dataset_report)

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\n详细报告已保存: {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description="评估训练好的唤醒词模型",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 评估训练集和测试集
  python evaluate_samples.py \\
      --model_path ../../my_custom_model/erick.onnx \\
      --train_dir ~/Downloads/erick/positive_train \\
      --test_dir ~/Downloads/erick/positive_test \\
      --output_dir ./evaluation_results

  # 快速测试（每个目录只评估 100 个样本）
  python evaluate_samples.py \\
      --model_path ../../my_custom_model/erick.onnx \\
      --train_dir ~/Downloads/erick/positive_train \\
      --test_dir ~/Downloads/erick/positive_test \\
      --max_samples 100

  # 只评估训练集
  python evaluate_samples.py \\
      --model_path ../../my_custom_model/erick.onnx \\
      --train_dir ~/Downloads/erick/positive_train
        """
    )

    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="训练好的模型路径 (.onnx 或 .tflite)"
    )

    parser.add_argument(
        "--train_dir",
        type=str,
        default=None,
        help="训练样本目录"
    )

    parser.add_argument(
        "--test_dir",
        type=str,
        default=None,
        help="测试样本目录"
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="./evaluation_results",
        help="输出目录（用于保存报告和图表）"
    )

    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="每个目录最大评估样本数（用于快速测试）"
    )

    parser.add_argument(
        "--inference_framework",
        type=str,
        default="onnx",
        choices=["onnx", "tflite"],
        help="推理框架（默认: onnx）"
    )

    args = parser.parse_args()

    # 检查输入
    if not args.train_dir and not args.test_dir:
        print("Error: 至少需要指定 --train_dir 或 --test_dir")
        return

    if not os.path.exists(args.model_path):
        print(f"Error: 模型文件不存在: {args.model_path}")
        return

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    print("\n" + "=" * 70)
    print("🔍 唤醒词模型评估工具")
    print("=" * 70)
    print(f"\n模型: {args.model_path}")
    print(f"推理框架: {args.inference_framework}")

    # 加载模型
    print("\n正在加载模型...")
    model = Model(
        wakeword_models=[args.model_path],
        inference_framework=args.inference_framework
    )

    # 获取模型名称
    model_names = list(model.models.keys())
    target_model_name = model_names[0]
    print(f"目标模型: {target_model_name}")

    # 评估各个目录
    stats_list = []

    if args.train_dir:
        stats = evaluate_directory(
            model, args.train_dir, target_model_name,
            max_samples=args.max_samples,
            sample_type="train"
        )
        stats_list.append(stats)

    if args.test_dir:
        stats = evaluate_directory(
            model, args.test_dir, target_model_name,
            max_samples=args.max_samples,
            sample_type="test"
        )
        stats_list.append(stats)

    # 分析结果
    analyze_results(stats_list, target_model_name, args.output_dir)

    # 保存详细报告
    report_file = os.path.join(args.output_dir, 'evaluation_report.json')
    save_detailed_report(stats_list, target_model_name, report_file)

    print("\n" + "=" * 70)
    print("✓ 评估完成！")
    print("=" * 70)
    print(f"\n输出目录: {args.output_dir}")
    print(f"  - evaluation_report.json: 详细的 JSON 报告")
    print(f"  - evaluation_train.png: 训练集可视化")
    print(f"  - evaluation_test.png: 测试集可视化")


if __name__ == "__main__":
    main()
