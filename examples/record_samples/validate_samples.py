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
Validate quality of recorded audio samples.

This script checks audio samples for common issues like:
- Incorrect sample rate or format
- Too short or too long duration
- Low energy (possibly silent)
- Clipping or distortion
"""

import argparse
import os
import sys
import numpy as np
import scipy.io.wavfile
from pathlib import Path
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt


def check_audio_quality(audio_path, min_duration=0.3, max_duration=3.0, min_rms=500):
    """
    检查单个音频文件的质量

    Args:
        audio_path (str): 音频文件路径
        min_duration (float): 最小时长（秒）
        max_duration (float): 最大时长（秒）
        min_rms (float): 最小 RMS 能量

    Returns:
        dict: 检查结果
    """
    issues = []
    warnings = []

    try:
        # 读取音频
        sr, audio = scipy.io.wavfile.read(audio_path)

        # Convert to int16 if needed
        if audio.dtype == np.int16:
            audio_float = audio.astype(np.float32)
        else:
            audio_float = audio

        # 检查采样率
        if sr != 16000:
            issues.append(f"采样率错误: {sr} Hz (应为 16000 Hz)")

        # 检查声道数
        if len(audio.shape) > 1:
            issues.append(f"多声道音频: {audio.shape[1]} 声道 (应为单声道)")
            audio_float = audio_float[:, 0]  # Use first channel

        # 检查时长
        duration = len(audio) / sr
        if duration < min_duration:
            issues.append(f"时长过短: {duration:.2f}s < {min_duration}s")
        elif duration > max_duration:
            warnings.append(f"时长较长: {duration:.2f}s > {max_duration}s")

        # 检查能量
        rms = np.sqrt(np.mean(audio_float ** 2))
        if rms < min_rms:
            warnings.append(f"能量较低: RMS={rms:.0f} < {min_rms}")

        # 检查削波
        if audio.dtype == np.int16:
            max_val = np.abs(audio).max()
            if max_val >= 32767:
                warnings.append(f"可能存在削波: max={max_val}")

        # 检查静音
        silence_ratio = np.sum(np.abs(audio_float) < 100) / len(audio)
        if silence_ratio > 0.5:
            warnings.append(f"静音比例高: {silence_ratio*100:.1f}%")

        # 计算统计信息
        stats = {
            'sample_rate': sr,
            'duration': duration,
            'samples': len(audio),
            'channels': 1 if len(audio.shape) == 1 else audio.shape[1],
            'rms': rms,
            'max_amplitude': np.abs(audio).max(),
            'mean_amplitude': np.abs(audio_float).mean(),
            'silence_ratio': silence_ratio,
            'zero_crossings': np.sum(np.diff(np.sign(audio_float)) != 0)
        }

        return {
            'success': True,
            'path': audio_path,
            'issues': issues,
            'warnings': warnings,
            'stats': stats,
            'audio': audio  # For visualization
        }

    except Exception as e:
        return {
            'success': False,
            'path': audio_path,
            'error': str(e)
        }


def plot_waveform(audio, sr, title, output_path):
    """绘制音频波形"""
    plt.figure(figsize=(12, 4))
    time = np.arange(len(audio)) / sr
    plt.plot(time, audio, linewidth=0.5)
    plt.xlabel('时间 (秒)')
    plt.ylabel('振幅')
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=100)
    plt.close()


def validate_directory(
    input_dir,
    min_duration=0.3,
    max_duration=3.0,
    min_rms=500,
    pattern="*.wav",
    plot_dir=None,
    plot_problematic=False
):
    """
    批量验证目录中的音频文件

    Args:
        input_dir (str): 输入目录
        min_duration (float): 最小时长（秒）
        max_duration (float): 最大时长（秒）
        min_rms (float): 最小 RMS 能量
        pattern (str): 文件匹配模式
        plot_dir (str): 图表输出目录（None 则不绘制）
        plot_problematic (bool): 是否只绘制有问题的样本

    Returns:
        dict: 验证统计信息
    """
    input_path = Path(input_dir)
    audio_files = list(input_path.glob(pattern))

    if not audio_files:
        print(f"Error: No audio files found in {input_dir}")
        return None

    print(f"\n找到 {len(audio_files)} 个音频文件")
    print(f"输入目录: {input_dir}")
    print(f"时长范围: {min_duration}s - {max_duration}s")
    print(f"最小 RMS: {min_rms}\n")

    results = []
    issues_count = 0
    warnings_count = 0

    # Create plot directory if needed
    if plot_dir:
        os.makedirs(plot_dir, exist_ok=True)

    for audio_file in tqdm(audio_files, desc="验证音频"):
        result = check_audio_quality(
            str(audio_file),
            min_duration=min_duration,
            max_duration=max_duration,
            min_rms=min_rms
        )

        results.append(result)

        if result['success']:
            if result['issues']:
                issues_count += 1
                print(f"\n❌ 错误: {audio_file.name}")
                for issue in result['issues']:
                    print(f"   {issue}")

            if result['warnings']:
                warnings_count += 1
                if not result['issues']:  # Only print if no critical issues
                    print(f"\n⚠️  警告: {audio_file.name}")
                    for warning in result['warnings']:
                        print(f"   {warning}")

            # Plot waveform if requested
            if plot_dir and (not plot_problematic or result['issues'] or result['warnings']):
                plot_path = os.path.join(plot_dir, f"{audio_file.stem}.png")
                status = "ERROR" if result['issues'] else "WARNING" if result['warnings'] else "OK"
                plot_waveform(
                    result['audio'],
                    result['stats']['sample_rate'],
                    f"{audio_file.name} - {status}",
                    plot_path
                )
        else:
            issues_count += 1
            print(f"\n❌ 读取失败: {audio_file.name}")
            print(f"   {result['error']}")

    # 统计信息
    stats = {
        'total': len(audio_files),
        'success': sum(1 for r in results if r['success']),
        'issues': issues_count,
        'warnings': warnings_count,
        'healthy': len(audio_files) - issues_count - warnings_count,
        'results': results
    }

    # 计算统计数据
    successful_results = [r for r in results if r['success'] and not r['issues']]
    if successful_results:
        durations = [r['stats']['duration'] for r in successful_results]
        rms_values = [r['stats']['rms'] for r in successful_results]

        stats['avg_duration'] = np.mean(durations)
        stats['std_duration'] = np.std(durations)
        stats['min_duration_found'] = np.min(durations)
        stats['max_duration_found'] = np.max(durations)
        stats['avg_rms'] = np.mean(rms_values)
        stats['std_rms'] = np.std(rms_values)

    return stats


def main():
    parser = argparse.ArgumentParser(
        description="验证录制音频样本的质量",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 基本验证
  python validate_samples.py --input_dir ./processed

  # 自定义参数
  python validate_samples.py \\
      --input_dir ../../my_custom_model/erick/recorded_samples/processed \\
      --min_duration 0.5 \\
      --max_duration 2.5 \\
      --min_rms 800

  # 生成波形图
  python validate_samples.py \\
      --input_dir ./processed \\
      --plot_dir ./plots \\
      --plot_problematic
        """
    )

    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="输入目录（包含待验证的音频）"
    )

    parser.add_argument(
        "--min_duration",
        type=float,
        default=0.3,
        help="最小时长（秒，默认: 0.3）"
    )

    parser.add_argument(
        "--max_duration",
        type=float,
        default=3.0,
        help="最大时长（秒，默认: 3.0）"
    )

    parser.add_argument(
        "--min_rms",
        type=float,
        default=500,
        help="最小 RMS 能量（默认: 500）"
    )

    parser.add_argument(
        "--pattern",
        type=str,
        default="*.wav",
        help="文件匹配模式（默认: *.wav）"
    )

    parser.add_argument(
        "--plot_dir",
        type=str,
        default=None,
        help="波形图输出目录（可选）"
    )

    parser.add_argument(
        "--plot_problematic",
        action="store_true",
        help="只绘制有问题的样本"
    )

    args = parser.parse_args()

    print("\n" + "=" * 70)
    print("🔍 音频样本质量验证工具")
    print("=" * 70)

    stats = validate_directory(
        args.input_dir,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
        min_rms=args.min_rms,
        pattern=args.pattern,
        plot_dir=args.plot_dir,
        plot_problematic=args.plot_problematic
    )

    if stats:
        print("\n" + "=" * 70)
        print("📊 验证统计")
        print("=" * 70)
        print(f"总文件数: {stats['total']}")
        print(f"成功读取: {stats['success']}")
        print(f"有错误: {stats['issues']} ({stats['issues']/stats['total']*100:.1f}%)")
        print(f"有警告: {stats['warnings']} ({stats['warnings']/stats['total']*100:.1f}%)")
        print(f"健康: {stats['healthy']} ({stats['healthy']/stats['total']*100:.1f}%)")

        if 'avg_duration' in stats:
            print(f"\n时长统计:")
            print(f"  平均: {stats['avg_duration']:.2f} ± {stats['std_duration']:.2f} 秒")
            print(f"  范围: {stats['min_duration_found']:.2f} - {stats['max_duration_found']:.2f} 秒")

            print(f"\n能量统计:")
            print(f"  平均 RMS: {stats['avg_rms']:.0f} ± {stats['std_rms']:.0f}")

        if stats['issues'] > 0:
            print(f"\n⚠️  发现 {stats['issues']} 个有错误的文件，请检查上述信息")
            print("建议:")
            print("  • 重新录制有错误的样本")
            print("  • 检查麦克风设置和录制环境")
        elif stats['warnings'] > 0:
            print(f"\n⚠️  有 {stats['warnings']} 个文件存在警告")
            print("这些文件可能仍可使用，但建议检查")
        else:
            print("\n✓ 所有样本质量良好！")

        if args.plot_dir:
            print(f"\n波形图已保存到: {args.plot_dir}")


if __name__ == "__main__":
    main()
