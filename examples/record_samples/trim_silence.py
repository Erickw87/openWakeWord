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
Trim silence from recorded audio samples using Silero VAD.

This script uses the same VAD (Voice Activity Detection) logic as openWakeWord
to ensure consistency with the training pipeline.
"""

import argparse
import os
import sys
import numpy as np
import scipy.io.wavfile
from pathlib import Path
from tqdm import tqdm

# Add parent directory to path to import openwakeword
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from openwakeword.vad import VAD


def trim_silence_with_silero(
    audio_path,
    output_path,
    vad_threshold=0.5,
    frame_size=480,
    padding_ms=100,
    min_speech_duration_ms=200,
    max_duration_s=3.0
):
    """
    使用 Silero VAD 裁剪音频前后的静音部分

    Args:
        audio_path (str): 输入音频路径
        output_path (str): 输出音频路径
        vad_threshold (float): VAD 阈值（0-1），越高越严格
        frame_size (int): VAD 帧大小（样本数），默认 480 (30ms @ 16kHz)
        padding_ms (int): 在语音前后保留的填充时间（毫秒）
        min_speech_duration_ms (int): 最小语音时长（毫秒），低于此值认为无效
        max_duration_s (float): 最大保留时长（秒）

    Returns:
        dict: 处理结果统计信息
    """
    try:
        # 1. 读取音频
        sr, audio = scipy.io.wavfile.read(audio_path)

        if sr != 16000:
            return {
                'success': False,
                'error': f'Sample rate must be 16000 Hz, got {sr} Hz',
                'input_path': audio_path
            }

        # Convert to int16 if needed
        if audio.dtype != np.int16:
            audio = audio.astype(np.int16)

        original_duration = len(audio) / sr

        # 2. 初始化 VAD
        vad = VAD()

        # 3. 逐帧检测语音
        speech_frames = []
        vad_scores = []

        for i in range(0, len(audio), frame_size):
            frame = audio[i:i+frame_size]

            # 填充最后一帧
            if len(frame) < frame_size:
                frame = np.pad(frame, (0, frame_size - len(frame)), mode='constant')

            score = vad.predict(frame, frame_size=frame_size)
            vad_scores.append(score)
            speech_frames.append(score >= vad_threshold)

        # 4. 找到第一个和最后一个语音帧
        speech_indices = [i for i, is_speech in enumerate(speech_frames) if is_speech]

        if not speech_indices:
            return {
                'success': False,
                'error': 'No speech detected',
                'input_path': audio_path,
                'max_vad_score': max(vad_scores) if vad_scores else 0.0
            }

        start_frame = speech_indices[0]
        end_frame = speech_indices[-1] + 1

        # 5. 检查语音时长
        speech_duration_ms = (end_frame - start_frame) * frame_size / sr * 1000

        if speech_duration_ms < min_speech_duration_ms:
            return {
                'success': False,
                'error': f'Speech too short: {speech_duration_ms:.0f}ms < {min_speech_duration_ms}ms',
                'input_path': audio_path,
                'speech_duration_ms': speech_duration_ms
            }

        # 6. 添加填充
        padding_samples = int(padding_ms * sr / 1000)
        start_sample = max(0, start_frame * frame_size - padding_samples)
        end_sample = min(len(audio), end_frame * frame_size + padding_samples)

        # 7. 检查最大时长
        trimmed_duration = (end_sample - start_sample) / sr
        if trimmed_duration > max_duration_s:
            # 从中心裁剪到最大时长
            center = (start_sample + end_sample) // 2
            half_samples = int(max_duration_s * sr / 2)
            start_sample = max(0, center - half_samples)
            end_sample = min(len(audio), center + half_samples)

        # 8. 裁剪并保存
        trimmed_audio = audio[start_sample:end_sample]
        final_duration = len(trimmed_audio) / sr

        # Create output directory if needed
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        scipy.io.wavfile.write(output_path, sr, trimmed_audio)

        return {
            'success': True,
            'input_path': audio_path,
            'output_path': output_path,
            'original_duration': original_duration,
            'final_duration': final_duration,
            'reduction_percent': (1 - final_duration / original_duration) * 100,
            'speech_frames': len(speech_indices),
            'total_frames': len(speech_frames),
            'avg_vad_score': np.mean(vad_scores)
        }

    except Exception as e:
        return {
            'success': False,
            'error': str(e),
            'input_path': audio_path
        }


def process_directory(
    input_dir,
    output_dir,
    vad_threshold=0.5,
    frame_size=480,
    padding_ms=100,
    min_speech_duration_ms=200,
    max_duration_s=3.0,
    pattern="*.wav"
):
    """
    批量处理目录中的音频文件

    Args:
        input_dir (str): 输入目录
        output_dir (str): 输出目录
        ... (其他参数同 trim_silence_with_silero)
        pattern (str): 文件匹配模式

    Returns:
        dict: 处理统计信息
    """
    input_path = Path(input_dir)
    audio_files = list(input_path.glob(pattern))

    if not audio_files:
        print(f"Error: No audio files found in {input_dir}")
        return None

    print(f"\n找到 {len(audio_files)} 个音频文件")
    print(f"输入目录: {input_dir}")
    print(f"输出目录: {output_dir}")
    print(f"VAD 阈值: {vad_threshold}")
    print(f"填充: {padding_ms}ms")
    print(f"最小语音时长: {min_speech_duration_ms}ms")
    print(f"最大保留时长: {max_duration_s}s\n")

    results = []
    successful = 0
    failed = 0

    for audio_file in tqdm(audio_files, desc="处理音频"):
        output_path = os.path.join(output_dir, audio_file.name)

        result = trim_silence_with_silero(
            str(audio_file),
            output_path,
            vad_threshold=vad_threshold,
            frame_size=frame_size,
            padding_ms=padding_ms,
            min_speech_duration_ms=min_speech_duration_ms,
            max_duration_s=max_duration_s
        )

        results.append(result)

        if result['success']:
            successful += 1
        else:
            failed += 1
            print(f"\n⚠️  失败: {audio_file.name}")
            print(f"   原因: {result['error']}")

    # 统计信息
    stats = {
        'total': len(audio_files),
        'successful': successful,
        'failed': failed,
        'results': results
    }

    # 计算平均值
    if successful > 0:
        successful_results = [r for r in results if r['success']]
        stats['avg_original_duration'] = np.mean([r['original_duration'] for r in successful_results])
        stats['avg_final_duration'] = np.mean([r['final_duration'] for r in successful_results])
        stats['avg_reduction_percent'] = np.mean([r['reduction_percent'] for r in successful_results])

    return stats


def main():
    parser = argparse.ArgumentParser(
        description="使用 Silero VAD 裁剪音频静音部分",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 基本用法
  python trim_silence.py --input_dir ./raw --output_dir ./processed

  # 自定义参数
  python trim_silence.py \\
      --input_dir ../../my_custom_model/erick/recorded_samples/raw \\
      --output_dir ../../my_custom_model/erick/recorded_samples/processed \\
      --vad_threshold 0.6 \\
      --padding_ms 150

  # 更严格的裁剪
  python trim_silence.py \\
      --input_dir ./raw \\
      --output_dir ./processed \\
      --vad_threshold 0.7 \\
      --padding_ms 50 \\
      --min_speech_duration_ms 300
        """
    )

    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="输入目录（包含原始录音）"
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="输出目录（保存处理后的音频）"
    )

    parser.add_argument(
        "--vad_threshold",
        type=float,
        default=0.5,
        help="VAD 阈值（0-1，默认: 0.5），越高越严格"
    )

    parser.add_argument(
        "--frame_size",
        type=int,
        default=480,
        help="VAD 帧大小（样本数，默认: 480 = 30ms @ 16kHz）"
    )

    parser.add_argument(
        "--padding_ms",
        type=int,
        default=100,
        help="语音前后填充时间（毫秒，默认: 100）"
    )

    parser.add_argument(
        "--min_speech_duration_ms",
        type=int,
        default=200,
        help="最小语音时长（毫秒，默认: 200），低于此值会被拒绝"
    )

    parser.add_argument(
        "--max_duration_s",
        type=float,
        default=3.0,
        help="最大保留时长（秒，默认: 3.0），超出会从中心裁剪"
    )

    parser.add_argument(
        "--pattern",
        type=str,
        default="*.wav",
        help="文件匹配模式（默认: *.wav）"
    )

    args = parser.parse_args()

    print("\n" + "=" * 70)
    print("✂️  音频静音裁剪工具 (使用 Silero VAD)")
    print("=" * 70)

    stats = process_directory(
        args.input_dir,
        args.output_dir,
        vad_threshold=args.vad_threshold,
        frame_size=args.frame_size,
        padding_ms=args.padding_ms,
        min_speech_duration_ms=args.min_speech_duration_ms,
        max_duration_s=args.max_duration_s,
        pattern=args.pattern
    )

    if stats:
        print("\n" + "=" * 70)
        print("📊 处理统计")
        print("=" * 70)
        print(f"总文件数: {stats['total']}")
        print(f"成功: {stats['successful']} ({stats['successful']/stats['total']*100:.1f}%)")
        print(f"失败: {stats['failed']} ({stats['failed']/stats['total']*100:.1f}%)")

        if stats['successful'] > 0:
            print(f"\n平均原始时长: {stats['avg_original_duration']:.2f} 秒")
            print(f"平均处理后时长: {stats['avg_final_duration']:.2f} 秒")
            print(f"平均缩减: {stats['avg_reduction_percent']:.1f}%")

        print(f"\n✓ 处理完成！")
        print(f"输出目录: {args.output_dir}")

        if stats['failed'] > 0:
            print(f"\n⚠️  有 {stats['failed']} 个文件处理失败，请检查上述错误信息")


if __name__ == "__main__":
    main()
