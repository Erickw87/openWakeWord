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
Interactive tool for recording custom wake word samples.

This script helps you record high-quality audio samples of your custom wake word
for training personalized models.
"""

import argparse
import os
import sys
import time
import platform
if platform.system() == "Windows":
    import pyaudiowpatch as pyaudio
else:
    import pyaudio
import numpy as np
import scipy.io.wavfile
from datetime import datetime


def countdown(seconds, message=""):
    """
    Display a countdown timer with millisecond precision.

    Args:
        seconds (float): Countdown duration in seconds (支持小数，如 0.5 = 500ms)
        message (str): Message to display before countdown
    """
    if seconds >= 1:
        # 秒级倒计时
        for i in range(int(seconds), 0, -1):
            sys.stdout.write(f"\r{message}{i} 秒...")
            sys.stdout.flush()
            time.sleep(1)
        # 处理小数部分
        remaining = seconds - int(seconds)
        if remaining > 0:
            time.sleep(remaining)
    else:
        # 毫秒级倒计时（< 1秒）
        ms = int(seconds * 1000)
        sys.stdout.write(f"\r{message}{ms} 毫秒...")
        sys.stdout.flush()
        time.sleep(seconds)

    sys.stdout.write(f"\r{message}开始！    \n")
    sys.stdout.flush()


def record_audio(duration, sample_rate=16000, channels=1):
    """
    Record audio from microphone.

    Args:
        duration (float): Recording duration in seconds
        sample_rate (int): Sample rate in Hz
        channels (int): Number of audio channels

    Returns:
        np.ndarray: Recorded audio data
    """
    chunk_size = 1024
    format_type = pyaudio.paInt16

    audio = pyaudio.PyAudio()

    try:
        stream = audio.open(
            format=format_type,
            channels=channels,
            rate=sample_rate,
            input=True,
            frames_per_buffer=chunk_size
        )

        print(f"🎤 录制中... ({duration} 秒)")

        frames = []
        num_chunks = int(sample_rate / chunk_size * duration)

        for i in range(num_chunks):
            data = stream.read(chunk_size, exception_on_overflow=False)
            frames.append(np.frombuffer(data, dtype=np.int16))

            # Progress bar
            progress = int((i + 1) / num_chunks * 50)
            sys.stdout.write(f"\r[{'=' * progress}{' ' * (50 - progress)}] {int((i + 1) / num_chunks * 100)}%")
            sys.stdout.flush()

        print("\n✓ 录制完成")

        stream.stop_stream()
        stream.close()

        return np.concatenate(frames)

    finally:
        audio.terminate()


def play_beep(frequency=1000, duration=0.2, sample_rate=16000):
    """Play a beep sound to indicate recording start."""
    try:
        t = np.linspace(0, duration, int(sample_rate * duration))
        beep = (np.sin(2 * np.pi * frequency * t) * 32767 * 0.3).astype(np.int16)

        audio = pyaudio.PyAudio()
        stream = audio.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=sample_rate,
            output=True
        )

        stream.write(beep.tobytes())
        stream.stop_stream()
        stream.close()
        audio.terminate()
    except Exception as e:
        print(f"Warning: Could not play beep: {e}")


def save_audio(audio_data, filepath, sample_rate=16000):
    """Save audio data to WAV file."""
    scipy.io.wavfile.write(filepath, sample_rate, audio_data)


def get_user_choice(prompt, valid_choices, default='s'):
    """
    Get validated user input with default option.

    Args:
        prompt: Prompt message to display
        valid_choices: List of valid input choices
        default: Default choice when user presses Enter (default: 's')

    Returns:
        str: User's choice or default
    """
    while True:
        choice = input(prompt).strip().lower()

        # 如果用户直接回车（空输入），使用默认值
        if choice == '':
            return default

        if choice in valid_choices:
            return choice

        print(f"无效输入，请输入 {'/'.join(valid_choices)} 或直接回车（默认: {default}）")


def main():
    parser = argparse.ArgumentParser(
        description="录制自定义唤醒词样本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 录制 100 个样本，每个 2.5 秒
  python record_samples.py --output_dir ../../my_custom_model/erick/recorded_samples/raw --num_samples 100

  # 录制 50 个样本，每个 3 秒，倒计时 5 秒
  python record_samples.py --output_dir ./raw --num_samples 50 --duration 3.0 --countdown 5

  # 快速录制，倒计时 0.5 秒（500 毫秒）
  python record_samples.py --output_dir ./raw --num_samples 50 --duration 1.5 --countdown 0.5

  # 极速录制，倒计时 0.1 秒（100 毫秒）
  python record_samples.py --output_dir ./raw --num_samples 100 --duration 1.2 --countdown 0.1
        """
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="输出目录（保存录制的音频文件）"
    )

    parser.add_argument(
        "--num_samples",
        type=int,
        default=100,
        help="要录制的样本数量（默认: 100）"
    )

    parser.add_argument(
        "--duration",
        type=float,
        default=2.5,
        help="每个样本的录制时长（秒，默认: 2.5）"
    )

    parser.add_argument(
        "--countdown",
        type=float,
        default=3,
        help="录制前的倒计时（秒，支持小数如 0.5，默认: 3）"
    )

    parser.add_argument(
        "--sample_rate",
        type=int,
        default=16000,
        help="采样率（Hz，默认: 16000）"
    )

    parser.add_argument(
        "--wake_word",
        type=str,
        default="wakeword",
        help="唤醒词名称（用于文件命名，默认: wakeword）"
    )

    parser.add_argument(
        "--no_beep",
        action="store_true",
        help="禁用录制开始提示音"
    )

    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    print("\n" + "=" * 70)
    print("🎙️  自定义唤醒词样本录制工具")
    print("=" * 70)
    print(f"\n配置:")
    print(f"  输出目录: {args.output_dir}")
    print(f"  样本数量: {args.num_samples}")
    print(f"  录制时长: {args.duration} 秒")
    print(f"  倒计时: {args.countdown} 秒")
    print(f"  采样率: {args.sample_rate} Hz")
    print(f"  唤醒词: {args.wake_word}")

    print("\n录制提示:")
    print("  • 在安静的环境中录制")
    print("  • 保持与麦克风适当距离（20-30cm）")
    print("  • 用不同的音调、语速和音量说唤醒词")
    print("  • 倒计时结束后开始说唤醒词")
    print("  • 录制后直接回车即可保存并进入下一个（快速）")
    print("  • 如需重录输入 r，退出输入 q")

    input("\n按 Enter 开始录制...")

    recorded_count = 0
    sample_index = 0

    while recorded_count < args.num_samples:
        sample_index += 1

        print(f"\n{'=' * 70}")
        print(f"样本 {sample_index}/{args.num_samples} (已成功录制: {recorded_count})")
        print(f"{'=' * 70}")

        # Countdown
        countdown(args.countdown, "准备录制，倒计时: ")

        # Play beep
        if not args.no_beep:
            play_beep()

        # Record
        audio_data = record_audio(args.duration, args.sample_rate)

        # Generate filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        filename = f"{args.wake_word}_{timestamp}_{sample_index:04d}.wav"
        filepath = os.path.join(args.output_dir, filename)

        # Preview options
        print(f"\n选项:")
        print(f"  [s] 保存（直接回车默认）")
        print(f"  [r] 重录")
        print(f"  [q] 退出")

        choice = get_user_choice("\n请选择 (s/r/q 或直接回车): ", ['s', 'r', 'q'], default='s')

        if choice == 's':
            save_audio(audio_data, filepath, args.sample_rate)
            recorded_count += 1
            print(f"✓ 已保存: {filename}")
            print(f"进度: {recorded_count}/{args.num_samples} ({recorded_count / args.num_samples * 100:.1f}%)")

        elif choice == 'r':
            print("重新录制此样本...")
            continue

        elif choice == 'q':
            print(f"\n录制已取消。已保存 {recorded_count} 个样本。")
            sys.exit(0)

    print("\n" + "=" * 70)
    print("🎉 录制完成！")
    print("=" * 70)
    print(f"\n成功录制 {recorded_count} 个样本")
    print(f"保存位置: {args.output_dir}")
    print(f"\n下一步:")
    print(f"  1. 使用 trim_silence.py 裁剪静音")
    print(f"  2. 使用 validate_samples.py 检查质量")
    print(f"  3. 使用 merge_datasets.py 整合到训练集")


if __name__ == "__main__":
    main()
