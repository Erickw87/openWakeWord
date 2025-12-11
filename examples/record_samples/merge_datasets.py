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
Merge recorded samples with TTS-generated samples for training.

This script integrates custom recorded samples into the training dataset
by copying them to the training directory with appropriate weighting.
"""

import argparse
import os
import shutil
from pathlib import Path
from tqdm import tqdm
import random


def merge_datasets(
    tts_dir,
    recorded_dir,
    output_dir=None,
    weight=5,
    max_recorded_samples=None,
    copy_tts=False,
    random_seed=42
):
    """
    合并 TTS 样本和录制样本

    Args:
        tts_dir (str): TTS 样本目录
        recorded_dir (str): 录制样本目录
        output_dir (str): 输出目录（None 则直接添加到 tts_dir）
        weight (int): 录制样本权重（每个样本复制次数）
        max_recorded_samples (int): 最大录制样本数（None 则全部使用）
        copy_tts (bool): 是否复制 TTS 样本（当使用独立输出目录时）
        random_seed (int): 随机种子

    Returns:
        dict: 合并统计信息
    """
    random.seed(random_seed)

    # 验证输入目录
    if not os.path.exists(tts_dir):
        raise ValueError(f"TTS 目录不存在: {tts_dir}")

    if not os.path.exists(recorded_dir):
        raise ValueError(f"录制样本目录不存在: {recorded_dir}")

    # 确定输出目录
    if output_dir is None:
        output_dir = tts_dir
        copy_tts = False  # No need to copy if output is same as input
    else:
        os.makedirs(output_dir, exist_ok=True)

    # 获取文件列表
    tts_files = list(Path(tts_dir).glob("*.wav"))
    recorded_files = list(Path(recorded_dir).glob("*.wav"))

    if not recorded_files:
        raise ValueError(f"录制样本目录为空: {recorded_dir}")

    # 限制录制样本数量
    if max_recorded_samples and len(recorded_files) > max_recorded_samples:
        recorded_files = random.sample(recorded_files, max_recorded_samples)

    print(f"\n数据集信息:")
    print(f"  TTS 样本: {len(tts_files)}")
    print(f"  录制样本: {len(recorded_files)}")
    print(f"  录制样本权重: {weight}x")
    print(f"  录制样本总数（加权后）: {len(recorded_files) * weight}")
    print(f"  最终训练集大小: {len(tts_files) + len(recorded_files) * weight}")
    print(f"  录制样本占比: {len(recorded_files) * weight / (len(tts_files) + len(recorded_files) * weight) * 100:.2f}%")
    print(f"\n输出目录: {output_dir}\n")

    stats = {
        'tts_files': len(tts_files),
        'recorded_files': len(recorded_files),
        'weight': weight,
        'total_recorded_weighted': len(recorded_files) * weight,
        'total_final': len(tts_files) + len(recorded_files) * weight,
        'copied_files': 0
    }

    # 复制 TTS 样本（如果需要）
    if copy_tts and output_dir != tts_dir:
        print("复制 TTS 样本...")
        for tts_file in tqdm(tts_files, desc="TTS 样本"):
            dest = os.path.join(output_dir, tts_file.name)
            if not os.path.exists(dest):
                shutil.copy2(tts_file, dest)
                stats['copied_files'] += 1

    # 复制录制样本（带权重）
    print(f"\n复制录制样本（每个 {weight} 次）...")
    for recorded_file in tqdm(recorded_files, desc="录制样本"):
        base_name = recorded_file.stem
        ext = recorded_file.suffix

        for i in range(weight):
            # 生成唯一文件名
            if weight == 1:
                dest_name = f"recorded_{base_name}{ext}"
            else:
                dest_name = f"recorded_{base_name}_copy{i+1:02d}{ext}"

            dest_path = os.path.join(output_dir, dest_name)

            # 复制文件
            shutil.copy2(recorded_file, dest_path)
            stats['copied_files'] += 1

    return stats


def create_symlinks(
    tts_dir,
    recorded_dir,
    output_dir,
    weight=5,
    max_recorded_samples=None,
    random_seed=42
):
    """
    创建符号链接而不是复制文件（节省磁盘空间）

    Note: 符号链接在某些训练脚本中可能不工作
    """
    random.seed(random_seed)

    os.makedirs(output_dir, exist_ok=True)

    tts_files = list(Path(tts_dir).glob("*.wav"))
    recorded_files = list(Path(recorded_dir).glob("*.wav"))

    if max_recorded_samples and len(recorded_files) > max_recorded_samples:
        recorded_files = random.sample(recorded_files, max_recorded_samples)

    print(f"\n创建符号链接...")
    print(f"  TTS 样本: {len(tts_files)}")
    print(f"  录制样本: {len(recorded_files)} x {weight}")
    print(f"  输出: {output_dir}\n")

    # Link TTS files
    print("链接 TTS 样本...")
    for tts_file in tqdm(tts_files):
        link_path = os.path.join(output_dir, tts_file.name)
        if not os.path.exists(link_path):
            os.symlink(os.path.abspath(tts_file), link_path)

    # Link recorded files with weight
    print("\n链接录制样本...")
    for recorded_file in tqdm(recorded_files):
        base_name = recorded_file.stem
        ext = recorded_file.suffix

        for i in range(weight):
            if weight == 1:
                link_name = f"recorded_{base_name}{ext}"
            else:
                link_name = f"recorded_{base_name}_copy{i+1:02d}{ext}"

            link_path = os.path.join(output_dir, link_name)
            if not os.path.exists(link_path):
                os.symlink(os.path.abspath(recorded_file), link_path)

    print(f"\n✓ 符号链接创建完成")


def main():
    parser = argparse.ArgumentParser(
        description="合并 TTS 样本和录制样本用于训练",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 直接添加到 TTS 训练目录（推荐）
  python merge_datasets.py \\
      --tts_dir ../../my_custom_model/erick/positive_train \\
      --recorded_dir ../../my_custom_model/erick/recorded_samples/processed \\
      --weight 5

  # 创建新的混合数据集目录
  python merge_datasets.py \\
      --tts_dir ../../my_custom_model/erick/positive_train \\
      --recorded_dir ../../my_custom_model/erick/recorded_samples/processed \\
      --output_dir ../../my_custom_model/erick/positive_train_mixed \\
      --weight 3 \\
      --copy_tts

  # 限制录制样本数量
  python merge_datasets.py \\
      --tts_dir ../../my_custom_model/erick/positive_train \\
      --recorded_dir ../../my_custom_model/erick/recorded_samples/processed \\
      --weight 10 \\
      --max_recorded_samples 50

  # 使用符号链接（节省空间，但可能不兼容某些训练脚本）
  python merge_datasets.py \\
      --tts_dir ../../my_custom_model/erick/positive_train \\
      --recorded_dir ../../my_custom_model/erick/recorded_samples/processed \\
      --output_dir ../../my_custom_model/erick/positive_train_linked \\
      --use_symlinks \\
      --weight 5
        """
    )

    parser.add_argument(
        "--tts_dir",
        type=str,
        required=True,
        help="TTS 样本目录"
    )

    parser.add_argument(
        "--recorded_dir",
        type=str,
        required=True,
        help="录制样本目录（已处理）"
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="输出目录（默认: 直接添加到 tts_dir）"
    )

    parser.add_argument(
        "--weight",
        type=int,
        default=5,
        help="录制样本权重，每个样本复制次数（默认: 5）"
    )

    parser.add_argument(
        "--max_recorded_samples",
        type=int,
        default=None,
        help="最大录制样本数（默认: 全部使用）"
    )

    parser.add_argument(
        "--copy_tts",
        action="store_true",
        help="复制 TTS 样本到输出目录（仅当使用独立输出目录时需要）"
    )

    parser.add_argument(
        "--use_symlinks",
        action="store_true",
        help="使用符号链接而非复制文件（节省空间，需要 output_dir）"
    )

    parser.add_argument(
        "--random_seed",
        type=int,
        default=42,
        help="随机种子（用于选择录制样本，默认: 42）"
    )

    args = parser.parse_args()

    print("\n" + "=" * 70)
    print("🔀 数据集合并工具")
    print("=" * 70)

    if args.use_symlinks:
        if not args.output_dir:
            print("Error: --use_symlinks 需要指定 --output_dir")
            return

        create_symlinks(
            args.tts_dir,
            args.recorded_dir,
            args.output_dir,
            weight=args.weight,
            max_recorded_samples=args.max_recorded_samples,
            random_seed=args.random_seed
        )
    else:
        stats = merge_datasets(
            args.tts_dir,
            args.recorded_dir,
            output_dir=args.output_dir,
            weight=args.weight,
            max_recorded_samples=args.max_recorded_samples,
            copy_tts=args.copy_tts,
            random_seed=args.random_seed
        )

        print("\n" + "=" * 70)
        print("📊 合并统计")
        print("=" * 70)
        print(f"TTS 样本: {stats['tts_files']}")
        print(f"录制样本（原始）: {stats['recorded_files']}")
        print(f"录制样本（加权）: {stats['total_recorded_weighted']}")
        print(f"最终训练集: {stats['total_final']}")
        print(f"复制文件数: {stats['copied_files']}")

        print("\n✓ 数据集合并完成！")

        if args.output_dir and args.output_dir != args.tts_dir:
            print(f"\n下一步:")
            print(f"  修改训练配置中的 positive_train 路径为:")
            print(f"  {args.output_dir}")
        else:
            print(f"\n录制样本已添加到训练目录，可以直接开始训练！")


if __name__ == "__main__":
    main()
