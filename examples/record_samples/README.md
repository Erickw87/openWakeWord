# 自定义唤醒词样本录制工具

这个工具集用于录制、处理和整合自定义唤醒词音频样本，以提高 openWakeWord 模型的个性化识别效果。

## 📋 目录

- [功能概述](#功能概述)
- [快速开始](#快速开始)
- [详细使用](#详细使用)
- [工作流程](#工作流程)
- [最佳实践](#最佳实践)
- [常见问题](#常见问题)

## 功能概述

### 工具列表

| 工具 | 功能 | 输入 | 输出 |
|-----|------|------|------|
| **record_samples.py** | 交互式录制唤醒词样本 | 麦克风输入 | 原始 WAV 文件 |
| **trim_silence.py** | 使用 Silero VAD 裁剪静音 | 原始 WAV | 处理后 WAV |
| **validate_samples.py** | 质量检查和可视化 | 处理后 WAV | 报告和图表 |
| **merge_datasets.py** | 整合到训练集(可能不适用) | TTS + 录制样本 | 合并数据集 |

### 为什么需要录制自定义样本？

- **提高个性化识别**：针对您的声音特征优化
- **增强鲁棒性**：覆盖您的发音习惯和口音
- **真实环境适应**：包含真实麦克风和环境特征
- **补充 TTS 数据**：TTS 无法完美模拟真人声音

## 快速开始

### 前提条件

```bash
# 确保在 openWakeWord 虚拟环境中
source ../../venv/bin/activate

# 安装必要的依赖（应该已安装）
pip install numpy scipy pyaudio tqdm matplotlib
```

### 完整工作流程（5 步）

```bash
cd examples/record_samples

# 1. 录制 100 个样本（约 30-60 分钟）
python record_samples.py \
    --output_dir ../../my_custom_model/erick/recorded_samples/raw \
    --num_samples 50 \
    --wake_word erick

# 根目录运行
python examples/record_samples/record_samples.py \
    --output_dir ./my_custom_model/erick/recorded_samples/raw \
    --num_samples 50 \
    --wake_word erick

# 根目录调整录制参数
python examples/record_samples/record_samples.py \
    --output_dir ./my_custom_model/erick/recorded_samples/raw \
    --num_samples 50 \
    --duration 1.5 \
    --countdown 0.01 \
    --wake_word erick

# 2. 裁剪静音（约 1-2 分钟）
python trim_silence.py \
    --input_dir ../../my_custom_model/erick/recorded_samples/raw \
    --output_dir ../../my_custom_model/erick/recorded_samples/processed

# 根目录运行
python examples/record_samples/trim_silence.py \
    --input_dir ./my_custom_model/erick/recorded_samples/raw \
    --output_dir ./my_custom_model/erick/recorded_samples/processed


# 3. 质量检查（约 1 分钟）
python validate_samples.py \
    --input_dir ../../my_custom_model/erick/recorded_samples/processed

# 根目录运行
python examples/record_samples/validate_samples.py \
    --input_dir ./my_custom_model/erick/recorded_samples/processed


# 4. 整合到训练集（约 1 分钟），可能不适用使用替代方案
python merge_datasets.py \
    --tts_dir ../../my_custom_model/erick/positive_train \
    --recorded_dir ../../my_custom_model/erick/recorded_samples/processed \
    --weight 5

# 4.1. 将大部分录制样本（90%）添加到训练集，具体的见下面一段脚本

# 5. 删除旧的特征文件，强制重新生成
cd /app/my_custom_model/erick
rm -f positive_features_train.npy
rm -f positive_features_test.npy

# 6. 重新训练模型
cd ../..
./train.sh
```

```bash
#!/bin/bash
# 320 个样本随机分配：288 训练 + 32 测试

cd ./processed

# 删除旧的录制样本
echo "清理旧样本..."
rm -f ../../positive_train/recorded_*.wav
rm -f ../../positive_test/recorded_*.wav

# 1. 获取所有文件并随机打乱
echo "随机打乱样本顺序..."
ls *.wav | shuf > shuffled_all.txt

# 2. 计算分割点（10% 用于测试）
total=$(wc -l < shuffled_all.txt)
test_count=$((total / 10))
train_count=$((total - test_count))

echo "总样本数: $total"
echo "训练集样本: $train_count ($(echo "scale=1; $train_count*100/$total" | bc)%)"
echo "测试集样本: $test_count ($(echo "scale=1; $test_count*100/$total" | bc)%)"

# 3. 分离测试集文件列表（前 10%）
head -n $test_count shuffled_all.txt > test_files.txt

# 4. 分离训练集文件列表（后 90%）
tail -n $train_count shuffled_all.txt > train_files.txt

# 5. 处理训练集：每个文件 × 6
echo ""
echo "处理训练集样本（× 6）..."
count=0
while IFS= read -r file; do
  count=$((count + 1))
  for i in {1..6}; do
    cp "$file" "../../positive_train/recorded_${file%.wav}_w${i}.wav"
  done
  if [ $((count % 50)) -eq 0 ]; then
    echo "  已处理 $count / $train_count 个训练样本..."
  fi
done < train_files.txt
echo "✓ 训练集完成: $count 个样本 × 6 = $((count * 6)) 个文件"

# 6. 处理测试集：每个文件 × 4
echo ""
echo "处理测试集样本（× 4）..."
count=0
while IFS= read -r file; do
  count=$((count + 1))
  for i in {1..4}; do
    cp "$file" "../../positive_test/recorded_${file%.wav}_t${i}.wav"
  done
done < test_files.txt
echo "✓ 测试集完成: $count 个样本 × 4 = $((count * 4)) 个文件"

# 7. 验证结果
echo ""
echo "验证结果..."
train_total=$(ls ../../positive_train/recorded_*.wav 2>/dev/null | wc -l)
test_total=$(ls ../../positive_test/recorded_*.wav 2>/dev/null | wc -l)

echo "  训练集录制样本: $train_total (预期: $((train_count * 6)))"
echo "  测试集录制样本: $test_total (预期: $((test_count * 4)))"

if [ $train_total -eq $((train_count * 6)) ] && [ $test_total -eq $((test_count * 4)) ]; then
  echo "✓ 验证通过！"
else
  echo "⚠️  数量不匹配，请检查！"
fi

# 8. 清理临时文件
rm -f shuffled_all.txt train_files.txt test_files.txt

echo ""
echo "完成！接下来执行："
echo "  cd ../.."
echo "  rm -f positive_features_train.npy positive_features_test.npy"
echo "  cd ../.."
echo "  ./train.sh"

```


## 详细使用

### 1. record_samples.py - 录制样本

#### 基本用法

```bash
python record_samples.py \
    --output_dir ./raw \
    --num_samples 100 \
    --duration 2.5 \
    --countdown 3 \
    --wake_word erick
```

#### 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|-----|------|--------|------|
| `--output_dir` | str | **必需** | 输出目录 |
| `--num_samples` | int | 100 | 录制样本数量 |
| `--duration` | float | 2.5 | 每次录制时长（秒） |
| `--countdown` | int | 3 | 录制前倒计时（秒） |
| `--sample_rate` | int | 16000 | 采样率（Hz） |
| `--wake_word` | str | wakeword | 唤醒词名称（用于文件命名） |
| `--no_beep` | flag | False | 禁用录制开始提示音 |

#### 录制提示

**环境要求**：
- 安静的室内环境（避免回声）
- 距离麦克风 20-30cm
- 避免背景噪音（空调、电脑风扇等）

**录制技巧**：
- **变化音调**：用高音、低音、正常音调录制
- **变化语速**：快速、慢速、正常速度
- **变化音量**：大声、小声、正常音量
- **自然发音**：像日常使用时一样说唤醒词
- **分批录制**：可以分多次录制，避免疲劳

**交互提示**：
```
样本 1/100 (已成功录制: 0)
准备录制，倒计时: 3 秒...
🎤 录制中... (2.5 秒)
[==================================================] 100%
✓ 录制完成

选项:
  [s] 保存
  [r] 重录
  [q] 退出

请选择 (s/r/q): s
```

### 2. trim_silence.py - 裁剪静音

#### 基本用法

```bash
python trim_silence.py \
    --input_dir ./raw \
    --output_dir ./processed \
    --vad_threshold 0.5 \
    --padding_ms 100
```

#### 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|-----|------|--------|------|
| `--input_dir` | str | **必需** | 输入目录（原始录音） |
| `--output_dir` | str | **必需** | 输出目录（处理后） |
| `--vad_threshold` | float | 0.5 | VAD 阈值（0-1），越高越严格 |
| `--frame_size` | int | 480 | VAD 帧大小（30ms @ 16kHz） |
| `--padding_ms` | int | 100 | 语音前后填充时间（毫秒） |
| `--min_speech_duration_ms` | int | 200 | 最小语音时长（毫秒） |
| `--max_duration_s` | float | 3.0 | 最大保留时长（秒） |

#### VAD 阈值调整

| 阈值 | 效果 | 适用场景 |
|------|------|---------|
| 0.3-0.4 | 宽松，保留更多音频 | 录音环境安静 |
| 0.5 | 平衡（推荐） | 一般情况 |
| 0.6-0.7 | 严格，积极裁剪 | 录音包含较多静音 |

#### 技术细节

使用 **Silero VAD** 模型（与 openWakeWord 训练流程相同）：
- 基于深度学习的 VAD
- 比传统算法（WebRTC VAD）更准确
- 确保与训练数据处理一致性

### 3. validate_samples.py - 质量检查

#### 基本用法

```bash
python validate_samples.py \
    --input_dir ./processed \
    --min_duration 0.3 \
    --max_duration 3.0 \
    --min_rms 500
```

#### 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|-----|------|--------|------|
| `--input_dir` | str | **必需** | 输入目录 |
| `--min_duration` | float | 0.3 | 最小时长（秒） |
| `--max_duration` | float | 3.0 | 最大时长（秒） |
| `--min_rms` | float | 500 | 最小 RMS 能量 |
| `--plot_dir` | str | None | 波形图输出目录 |
| `--plot_problematic` | flag | False | 只绘制有问题的样本 |

#### 检查项目

| 检查项 | 标准 | 失败处理 |
|-------|------|---------|
| 采样率 | 16000 Hz | 重新录制 |
| 声道数 | 1（单声道） | 重新录制 |
| 时长 | 0.3-3.0 秒 | 警告/重新录制 |
| 能量 | RMS ≥ 500 | 警告 |
| 削波 | 无削波 | 警告 |
| 静音比例 | < 50% | 警告 |

#### 生成波形图

```bash
python validate_samples.py \
    --input_dir ./processed \
    --plot_dir ./plots \
    --plot_problematic
```

### 4. merge_datasets.py - 整合数据集

#### 方案 A：直接添加到训练目录（推荐）

```bash
python merge_datasets.py \
    --tts_dir ../../my_custom_model/erick/positive_train \
    --recorded_dir ../../my_custom_model/erick/recorded_samples/processed \
    --weight 5
```

**优点**：
- 简单直接
- 不需要修改训练配置
- 节省磁盘空间

#### 方案 B：创建独立混合目录

```bash
python merge_datasets.py \
    --tts_dir ../../my_custom_model/erick/positive_train \
    --recorded_dir ../../my_custom_model/erick/recorded_samples/processed \
    --output_dir ../../my_custom_model/erick/positive_train_mixed \
    --weight 3 \
    --copy_tts
```

**优点**：
- 保持原始数据不变
- 可以尝试不同的混合比例
- 便于对比实验

#### 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|-----|------|--------|------|
| `--tts_dir` | str | **必需** | TTS 样本目录 |
| `--recorded_dir` | str | **必需** | 录制样本目录 |
| `--output_dir` | str | None | 输出目录（None = 直接添加） |
| `--weight` | int | 5 | 录制样本权重（复制次数） |
| `--max_recorded_samples` | int | None | 最大录制样本数 |
| `--copy_tts` | flag | False | 复制 TTS 样本到输出目录 |
| `--use_symlinks` | flag | False | 使用符号链接（节省空间） |

#### 权重选择建议

| 录制样本数 | 推荐权重 | 总占比 | 说明 |
|-----------|---------|--------|------|
| 50 | 10 | ~1% | 少量样本，需要高权重 |
| 100 | 5 | ~1% | 平衡（推荐） |
| 200 | 3 | ~1.2% | 较多样本，适度权重 |
| 500 | 2 | ~2% | 大量样本，低权重 |

**注意**：录制样本通常占总训练集的 0.5-2% 即可。

## 工作流程

### 目录结构

```
my_custom_model/erick/
├── positive_train/              # TTS 生成的训练样本（50,000个）
│   ├── sample_00001.wav
│   ├── sample_00002.wav
│   └── ...
│   ├── recorded_erick_..._copy01.wav  # 添加的录制样本
│   └── recorded_erick_..._copy02.wav
├── positive_test/               # TTS 生成的测试样本（2,000个）
├── recorded_samples/            # 新增：录制样本
│   ├── raw/                     # 原始录制
│   │   ├── erick_20250103_143022_0001.wav
│   │   └── ...
│   └── processed/               # 处理后的样本
│       ├── erick_20250103_143022_0001.wav
│       └── ...
├── negative_train/              # 负样本训练集
└── negative_test/               # 负样本测试集
```

### 数据流图

```
麦克风输入
    ↓
[record_samples.py]  ← 录制 100 个样本
    ↓
raw/ (原始录音，包含静音)
    ↓
[trim_silence.py]    ← 使用 Silero VAD 裁剪
    ↓
processed/ (处理后，无静音)
    ↓
[validate_samples.py] ← 质量检查
    ↓
[merge_datasets.py]  ← 整合到训练集，权重 5x
    ↓
positive_train/ (50,000 TTS + 500 录制 = 50,500)
    ↓
[train.sh]           ← 重新训练模型
    ↓
my_custom_model/erick.onnx (优化后的模型)
```

## 最佳实践

### 1. 录制建议

#### 样本数量
- **最少**：50 个（权重 10x）
- **推荐**：100-200 个（权重 5x）
- **最多**：500 个（权重 2x）

#### 多样性要求

**发音变化**（各占 1/3）：
- 清晰标准发音
- 快速随意发音
- 夸张变调发音

**音量变化**（各占 1/3）：
- 正常音量
- 较小声（模拟远场）
- 较大声

**环境变化**：
- 70% 安静环境
- 30% 有轻微背景音

### 2. 质量控制

#### 录制时注意
- ❌ 避免过于靠近麦克风（< 10cm）
- ❌ 避免说话前/后有长时间静音
- ❌ 避免中途停顿或重复
- ✅ 自然流畅地说唤醒词
- ✅ 保持稳定的距离

#### 处理后检查
```bash
# 检查处理结果
python validate_samples.py \
    --input_dir ./processed \
    --plot_dir ./plots

# 查看统计信息
ls -lh processed/ | wc -l  # 文件数
```

### 3. 训练整合

#### 增量训练策略

**第一次训练**：
```bash
# 只用 TTS 样本
./train.sh
```

**第二次训练**（添加录制样本）：
```bash
# 添加录制样本
python merge_datasets.py \
    --tts_dir my_custom_model/erick/positive_train \
    --recorded_dir my_custom_model/erick/recorded_samples/processed \
    --weight 5

# 重新训练（可以减少训练步数）
# 修改 custom_model_erick.yml: steps: 25000
./train.sh
```

#### 测试集也添加录制样本

```bash
# 为测试集也录制一些样本（约 10-20 个）
python record_samples.py \
    --output_dir my_custom_model/erick/recorded_samples/test_raw \
    --num_samples 20

# 处理测试样本
python trim_silence.py \
    --input_dir my_custom_model/erick/recorded_samples/test_raw \
    --output_dir my_custom_model/erick/recorded_samples/test_processed

# 添加到测试集
python merge_datasets.py \
    --tts_dir my_custom_model/erick/positive_test \
    --recorded_dir my_custom_model/erick/recorded_samples/test_processed \
    --weight 2
```

## 常见问题

### Q1: 录制多少样本合适？

**A**: 推荐 100-200 个，权重 5x。这样录制样本占训练集约 1%，足以提高个性化识别，又不会过拟合。

### Q2: 为什么要裁剪静音？

**A**:
- TTS 生成的样本不包含静音
- 保持训练数据一致性
- 避免模型在静音时也触发

### Q3: VAD 阈值如何选择？

**A**:
- 从 **0.5** 开始（默认）
- 如果裁剪太多，降低到 0.4
- 如果保留太多静音，提高到 0.6

### Q4: 权重如何设置？

**A**:
- 目标：录制样本占总训练集的 **0.5-2%**
- 公式：`weight = (TTS样本数 × 目标占比) / (录制样本数 × (1 - 目标占比))`
- 示例：50,000 TTS，100 录制，目标 1%
  - `weight = (50000 × 0.01) / (100 × 0.99) ≈ 5`

### Q5: 可以只用录制样本训练吗？

**A**:
- ❌ **不推荐**。录制样本通常只有 100-500 个，数量太少
- ✅ 应该作为 TTS 样本的**补充**，而不是替代
- TTS 提供多样性，录制样本提供个性化

### Q6: 训练时间会增加吗？

**A**:
- 增加 500 个样本（100 × 5），总训练集从 50,000 增加到 50,500
- 训练时间增加约 **1%**，可以忽略不计

### Q7: 需要重新生成 TTS 样本吗？

**A**:
- ❌ 不需要
- 直接将录制样本添加到现有训练集即可
- 如果之前训练已完成，清理模型文件重新训练：
  ```bash
  rm -rf my_custom_model/erick/*.npy
  rm -rf my_custom_model/erick/*.onnx
  rm -rf my_custom_model/erick/*.tflite
  ./train.sh
  ```

### Q8: 如何验证效果？

**A**:
```bash
# 训练前测试
python examples/detect_from_microphone.py

# 训练后测试
python examples/detect_from_microphone.py \
    --model_path my_custom_model/erick.onnx \
    --inference_framework onnx

# 对比激活分数和误触发率
```

## 技术细节

### Silero VAD

**模型信息**：
- 类型：LSTM-based 深度学习模型
- 输入：16kHz 单声道音频，帧大小 480 样本（30ms）
- 输出：语音概率（0-1）

**优势**：
- 比 WebRTC VAD 更准确
- 与 openWakeWord 训练流程一致
- 支持多种帧大小

### 数据增强

录制样本会经过与 TTS 样本相同的数据增强：
- 背景噪声混合
- 房间脉冲响应（RIR）
- 音量调整
- 频谱增强

### 权重机制

通过**复制文件**实现权重：
```python
# weight = 5 时，每个录制样本复制 5 次
recorded_erick_20250103_143022_0001.wav
recorded_erick_20250103_143022_0001_copy01.wav
recorded_erick_20250103_143022_0001_copy02.wav
recorded_erick_20250103_143022_0001_copy03.wav
recorded_erick_20250103_143022_0001_copy04.wav
recorded_erick_20250103_143022_0001_copy05.wav
```

## 故障排除

### 问题 1: 录制时无法找到麦克风

```bash
# 测试麦克风
python -c "import pyaudio; p = pyaudio.PyAudio(); print(p.get_default_input_device_info())"

# 列出所有设备
python -c "import pyaudio; p = pyaudio.PyAudio(); [print(i, p.get_device_info_by_index(i)['name']) for i in range(p.get_device_count())]"
```

### 问题 2: trim_silence 裁剪过度

```bash
# 降低 VAD 阈值
python trim_silence.py \
    --input_dir ./raw \
    --output_dir ./processed \
    --vad_threshold 0.4 \
    --padding_ms 150
```

### 问题 3: validate_samples 报告能量过低

- 重新录制，距离麦克风更近
- 或增大音量
- 或降低 `--min_rms` 阈值

### 问题 4: 训练后效果没有提升

可能原因：
1. **录制样本质量不好**：检查是否有静音、削波等问题
2. **权重设置不当**：尝试增加权重（如从 5 提高到 10）
3. **样本多样性不足**：确保包含不同发音、音量、语速
4. **训练步数不足**：尝试增加训练步数

## 许可证

本工具集遵循 Apache License 2.0。

## 贡献

欢迎提交 Issue 和 Pull Request！

---

**最后更新**: 2025-12-03
**版本**: 0.1.0
**作者**: openWakeWord Community
