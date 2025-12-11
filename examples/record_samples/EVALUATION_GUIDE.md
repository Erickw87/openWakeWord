# 模型评估指南

## 为什么录制样本效果不好？

### 可能的原因分析

#### 1. 权重/占比问题 ⚠️ 最可能

**您的当前配置**：
- 训练集：50,000 TTS + 475 录制（95×5）= **0.94%**
- 测试集：2,000 TTS + 19 录制（~10×2）= **0.94%**

**问题**：占比太低！

**研究表明**：
- 个性化样本应占 **1.5-3%** 才能有明显效果
- 少于 1% 时，模型难以学习个人声音特征
- 测试集样本太少（19个），无法充分评估

**建议权重**：

| 录制样本数 | 训练权重 | 测试权重 | 训练集占比 | 测试集占比 |
|-----------|---------|---------|-----------|-----------|
| 95 | 10x | 5x | ~1.9% | ~2.4% |
| 95 | 15x | 8x | ~2.8% | ~3.8% |
| 200 | 8x | 4x | ~3.1% | ~3.9% |

#### 2. 样本多样性不足 ⚠️ 很可能

**95 个样本的局限**：
- 即使复制多次，本质上只有 95 种不同的发音
- TTS 有 50,000 种变化（不同说话人、音调、语速）
- 您的样本可能缺乏：
  - 不同音量的变化
  - 不同语速的变化
  - 不同情绪的变化
  - 不同距离的录制

**建议**：
- 再录制 100-200 个样本，达到 200-300 个
- 确保包含多样性（见下方录制建议）

#### 3. 录制质量问题 🔍 需检查

使用评估脚本检查：
```bash
python evaluate_samples.py \
    --model_path ../../my_custom_model/erick.onnx \
    --train_dir ~/Downloads/erick/positive_train \
    --test_dir ~/Downloads/erick/positive_test \
    --output_dir ./eval_results
```

**检查指标**：
- 录制样本平均得分 < TTS 样本 → 质量问题
- 录制样本标准差很大 → 不一致
- 部分录制样本得分 < 0.3 → 有问题样本

#### 4. 训练不充分 🔍 需检查

**可能原因**：
- 训练步数不够（增加权重后需要更多步数）
- 学习率不合适
- 过早停止

**验证方法**：
- 查看训练日志中的 loss 曲线
- 查看验证集准确率是否收敛

## 使用评估脚本诊断问题

### 基本用法

```bash
cd examples/record_samples

# 评估训练集和测试集
python evaluate_samples.py \
    --model_path ../../my_custom_model/erick.onnx \
    --train_dir ~/Downloads/erick/positive_train \
    --test_dir ~/Downloads/erick/positive_test \
    --output_dir ./eval_results
```

### 输出解读

#### 1. 激活率分析

```
【TRAIN】
  录制样本 (475 个):
    激活率 (最大得分 >= 阈值):
      ≥ 0.3: 85.0%
      ≥ 0.4: 72.0%
      ≥ 0.5: 58.0%  ← 标准阈值
      ≥ 0.6: 42.0%
      ≥ 0.7: 28.0%
```

**评判标准**（训练集）：
- ≥ 0.5 的激活率：
  - **< 60%**：⚠️ 权重太低或样本质量差
  - **60-80%**：✅ 合理
  - **> 90%**：⚠️ 可能过拟合

**评判标准**（测试集）：
- ≥ 0.5 的激活率：
  - **< 50%**：❌ 严重问题
  - **50-70%**：⚠️ 需要改进
  - **70-85%**：✅ 良好
  - **> 90%**：⚠️ 可能过拟合或测试集泄露

#### 2. TTS vs 录制对比

```
  对比分析:
    TTS 样本平均得分: 0.6234
    录制样本平均得分: 0.4523
    差异: -0.1711
    ⚠️  录制样本得分低于 TTS 样本！
```

**解读**：
- **差异 < -0.1**：录制样本权重严重不足或质量差
- **差异 -0.05 ~ -0.1**：权重略低，可增加
- **差异 -0.05 ~ +0.05**：✅ 理想状态
- **差异 > +0.1**：⚠️ 可能过拟合录制样本

#### 3. 低分样本识别

```
    ⚠️  低分样本 (< 0.3): 42 个
    前 5 个低分样本:
      1. recorded_erick_20250103_143022_0023_w3.wav: 0.0234
      2. recorded_erick_20250103_145612_0067_w1.wav: 0.0456
      ...
```

**处理建议**：
1. 找到原始文件（去掉 `_w*` 后缀）
2. 播放检查问题：
   - 是否有明显噪音？
   - 是否太安静？
   - 是否发音不清？
   - 是否有削波？
3. 删除或重新录制这些问题样本

## 改进方案

### 方案 1：增加权重（最快）

适用于：已有 95 个高质量样本

```bash
# 1. 删除旧样本
cd /path/to/your/training/machine
rm -f my_custom_model/erick/positive_train/recorded_*.wav
rm -f my_custom_model/erick/positive_test/recorded_*.wav

# 2. 增加权重到 15x（训练）和 8x（测试）
cd my_custom_model/erick/recorded_samples/processed

# 训练集：15x
for file in *.wav; do
  for i in {1..15}; do
    cp "$file" "../../positive_train/recorded_${file%.wav}_w${i}.wav"
  done
done

# 测试集：8x（每 10 个选 1 个）
count=0
for file in *.wav; do
  count=$((count + 1))
  if [ $((count % 10)) -eq 0 ]; then
    for i in {1..8}; do
      cp "$file" "../../positive_test/recorded_${file%.wav}_t${i}.wav"
    done
  fi
done

# 3. 删除特征文件
cd ../..
rm -f *.npy

# 4. 重新训练
python -m openwakeword.train \
    --training_config examples/custom_model_erick.yml \
    --augment_clips \
    --train_model
```

**预期结果**：
- 训练集：50,000 + 1,425 (95×15) = 51,425，占比 **2.77%**
- 测试集：2,000 + 76 (约10×8) = 2,076，占比 **3.66%**

### 方案 2：录制更多样本（推荐）

适用于：有时间录制更多样本

```bash
# 1. 录制额外 150 个样本（总共 245 个）
python examples/record_samples/record_samples.py \
    --output_dir ./my_custom_model/erick/recorded_samples/raw_batch2 \
    --num_samples 150 \
    --wake_word erick

# 2. 处理新样本
python examples/record_samples/trim_silence.py \
    --input_dir ./my_custom_model/erick/recorded_samples/raw_batch2 \
    --output_dir ./my_custom_model/erick/recorded_samples/processed

# 3. 合并到原有样本目录
mv my_custom_model/erick/recorded_samples/raw_batch2/*.wav \
   my_custom_model/erick/recorded_samples/raw/

# 4. 验证质量
python examples/record_samples/validate_samples.py \
    --input_dir ./my_custom_model/erick/recorded_samples/processed

# 5. 使用方案 1 的命令，但权重改为 8x 和 4x
```

**预期结果**：
- 训练集：50,000 + 1,960 (245×8) = 51,960，占比 **3.77%**
- 测试集：2,000 + 98 (约25×4) = 2,098，占比 **4.67%**

### 方案 3：清理问题样本 + 增加权重

适用于：评估发现有明显问题样本

```bash
# 1. 运行评估
python evaluate_samples.py \
    --model_path ../../my_custom_model/erick.onnx \
    --train_dir ~/Downloads/erick/positive_train \
    --output_dir ./eval_results

# 2. 查看低分样本列表
grep "低分样本" eval_results/evaluation_report.json

# 3. 找出原始文件（去掉 _w* 后缀）
# 例如：recorded_erick_20250103_143022_0023_w3.wav
#  → 原始文件：erick_20250103_143022_0023.wav

# 4. 手动检查并删除问题样本
cd my_custom_model/erick/recorded_samples/processed
# 播放并检查
# 删除有问题的

# 5. 使用方案 1 或 2 重新添加
```

## 录制建议：提高多样性

### 变化维度

#### 1. 音量变化（各占 1/3）
```
安静场景（假装不想打扰别人）
正常场景（日常对话音量）
喧闹场景（需要大声呼叫）
```

#### 2. 语速变化（各占 1/3）
```
快速：E-rick!（1 秒内）
正常：E-rick（1.5 秒）
慢速：E...rick（2 秒）
```

#### 3. 音调变化（各占 1/3）
```
低音：低沉的声音
正常：日常音调
高音：提高音调
```

#### 4. 情绪变化
```
平淡：机械式发音
兴奋：充满热情
疲惫：慵懒无力
急促：紧急呼叫
```

#### 5. 距离变化
```
近距离：10-20cm（小声）
正常距离：20-40cm（推荐）
远距离：50-100cm（大声）
```

### 录制技巧

```bash
# 第 1 批（30 个）：近距离 + 小声
python record_samples.py \
    --output_dir ./raw \
    --num_samples 30 \
    --duration 1.5

# 第 2 批（30 个）：正常距离 + 正常音量
python record_samples.py \
    --output_dir ./raw \
    --num_samples 30 \
    --duration 1.5

# 第 3 批（30 个）：远距离 + 大声
python record_samples.py \
    --output_dir ./raw \
    --num_samples 30 \
    --duration 2.0

# 第 4 批（30 个）：快速发音
python record_samples.py \
    --output_dir ./raw \
    --num_samples 30 \
    --duration 1.0

# 第 5 批（30 个）：慢速发音
python record_samples.py \
    --output_dir ./raw \
    --num_samples 30 \
    --duration 2.5
```

## 评估工作流程

### 完整流程

```bash
# 1. 评估当前模型
python evaluate_samples.py \
    --model_path ../../my_custom_model/erick.onnx \
    --train_dir ~/Downloads/erick/positive_train \
    --test_dir ~/Downloads/erick/positive_test \
    --output_dir ./eval_v1

# 2. 分析结果
cat eval_v1/evaluation_report.json | jq '.datasets[0].results[] | select(.scores.max < 0.3) | .filename'

# 3. 改进（选择方案 1、2 或 3）

# 4. 重新训练
./train.sh

# 5. 重新评估
python evaluate_samples.py \
    --model_path ../../my_custom_model/erick.onnx \
    --train_dir ~/Downloads/erick/positive_train \
    --test_dir ~/Downloads/erick/positive_test \
    --output_dir ./eval_v2

# 6. 对比结果
echo "V1 录制样本平均得分: $(jq '.datasets[0].results[] | select(.is_recorded) | .scores.max' eval_v1/evaluation_report.json | awk '{sum+=$1; n++} END {print sum/n}')"
echo "V2 录制样本平均得分: $(jq '.datasets[0].results[] | select(.is_recorded) | .scores.max' eval_v2/evaluation_report.json | awk '{sum+=$1; n++} END {print sum/n}')"
```

## 预期改进效果

### 方案 1：增加权重 15x

**训练前**：
- 录制样本激活率（≥0.5）：~58%
- 录制样本平均得分：0.45

**训练后（预期）**：
- 录制样本激活率（≥0.5）：~75-85%
- 录制样本平均得分：0.60-0.70

### 方案 2：录制更多样本（245 个，8x）

**训练前**：
- 录制样本激活率（≥0.5）：~58%
- 录制样本平均得分：0.45
- 多样性：95 种变化

**训练后（预期）**：
- 录制样本激活率（≥0.5）：~80-90%
- 录制样本平均得分：0.65-0.75
- 多样性：245 种变化 ✅ 更好的泛化

## 常见问题

### Q: 为什么权重 5x 不够？

**A**:
- 您的 95 个样本只占 0.94%
- 研究表明需要 1.5-3% 才能有效
- 权重 5x → 10x 或 15x 可以提高占比

### Q: 是不是权重越高越好？

**A**:
- ❌ 不是！过高的权重会导致过拟合
- 推荐范围：**1.5-4%**
- 超过 5% 可能导致模型只对您的声音敏感，对其他声音不敏感

### Q: 测试集需要多少录制样本？

**A**:
- 至少 **50-100 个**（带权重）
- 您现在只有 19 个，太少了
- 建议：每 10 个录制样本中选 1 个，权重 5-8x

### Q: 如何判断改进是否有效？

**A**:
1. **训练集激活率**（≥0.5）从 ~58% 提高到 **75-85%**
2. **测试集激活率**（≥0.5）达到 **70-80%**
3. **录制样本得分** 接近或略高于 TTS 样本
4. **实际测试**：用麦克风测试，唤醒率提高

### Q: 评估需要多长时间？

**A**:
- 训练集 50,000 个样本：约 **30-60 分钟**
- 测试集 2,000 个样本：约 **2-5 分钟**
- 快速测试（`--max_samples 100`）：约 **1 分钟**

## 总结

### 诊断步骤

1. ✅ 运行评估脚本
2. ✅ 检查录制样本占比（应 > 1.5%）
3. ✅ 检查录制样本激活率（应 > 70%）
4. ✅ 对比 TTS vs 录制得分（差异应 < 0.1）
5. ✅ 识别低分样本（< 0.3）

### 改进优先级

1. **首选**：增加权重到 10-15x（快速、见效快）
2. **推荐**：录制更多样本（效果最好、泛化性强）
3. **辅助**：清理问题样本（提高质量）

### 目标指标

| 指标 | 目标值 |
|-----|--------|
| 录制样本占比（训练） | 2-3% |
| 录制样本占比（测试） | 2-4% |
| 激活率 ≥0.5（训练） | 75-85% |
| 激活率 ≥0.5（测试） | 70-80% |
| 录制 vs TTS 得分差 | -0.05 ~ +0.05 |

---

**立即行动**：
```bash
# 运行评估诊断问题
python evaluate_samples.py \
    --model_path ../../my_custom_model/erick.onnx \
    --train_dir ~/Downloads/erick/positive_train \
    --test_dir ~/Downloads/erick/positive_test \
    --output_dir ./eval_results

# 查看结果并选择改进方案
```
