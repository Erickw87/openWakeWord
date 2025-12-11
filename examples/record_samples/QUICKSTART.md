# 快速开始指南

## 5 分钟快速上手

### 准备工作

```bash
# 1. 激活虚拟环境
cd /Users/erick/xeno/bak_ai/third/openWakeWord
source venv/bin/activate

# 2. 进入工具目录
cd examples/record_samples
```

### 完整流程示例

```bash
# 步骤 1: 录制 10 个样本（测试用）
python record_samples.py \
    --output_dir ../../my_custom_model/erick/recorded_samples/raw \
    --num_samples 10 \
    --wake_word erick

# 步骤 2: 裁剪静音
python trim_silence.py \
    --input_dir ../../my_custom_model/erick/recorded_samples/raw \
    --output_dir ../../my_custom_model/erick/recorded_samples/processed

# 步骤 3: 验证质量
python validate_samples.py \
    --input_dir ../../my_custom_model/erick/recorded_samples/processed

# 步骤 4: 整合到训练集
python merge_datasets.py \
    --tts_dir ../../my_custom_model/erick/positive_train \
    --recorded_dir ../../my_custom_model/erick/recorded_samples/processed \
    --weight 5

# 步骤 5: 重新训练
cd ../..
./train.sh
```

## 录制技巧

### 在录制时

1. **倒计时结束后立即说唤醒词**
2. **不要说太快或太慢**
3. **保持自然的发音**
4. **变化音调和音量**

### 分批录制

不需要一次性录制所有样本，可以分多次：

```bash
# 第一次录制 30 个
python record_samples.py --output_dir ./raw --num_samples 30 --wake_word erick

# 第二次录制 40 个（文件会自动编号不冲突）
python record_samples.py --output_dir ./raw --num_samples 40 --wake_word erick

# 第三次录制 30 个
python record_samples.py --output_dir ./raw --num_samples 30 --wake_word erick

# 总共 100 个样本
```

## 常用命令

### 查看帮助

```bash
python record_samples.py --help
python trim_silence.py --help
python validate_samples.py --help
python merge_datasets.py --help
```

### 检查目录

```bash
# 查看录制的原始样本
ls -lh ../../my_custom_model/erick/recorded_samples/raw/

# 查看处理后的样本
ls -lh ../../my_custom_model/erick/recorded_samples/processed/

# 统计数量
ls ../../my_custom_model/erick/recorded_samples/processed/ | wc -l
```

## 推荐配置

### 第一次使用（测试）

```bash
# 录制 10 个样本测试流程
--num_samples 10
--duration 2.5
--weight 5
```

### 正式录制（推荐）

```bash
# 录制 100-200 个样本
--num_samples 100
--duration 2.5
--weight 5
```

### 高级用户

```bash
# 录制 500 个样本，权重降低
--num_samples 500
--duration 2.0
--weight 2
```

## 下一步

完整文档请查看 [README.md](README.md)
