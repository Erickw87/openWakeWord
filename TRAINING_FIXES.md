# 训练环境问题修复指南

## 问题 1: NumPy 版本不兼容

### 错误信息
```
A module that was compiled using NumPy 1.x cannot be run in NumPy 2.2.6
```

### 解决方案

#### 方案 A: 在当前容器内临时修复

```bash
# 在容器内执行
pip install "numpy<2" --force-reinstall
```

#### 方案 B: 重建镜像（推荐）

Dockerfile 已更新，重新构建镜像：

```bash
# 退出容器
exit

# 在宿主机上
docker-compose down
docker-compose build
docker-compose up -d
docker-compose exec openwakeword /bin/bash
```

## 问题 2: generate_samples 模块未找到

### 错误信息
```
ModuleNotFoundError: No module named 'generate_samples'
```

### 原因分析

`train.py` 脚本依赖外部的 Piper 语音生成器，需要配置路径。

从代码看（train.py:638-639）：
```python
sys.path.insert(0, os.path.abspath(config["piper_sample_generator_path"]))
from generate_samples import generate_samples
```

这需要一个配置文件来指定 `piper_sample_generator_path`。

### 解决方案

#### 选项 1: 使用自动训练 Notebook（推荐）

不直接运行 `train.py`，而是使用项目提供的自动训练工具：

```bash
# 在容器内
cd /app/notebooks
jupyter notebook --ip=0.0.0.0 --port=8888 --no-browser --allow-root
```

或使用 Python 脚本方式：

```bash
# 查看可用的训练脚本
ls -la /app/notebooks/

# 使用自动训练脚本
python /app/notebooks/automatic_model_training.ipynb
```

#### 选项 2: 下载并配置 Piper

如果必须使用 `train.py`：

1. **克隆 Piper 生成器**：
```bash
cd /app
git clone https://github.com/dscripka/synthetic_speech_dataset_generation.git
```

2. **创建训练配置文件**：

创建 `/app/training_config.yaml`:

```yaml
# Piper 生成器路径
piper_sample_generator_path: "/app/synthetic_speech_dataset_generation"

# 模型名称
model_name: "my_wakeword"

# 输出目录
output_dir: "/app/data"

# 唤醒词
target_phrase: "hey assistant"

# 其他配置...
```

3. **运行训练**：
```bash
python -m openwakeword.train --training_config /app/training_config.yaml
```

#### 选项 3: 使用简化的训练流程

查看项目文档推荐的训练方法：

```bash
# 查看示例
cat /app/README.md | grep -A 20 "Training"

# 或查看 notebooks 目录
ls -la /app/notebooks/
```

## 问题 3: train.sh 脚本不存在

### 说明

项目中没有 `/app/train.sh` 脚本。训练方式有：

1. **使用 Jupyter Notebook**（最简单）:
   - `/app/notebooks/automatic_model_training.ipynb`

2. **使用 Python 模块**:
   ```bash
   python -m openwakeword.train --training_config config.yaml
   ```

3. **使用 Google Colab**（推荐给初学者）:
   - https://colab.research.google.com/drive/1q1oe2zOyZp7UsB3jJiQ1IFn8z5YfjwEb

## 快速开始训练

### 步骤 1: 安装 Jupyter（如果需要）

```bash
pip install jupyter
```

### 步骤 2: 启动 Jupyter Notebook

```bash
cd /app/notebooks
jupyter notebook --ip=0.0.0.0 --port=8888 --no-browser --allow-root
```

然后在浏览器访问显示的 URL（需要端口映射）。

### 步骤 3: 或使用命令行训练

参考 `/app/notebooks/automatic_model_training.ipynb` 中的代码，创建自己的训练脚本。

## 验证环境

检查环境是否正确配置：

```bash
# 检查 NumPy 版本（应该是 1.x）
python -c "import numpy; print(f'NumPy version: {numpy.__version__}')"

# 检查 torch 是否可用
python -c "import torch; print(f'PyTorch version: {torch.__version__}')"

# 检查 openwakeword 是否正确安装
python -c "import openwakeword; print(f'openWakeWord version: {openwakeword.__version__}')"

# 检查所有训练依赖
python -c "import torchmetrics, speechbrain, audiomentations; print('All training dependencies OK')"
```

## 推荐的训练流程

对于新用户，推荐按以下顺序：

1. ✅ **先尝试下载和使用预训练模型**
   ```python
   import openwakeword
   openwakeword.utils.download_models()
   ```

2. ✅ **使用 Google Colab 训练简单模型**
   - 不需要本地配置
   - 有 GPU 支持
   - 有图形界面

3. ✅ **在 Docker 中使用 Notebook 训练**
   - 需要端口映射: `-p 8888:8888`
   - 使用 `automatic_model_training.ipynb`

4. ⚠️ **直接使用 train.py（高级用户）**
   - 需要配置 Piper
   - 需要准备训练配置文件
   - 需要理解完整的训练流程

## 更新 docker-compose.yml 以支持 Jupyter

如果要使用 Jupyter Notebook，需要添加端口映射：

```yaml
services:
  openwakeword:
    # ... 其他配置
    ports:
      - "8888:8888"  # Jupyter
    # ... 其他配置
```

然后重启容器：
```bash
docker-compose down
docker-compose up -d
```
