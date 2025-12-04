# Docker 部署指南 / Docker Deployment Guide

## 概述 / Overview

本 Dockerfile 基于 Python 3.10 镜像构建，支持 openWakeWord 的完整功能，包括唤醒词模型训练。

This Dockerfile is built on Python 3.10 image and supports full openWakeWord functionality, including wake word model training.

## 构建镜像 / Build Image

```bash
docker build -t openwakeword:latest .
```

或使用 docker-compose:

```bash
docker-compose build
```

## 运行容器 / Run Container

### 方式 1: 使用 docker run

```bash
# 运行容器并进入交互式 shell
docker run -it --rm \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/notebooks:/app/notebooks \
  openwakeword:latest /bin/bash

docker run -d --restart=always \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/notebooks:/app/notebooks \
  --name openwakeword-container \
  openwakeword:latest tail -f /dev/null

```

### 方式 2: 使用 docker-compose

```bash
# 启动容器
docker-compose up -d

# 进入容器
docker-compose exec openwakeword /bin/bash

# 停止容器
docker-compose down
```

## 使用示例 / Usage Examples

### 1. 验证安装 / Verify Installation

```bash
python -c "import openwakeword; print('openWakeWord version:', openwakeword.__version__)"
```

### 2. 下载预训练模型 / Download Pre-trained Models

```python
import openwakeword
openwakeword.utils.download_models()
```

### 3. 测试模型 / Test Model

```python
from openwakeword.model import Model

# 加载模型
model = Model()

# 测试 WAV 文件
model.predict_clip("path/to/your/audio.wav")
```

### 4. 训练新模型 / Train New Model

容器内已安装完整的训练依赖（torch, torchaudio, speechbrain 等），可以使用 notebooks 目录下的训练脚本：

```bash
# 在容器内运行
jupyter notebook --ip=0.0.0.0 --port=8888 --no-browser --allow-root

# 或直接运行 Python 脚本
python notebooks/automatic_model_training.py
```

## 系统依赖 / System Dependencies

Dockerfile 已包含以下系统依赖：

- `libspeexdsp-dev`: Speex 噪声抑制支持
- `build-essential`: 编译 Python 包所需
- `libsndfile1`: 音频文件处理
- `git`: Git 依赖支持

## Python 依赖 / Python Dependencies

使用 `pip install -e .[full]` 安装，包括：

- **核心依赖**: onnxruntime, ai-edge-litert, scipy, scikit-learn
- **训练依赖**: torch, torchaudio, speechbrain, audiomentations
- **数据处理**: tensorflow-cpu, onnx, datasets
- **其他工具**: pytest, pyyaml, tqdm

## 持久化数据 / Data Persistence

通过 volume 挂载实现数据持久化：

- `./models`: 存储训练好的模型
- `./data`: 存储训练数据
- `./notebooks`: 访问训练脚本

**重要提示**: `models/` 和 `data/` 目录已添加到 `.gitignore`，这些目录中的所有产出物（模型文件、训练数据等）**不会被提交到 Git 仓库**。这确保了：

1. 大文件不会占用 Git 仓库空间
2. 产出物保持本地化，不会污染版本控制
3. 每个开发者可以维护自己的模型和数据集

建议的目录结构：

```
models/
├── pretrained/        # 下载的预训练模型
└── custom/            # 自己训练的模型

data/
├── training/          # 训练数据集
│   ├── positive/      # 正样本（唤醒词）
│   └── negative/      # 负样本（非唤醒词）
├── testing/           # 测试数据集
├── generated/         # 生成的合成语音
└── recordings/        # 真实录音
```

## 注意事项 / Notes

1. **Python 版本**: 使用 Python 3.10，因为更高版本可能与某些依赖不兼容
2. **内存要求**: 训练模型需要足够的内存，建议至少 8GB
3. **GPU 支持**: 当前 Dockerfile 使用 CPU 版本的依赖。如需 GPU 支持，需要：
   - 使用 NVIDIA GPU 的基础镜像
   - 安装 CUDA 工具链
   - 使用 GPU 版本的 PyTorch

## GPU 支持（可选）/ GPU Support (Optional)

如需 GPU 加速训练，可以修改 Dockerfile：

```dockerfile
# 使用 NVIDIA CUDA 基础镜像
FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

# 安装 Python 3.10
RUN apt-get update && apt-get install -y python3.10 python3-pip

# ... 其他步骤保持不变，但安装 GPU 版本的 PyTorch
RUN pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118
```

然后使用 `--gpus all` 运行容器：

```bash
docker run --gpus all -it openwakeword:latest /bin/bash
```

## 故障排查 / Troubleshooting

### 构建失败

如果构建过程中遇到依赖问题：

```bash
# 清理缓存重新构建
docker-compose build --no-cache
```

### 权限问题

如果遇到文件权限问题：

```bash
# 修改挂载目录权限
chmod -R 777 models data notebooks
```

## 更多信息 / More Information

- [openWakeWord GitHub](https://github.com/dscripka/openWakeWord)
- [训练文档](notebooks/automatic_model_training.ipynb)
- [模型文档](docs/)
