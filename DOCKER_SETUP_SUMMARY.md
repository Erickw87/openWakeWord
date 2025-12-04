# Docker 设置总结 / Docker Setup Summary

## 已创建的文件 / Files Created

### 1. Docker 配置文件 / Docker Configuration Files

- **Dockerfile**: 基于 Python 3.10 的镜像配置，包含完整的训练依赖
- **docker-compose.yml**: 简化的容器管理配置
- **.dockerignore**: 优化 Docker 构建，排除不必要的文件
- **DOCKER_README.md**: 详细的使用文档（中英双语）

### 2. 数据目录 / Data Directories

已创建以下目录用于存储产出物，并已添加到 `.gitignore`：

- **models/**: 存储预训练模型和自定义训练的模型
  - 包含 README.md 说明用途

- **data/**: 存储训练数据、测试数据、音频文件
  - 包含 README.md 和建议的目录结构

### 3. Git 配置更新 / Git Configuration Updates

已更新 `.gitignore`，添加以下内容：

```gitignore
# Docker related files and directories
# Model files and training data generated in Docker containers
models/
data/

# Docker volumes and cache
.docker/
```

## 目录结构 / Directory Structure

```
openWakeWord/
├── Dockerfile                 # Docker 镜像构建文件
├── docker-compose.yml         # Docker Compose 配置
├── .dockerignore              # Docker 构建忽略文件
├── DOCKER_README.md           # Docker 使用文档
├── .gitignore                 # 已更新，排除 Docker 产出物
├── models/                    # 模型存储目录（git 忽略）
│   └── README.md              # 目录说明
├── data/                      # 数据存储目录（git 忽略）
│   └── README.md              # 目录说明和建议结构
└── ...                        # 其他项目文件
```

## Git 状态 / Git Status

当前未跟踪的新文件：
- `.dockerignore`
- `DOCKER_README.md`
- `Dockerfile`
- `docker-compose.yml`

已修改的文件：
- `.gitignore`

**重要**: `models/` 和 `data/` 目录已被 git 忽略，这些目录中的产出物不会被提交到版本控制系统。

## 快速开始 / Quick Start

```bash
# 1. 构建 Docker 镜像
docker-compose build

# 2. 启动容器
docker-compose up -d

# 3. 进入容器
docker-compose exec openwakeword /bin/bash

# 4. 在容器内验证安装
python -c "import openwakeword; print('Success!')"

# 5. 下载预训练模型（会保存到 models/ 目录）
python -c "import openwakeword; openwakeword.utils.download_models()"
```

## 数据持久化 / Data Persistence

通过 Docker volume 挂载，以下目录在容器内外同步：

- 宿主机 `./models` ↔ 容器 `/app/models`
- 宿主机 `./data` ↔ 容器 `/app/data`
- 宿主机 `./notebooks` ↔ 容器 `/app/notebooks`

所有在容器内产生的模型和数据文件都会保存到宿主机的对应目录，不会丢失。

## 注意事项 / Important Notes

1. **模型文件**: 下载或训练的模型会保存在 `models/` 目录，不会提交到 git
2. **训练数据**: 训练数据应保存在 `data/` 目录，不会提交到 git
3. **Python 版本**: 使用 Python 3.10 以确保依赖兼容性
4. **完整安装**: 使用 `[full]` 模式安装，包含所有训练依赖

## 后续步骤 / Next Steps

1. 按照 DOCKER_README.md 中的说明操作
2. 训练或下载模型到 `models/` 目录
3. 准备训练数据到 `data/` 目录
4. 使用 notebooks 进行模型训练

## 清理 / Cleanup

```bash
# 停止并删除容器
docker-compose down

# 删除镜像
docker rmi openwakeword:latest

# 清理数据目录（可选）
rm -rf models/* data/*
```
