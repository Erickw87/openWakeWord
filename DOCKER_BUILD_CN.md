# Docker 构建优化说明（国内用户）

## 已应用的优化

Dockerfile 已配置使用国内镜像源以加速构建过程：

### 1. APT 镜像源
使用**清华大学镜像源**替代官方 Debian 源：
```dockerfile
RUN sed -i 's/deb.debian.org/mirrors.tuna.tsinghua.edu.cn/g' /etc/apt/sources.list.d/debian.sources && \
    sed -i 's/security.debian.org/mirrors.tuna.tsinghua.edu.cn/g' /etc/apt/sources.list.d/debian.sources
```

### 2. PyPI 镜像源
使用**清华大学 PyPI 镜像**替代官方 PyPI：
```dockerfile
RUN pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple && \
    pip config set global.trusted-host pypi.tuna.tsinghua.edu.cn
```

## 重新构建

如果之前的构建卡住了，请：

### 1. 停止并清理之前的构建

```bash
# 停止所有正在运行的容器
docker stop $(docker ps -aq) 2>/dev/null || true

# 清理构建缓存（可选，如果想完全重新开始）
docker builder prune -f

# 或者清理所有未使用的资源
docker system prune -f
```

### 2. 使用新配置重新构建

```bash
# 方式 1: 使用 docker build
docker build -t openwakeword:latest .

# 方式 2: 使用 docker-compose
docker-compose build

# 如果想要完全重新构建（不使用缓存）
docker build --no-cache -t openwakeword:latest .
```

## 其他可用的国内镜像源

如果清华源仍然较慢，可以尝试其他镜像：

### 阿里云镜像

修改 Dockerfile 中的镜像源配置：

```dockerfile
# APT 源
RUN sed -i 's/deb.debian.org/mirrors.aliyun.com/g' /etc/apt/sources.list.d/debian.sources && \
    sed -i 's/security.debian.org/mirrors.aliyun.com/g' /etc/apt/sources.list.d/debian.sources

# PyPI 源
RUN pip config set global.index-url https://mirrors.aliyun.com/pypi/simple/ && \
    pip config set global.trusted-host mirrors.aliyun.com
```

### 中科大镜像

```dockerfile
# APT 源
RUN sed -i 's/deb.debian.org/mirrors.ustc.edu.cn/g' /etc/apt/sources.list.d/debian.sources && \
    sed -i 's/security.debian.org/mirrors.ustc.edu.cn/g' /etc/apt/sources.list.d/debian.sources

# PyPI 源
RUN pip config set global.index-url https://pypi.mirrors.ustc.edu.cn/simple/ && \
    pip config set global.trusted-host pypi.mirrors.ustc.edu.cn
```

### 华为云镜像

```dockerfile
# PyPI 源
RUN pip config set global.index-url https://mirrors.huaweicloud.com/repository/pypi/simple && \
    pip config set global.trusted-host mirrors.huaweicloud.com
```

## 预计构建时间

使用国内镜像源后，预计构建时间（取决于网络速度）：

- **系统依赖安装**: 1-3 分钟
- **Python 包安装**: 5-15 分钟（full 模式包含大量依赖）
- **总时间**: 约 10-20 分钟

## 构建进度说明

构建过程中的主要步骤：

1. ✅ 拉取 Python 3.10-slim 基础镜像
2. ⏳ 更新 APT 源并安装系统依赖（libspeexdsp-dev, build-essential 等）
3. ⏳ 安装 Python 包（这是最耗时的步骤）
   - 核心依赖：onnxruntime, scipy, scikit-learn
   - 深度学习：torch, torchaudio (~2GB)
   - 语音处理：speechbrain
   - 其他训练工具

## 监控构建进度

```bash
# 查看详细构建日志
docker build -t openwakeword:latest . --progress=plain

# 在另一个终端监控 Docker 下载
watch -n 1 'docker system df'
```

## 常见问题

### Q: 构建时出现 "Could not find a version that satisfies the requirement"

A: 可能是 PyPI 镜像源同步延迟，可以：
1. 换用其他镜像源
2. 或临时使用官方源：删除 Dockerfile 中的 pip config 配置

### Q: 构建很慢但没有卡住

A: full 模式包含大量依赖（特别是 PyTorch），请耐心等待。可以先尝试不使用 full 模式：

```dockerfile
# 临时修改为基础安装
RUN pip install --no-cache-dir -e .
```

### Q: 网络仍然很慢

A: 考虑：
1. 使用代理
2. 在服务器或云主机上构建
3. 使用已构建好的镜像（如果有的话）

## 验证构建成功

```bash
# 查看镜像
docker images | grep openwakeword

# 运行容器测试
docker run -it --rm openwakeword:latest python -c "import openwakeword; print('Success!')"
```
