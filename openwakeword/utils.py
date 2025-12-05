# Copyright 2022 David Scripka. All rights reserved.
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

##################################################################################################
#
# 模块功能概述：openWakeWord 工具函数和音频特征提取器
#
# 本模块是 openWakeWord 的核心工具模块，提供音频特征提取和各种辅助功能。
#
# 核心组件：
#
# 1. **AudioFeatures 类**（第 33-463 行）
#    - 音频特征提取的核心类
#    - 基于 Google 的 speech_embedding 模型
#    - 两阶段特征提取：Mel-spectrogram → Embeddings
#    - 支持流式处理和批量处理
#    - 维护音频缓冲区和特征缓冲区
#
# 2. **bulk_predict 函数**（第 467-539 行）
#    - 批量预测工具函数
#    - 使用多进程并行处理大量音频文件
#    - 适用于离线评估和数据集处理
#
# 3. **compute_features_from_generator 函数**（第 542-601 行）
#    - 从生成器计算音频特征
#    - 使用内存映射数组处理大规模数据
#    - 适用于训练数据准备
#
# 4. **download_file 函数**（第 605-621 行）
#    - 带进度条的文件下载工具
#
# 5. **download_models 函数**（第 625-673 行）
#    - 自动下载预训练模型
#    - 从 GitHub Release 获取官方模型
#
# 6. **re_arg 装饰器**（第 677-688 行）
#    - 处理参数名称变更的向后兼容性
#    - 用于废弃旧参数名
#
# AudioFeatures 类架构：
#
# ┌─────────────────────────────────────────────────────────────────────────────┐
# │                        AudioFeatures 类                                     │
# ├─────────────────────────────────────────────────────────────────────────────┤
# │                                                                             │
# │  输入: 16kHz 16-bit PCM 音频                                               │
# │       ↓                                                                     │
# │  ┌───────────────────────────────────┐                                     │
# │  │  阶段 1: Mel-spectrogram 提取    │                                     │
# │  │  - 模型: melspectrogram.onnx/tflite │                                  │
# │  │  - 输入: 音频波形                 │                                     │
# │  │  - 输出: (frames, 32) mel bins    │                                     │
# │  │  - 帧率: ~97 帧/秒 (10.3ms/帧)   │                                     │
# │  └───────────────────────────────────┘                                     │
# │       ↓                                                                     │
# │  ┌───────────────────────────────────┐                                     │
# │  │  阶段 2: Embedding 提取           │                                     │
# │  │  - 模型: embedding_model.onnx/tflite │                                 │
# │  │  - 输入: 76 帧 mel-spec (滑动窗口) │                                   │
# │  │  - 步长: 8 帧 (~80ms)             │                                     │
# │  │  - 输出: (frames, 96) embeddings  │                                     │
# │  └───────────────────────────────────┘                                     │
# │       ↓                                                                     │
# │  特征缓冲区 (最近 120 帧 ≈ 10 秒)                                          │
# │       ↓                                                                     │
# │  输出: 固定长度的特征向量 (n_frames, 96)                                   │
# │                                                                             │
# └─────────────────────────────────────────────────────────────────────────────┘
#
# 关键概念：
#
# 1. **两阶段特征提取**
#    - 第一阶段：音频 → Mel-spectrogram（时频表示）
#    - 第二阶段：Mel-spectrogram → Embeddings（高级语音特征）
#    - 基于 Google 的 speech_embedding 模型架构
#
# 2. **滑动窗口机制**
#    - Embedding 模型使用 76 帧的滑动窗口
#    - 步长为 8 帧（约 80ms）
#    - 窗口大小：76 帧 × 10.3ms ≈ 780ms
#    - 这提供了足够的时间上下文来提取语音特征
#
# 3. **流式处理**
#    - 维护原始音频缓冲区（raw_data_buffer）：最近 10 秒
#    - 维护 mel-spectrogram 缓冲区：最近 10 秒
#    - 维护特征缓冲区（feature_buffer）：最近 120 帧 ≈ 10 秒
#    - 支持任意长度的音频输入，自动累积到 1280 采样点（80ms）
#
# 4. **批量处理优化**
#    - 支持多线程/GPU 加速
#    - 可调节批次大小优化性能
#    - ThreadPool 用于 CPU 并行
#    - 直接 GPU 执行用于 CUDA
#
# 5. **缓冲区对齐**
#    - 输入音频按 1280 采样点（80ms）对齐
#    - 不足 80ms 的部分暂存在 raw_data_remainder
#    - 确保特征提取的时间一致性
#
# 使用场景：
#
# 1. **实时唤醒词检测**（Model 类中使用）
#    ```python
#    preprocessor = AudioFeatures()
#
#    while True:
#        audio_chunk = get_audio()  # 1280 采样点
#        preprocessor(audio_chunk)  # 更新缓冲区
#        features = preprocessor.get_features(16)  # 获取最近 16 帧特征
#        prediction = model.predict(features)
#    ```
#
# 2. **批量特征提取**（训练数据准备）
#    ```python
#    preprocessor = AudioFeatures()
#    audio_clips = load_audio_clips()  # (N, samples)
#    features = preprocessor.embed_clips(audio_clips, batch_size=128)
#    # features 形状: (N, frames, 96)
#    ```
#
# 3. **离线音频处理**
#    ```python
#    # 使用 compute_features_from_generator
#    features = compute_features_from_generator(
#        audio_generator,
#        n_total=10000,
#        clip_duration=16000,
#        output_file='features.npy'
#    )
#    ```
#
# 性能考虑：
# - Mel-spectrogram 提取：~0.5ms/帧（CPU）
# - Embedding 提取：~1-2ms/帧（CPU）
# - 总延迟：~2-3ms/80ms 音频块
# - 内存占用：~50MB（缓冲区）
#
# 与 Model 类的关系：
# - Model 类创建一个 AudioFeatures 实例作为预处理器
# - 所有唤醒词模型共享同一个 AudioFeatures 实例
# - 这避免了重复的特征计算，提高效率
# - AudioFeatures 在 Model.__init__ 中初始化（model.py 第 518 行）
#
##################################################################################################

# ============================================================================
# 导入必要的库
# ============================================================================

import os  # 文件和路径操作
import numpy as np  # 数值计算和数组操作
import pathlib  # 路径处理
from collections import deque  # 双端队列，用于固定长度缓冲区
from multiprocessing.pool import ThreadPool  # 多线程池
from multiprocessing import Process, Queue  # 多进程
import time  # 时间相关操作
import logging  # 日志记录
from tqdm import tqdm  # 进度条
import openwakeword  # openWakeWord 包
from numpy.lib.format import open_memmap  # 内存映射数组
from typing import Union, List, Callable, Deque  # 类型注解
import requests  # HTTP 请求，用于下载模型


# ============================================================================
# AudioFeatures 类：音频特征提取核心类
# ============================================================================

# Base class for computing audio features using Google's speech_embedding
# model (https://tfhub.dev/google/speech_embedding/1)
class AudioFeatures():
    """
    音频特征提取类

    基于 Google 的 speech_embedding 模型创建音频特征，包括：
    - Mel-spectrogram（梅尔频谱图）
    - Speech embeddings（语音嵌入向量）

    这个类是 openWakeWord 预处理的核心，负责将原始音频转换为
    唤醒词模型可以理解的特征表示。

    参考：
        https://tfhub.dev/google/speech_embedding/1
    """

    def __init__(self,
                 melspec_model_path: str = "",
                 embedding_model_path: str = "",
                 sr: int = 16000,
                 ncpu: int = 1,
                 inference_framework: str = "onnx",
                 device: str = 'cpu'
                 ):
        """
        初始化 AudioFeatures 对象

        Args:
            melspec_model_path (str): 计算 mel-spectrogram 的模型路径
                                     默认为空，将使用内置模型

            embedding_model_path (str): Google speech_embedding 模型的路径
                                       默认为空，将使用内置模型

            sr (int): 音频采样率（默认 16000 Hz）
                     注意：openWakeWord 固定使用 16kHz

            ncpu (int): 计算 mel-spectrogram 和音频特征时使用的 CPU 数量
                       默认为 1（单线程）

            inference_framework (str): 模型推理框架
                                      选项："tflite" 或 "onnx"
                                      默认 "onnx"
                                      tflite 在 x86/ARM64 上通常更高效

            device (str): 运行模型的设备："cpu" 或 "gpu"
                         默认 "cpu"
                         注意：GPU 支持取决于框架和系统配置
                         ONNX + GPU 需要安装 onnxruntime-gpu
        """

        # ====================================================================
        # 步骤 1: 根据推理框架初始化模型
        # ====================================================================

        # --------------------------------------------------------------------
        # 1.1 ONNX 框架初始化
        # --------------------------------------------------------------------
        if inference_framework == "onnx":
            # 尝试导入 ONNX Runtime
            try:
                import onnxruntime as ort
            except ImportError:
                raise ValueError(
                    "Tried to import onnxruntime, but it was not found. "
                    "Please install it using `pip install onnxruntime`"
                )

            # 设置默认模型路径（如果未提供）
            if melspec_model_path == "":
                melspec_model_path = os.path.join(
                    pathlib.Path(__file__).parent.resolve(),
                    "resources", "models", "melspectrogram.onnx"
                )
            if embedding_model_path == "":
                embedding_model_path = os.path.join(
                    pathlib.Path(__file__).parent.resolve(),
                    "resources", "models", "embedding_model.onnx"
                )

            # 验证模型格式
            if ".tflite" in melspec_model_path or ".tflite" in embedding_model_path:
                raise ValueError(
                    "The onnx inference framework is selected, "
                    "but tflite models were provided!"
                )

            # 配置 ONNX Session 选项
            sessionOptions = ort.SessionOptions()
            sessionOptions.inter_op_num_threads = ncpu  # 算子间并行线程数
            sessionOptions.intra_op_num_threads = ncpu  # 算子内并行线程数

            # 加载 Mel-spectrogram 模型
            # 根据 device 参数选择执行提供者（CPU 或 CUDA）
            self.melspec_model = ort.InferenceSession(
                melspec_model_path,
                sess_options=sessionOptions,
                providers=["CUDAExecutionProvider"] if device == "gpu" else ["CPUExecutionProvider"]
            )

            # 记录实际使用的执行提供者（用于后续判断）
            self.onnx_execution_provider = self.melspec_model.get_providers()[0]

            # 创建 mel-spectrogram 预测函数（lambda 简化调用）
            # 输入名称固定为 'input'
            self.melspec_model_predict = lambda x: self.melspec_model.run(None, {'input': x})

            # 加载 Audio Embedding 模型
            self.embedding_model = ort.InferenceSession(
                embedding_model_path,
                sess_options=sessionOptions,
                providers=["CUDAExecutionProvider"] if device == "gpu" else ["CPUExecutionProvider"]
            )

            # 创建 embedding 预测函数
            # 输入名称为 'input_1'，输出需要 squeeze() 去除多余维度
            self.embedding_model_predict = lambda x: self.embedding_model.run(
                None, {'input_1': x}
            )[0].squeeze()

        # --------------------------------------------------------------------
        # 1.2 TFLite 框架初始化
        # --------------------------------------------------------------------
        elif inference_framework == "tflite":
            # 尝试导入 TFLite Runtime（新的 ai-edge-litert）
            try:
                import ai_edge_litert.interpreter as tflite
            except ImportError:
                raise ValueError(
                    "Tried to import the LiteRT runtime, but it was not found."
                    "Please install it using `pip install ai-edge-litert`"
                )

            # 设置默认模型路径
            if melspec_model_path == "":
                melspec_model_path = os.path.join(
                    pathlib.Path(__file__).parent.resolve(),
                    "resources", "models", "melspectrogram.tflite"
                )
            if embedding_model_path == "":
                embedding_model_path = os.path.join(
                    pathlib.Path(__file__).parent.resolve(),
                    "resources", "models", "embedding_model.tflite"
                )

            # 验证模型格式
            if ".onnx" in melspec_model_path or ".onnx" in embedding_model_path:
                raise ValueError(
                    "The tflite inference framework is selected, "
                    "but onnx models were provided!"
                )

            # ----------------------------------------------------------------
            # 初始化 Mel-spectrogram TFLite 模型
            # ----------------------------------------------------------------
            self.melspec_model = tflite.Interpreter(
                model_path=melspec_model_path,
                num_threads=ncpu
            )

            # 设置初始输入大小为 1280 采样点（80ms @ 16kHz）
            # strict=True 表示严格按照指定形状分配内存
            self.melspec_model.resize_tensor_input(0, [1, 1280], strict=True)
            self.melspec_model.allocate_tensors()

            # 获取输入输出张量的索引（用于后续的 set_tensor 和 get_tensor）
            melspec_input_index = self.melspec_model.get_input_details()[0]['index']
            melspec_output_index = self.melspec_model.get_output_details()[0]['index']

            # 记录当前输入大小（用于动态调整）
            self._tflite_current_melspec_input_size = 1280

            # 定义 TFLite mel-spectrogram 预测函数
            # 这个函数处理动态输入大小的情况
            def tflite_melspec_predict(x):
                """
                TFLite Mel-spectrogram 预测函数

                特殊处理：
                - TFLite 模型需要固定的输入形状
                - 如果输入大小改变，需要重新 resize 和 allocate
                - 保持对 1280 采样点的优化（最常见的情况）
                """
                # 如果输入大小不是 1280，需要调整
                if x.shape[1] != 1280:
                    self.melspec_model.resize_tensor_input(0, [1, x.shape[1]], strict=True)
                    self.melspec_model.allocate_tensors()
                    self._tflite_current_melspec_input_size = x.shape[1]

                # 如果之前调整过但现在又是 1280，恢复到默认大小
                elif self._tflite_current_melspec_input_size != 1280:
                    self.melspec_model.resize_tensor_input(0, [1, 1280], strict=True)
                    self.melspec_model.allocate_tensors()
                    self._tflite_current_melspec_input_size = 1280

                # 执行推理
                self.melspec_model.set_tensor(melspec_input_index, x)
                self.melspec_model.invoke()
                return self.melspec_model.get_tensor(melspec_output_index)

            self.melspec_model_predict = tflite_melspec_predict

            # ----------------------------------------------------------------
            # 初始化 Audio Embedding TFLite 模型
            # ----------------------------------------------------------------
            self.embedding_model = tflite.Interpreter(
                model_path=embedding_model_path,
                num_threads=ncpu
            )
            self.embedding_model.allocate_tensors()

            # 获取输入输出张量索引
            embedding_input_index = self.embedding_model.get_input_details()[0]['index']
            embedding_output_index = self.embedding_model.get_output_details()[0]['index']

            # 记录当前批次大小
            self._tflite_current_embedding_batch_size = 1

            # 定义 TFLite embedding 预测函数
            def tflite_embedding_predict(x):
                """
                TFLite Embedding 预测函数

                特殊处理：
                - 支持动态批次大小
                - 输入形状：(batch_size, 76, 32, 1)
                - 76 帧：滑动窗口大小
                - 32：mel bins
                - 1：通道数
                """
                # 如果批次大小改变，需要调整
                if x.shape[0] != 1:
                    self.embedding_model.resize_tensor_input(
                        0, [x.shape[0], 76, 32, 1], strict=True
                    )
                    self.embedding_model.allocate_tensors()
                    self._tflite_current_embedding_batch_size = x.shape[0]

                # 恢复到批次大小 1
                elif self._tflite_current_embedding_batch_size != 1:
                    self.embedding_model.resize_tensor_input(
                        0, [1, 76, 32, 1], strict=True
                    )
                    self.embedding_model.allocate_tensors()
                    self._tflite_current_embedding_batch_size = x.shape[0]

                # 执行推理
                self.embedding_model.set_tensor(embedding_input_index, x)
                self.embedding_model.invoke()
                return self.embedding_model.get_tensor(embedding_output_index).squeeze()

            self.embedding_model_predict = tflite_embedding_predict

        # ====================================================================
        # 步骤 2: 创建数据缓冲区
        # ====================================================================

        # 原始音频数据缓冲区
        # maxlen=sr*10: 最多存储 10 秒的音频
        # 16000 采样点/秒 × 10 秒 = 160,000 个采样点
        # 用途：保存原始 PCM 音频，用于回溯获取历史音频
        self.raw_data_buffer: Deque = deque(maxlen=sr*10)

        # Mel-spectrogram 缓冲区
        # 形状：(76, 32)
        # - 76 帧：滑动窗口大小（embedding 模型的输入要求）
        # - 32：mel bins（频率维度）
        # 初始化为全 1（避免全零导致的数值问题）
        self.melspectrogram_buffer = np.ones((76, 32))

        # Mel-spectrogram 缓冲区最大长度
        # 10 × 97 = 970 帧
        # 97 是 1 秒 16kHz 音频的帧数
        # 因此 970 帧 ≈ 10 秒
        self.melspectrogram_max_len = 10*97

        # 累积的采样点数
        # 记录自上次预处理器调用以来添加到缓冲区的样本数
        # 用于判断是否累积了足够的样本（1280）来进行特征提取
        self.accumulated_samples = 0

        # 原始数据余数
        # 当输入音频不是 1280 的整数倍时，余数部分暂存在这里
        # 下次调用时会与新音频拼接
        self.raw_data_remainder = np.empty(0)

        # 特征缓冲区
        # 使用随机音频初始化，避免启动时的特殊处理
        # np.random.randint(-1000, 1000, 16000*4): 4 秒随机音频
        # _get_embeddings() 返回形状：(frames, 96)
        self.feature_buffer = self._get_embeddings(
            np.random.randint(-1000, 1000, 16000*4).astype(np.int16)
        )

        # 特征缓冲区最大长度
        # 120 帧 ≈ 10 秒（120 × 80ms = 9.6 秒）
        # 保持足够的历史特征用于模型预测
        self.feature_buffer_max_len = 120

    # ========================================================================
    # 重置方法
    # ========================================================================

    def reset(self):
        """
        重置内部缓冲区

        将所有缓冲区恢复到初始状态，清除所有历史数据。

        使用场景：
        - 切换到新的音频源
        - 开始处理新的音频流
        - 测试和调试

        注意：频繁调用此方法可能影响性能，因为需要重新计算初始特征
        """
        # 清空原始音频缓冲区
        self.raw_data_buffer.clear()

        # 重置 mel-spectrogram 缓冲区为全 1
        self.melspectrogram_buffer = np.ones((76, 32))

        # 重置累积样本计数
        self.accumulated_samples = 0

        # 清空音频余数
        self.raw_data_remainder = np.empty(0)

        # 重新初始化特征缓冲区
        self.feature_buffer = self._get_embeddings(
            np.random.randint(-1000, 1000, 16000*4).astype(np.int16)
        )

    # ========================================================================
    # 私有方法：计算 Mel-spectrogram
    # ========================================================================

    def _get_melspectrogram(
        self,
        x: Union[np.ndarray, List],
        melspec_transform: Callable = lambda x: x/10 + 2
    ):
        """
        计算提供的音频样本的 mel-spectrogram

        Mel-spectrogram 是音频的时频表示，将音频信号从时域转换到频域。
        使用 mel 尺度（模拟人耳的感知特性）表示频率。

        Args:
            x (Union[np.ndarray, List]): 输入音频数据
                                         必须是 16-bit PCM 格式

            melspec_transform (Callable): 转换 mel-spectrogram 的函数
                                         默认：x/10 + 2
                                         这个转换使 ONNX 模型的输出接近
                                         TensorFlow 原生实现

        Returns:
            np.ndarray: 计算得到的 mel-spectrogram
                       形状：(frames, 32)
                       - frames: 时间维度，取决于输入长度
                       - 32: mel bins（频率维度）

        工作原理：
        1. 验证输入格式（必须是 16-bit 整数）
        2. 调整形状为模型期望的格式
        3. 运行 mel-spectrogram 模型
        4. 应用转换函数
        """
        # ====================================================================
        # 步骤 1: 准备输入数据
        # ====================================================================

        # 转换列表为 numpy 数组
        x = np.array(x).astype(np.int16) if isinstance(x, list) else x

        # 验证数据类型（必须是 16-bit PCM）
        if x.dtype != np.int16:
            raise ValueError(
                "Input data must be 16-bit integers (i.e., 16-bit PCM audio)."
                f"You provided {x.dtype} data."
            )

        # 确保有 batch 维度：(samples,) → (1, samples)
        x = x[None, ] if len(x.shape) < 2 else x

        # 转换为 float32（模型输入要求）
        x = x.astype(np.float32) if x.dtype != np.float32 else x

        # ====================================================================
        # 步骤 2: 计算 mel-spectrogram
        # ====================================================================

        # 运行模型
        # outputs[0]: mel-spectrogram 输出
        outputs = self.melspec_model_predict(x)
        spec = np.squeeze(outputs[0])

        # ====================================================================
        # 步骤 3: 应用转换
        # ====================================================================

        # 默认转换：x/10 + 2
        # 这个转换使输出与 Google TensorFlow 模型更接近
        # 可以通过参数自定义其他转换
        spec = melspec_transform(spec)

        return spec

    # ========================================================================
    # 私有方法：从 Mel-spectrogram 计算 Embeddings
    # ========================================================================

    def _get_embeddings_from_melspec(self, melspec):
        """
        从 mel-spectrogram 输入计算 Google speech_embedding 特征

        这是特征提取的第二阶段，将 mel-spectrogram 转换为高级语音嵌入。

        Args:
            melspec (np.ndarray): 输入 mel-spectrogram
                                 形状：(76, 32) 或 (batch, 76, 32)
                                 - 76 帧：固定窗口大小
                                 - 32：mel bins

        Returns:
            np.ndarray: 计算得到的音频特征/嵌入
                       形状：(96,) 或 (batch, 96)
                       - 96：embedding 维度

        注意：
        - Embedding 模型期望固定的 76 帧输入
        - 这对应约 780ms 的音频（76 × 10.3ms）
        """
        # 确保有 batch 维度
        if melspec.shape[0] != 1:
            melspec = melspec[None, ]

        # 运行 embedding 模型
        embedding = self.embedding_model_predict(melspec)

        return embedding

    # ========================================================================
    # 私有方法：完整的 Embeddings 计算（音频 → 特征）
    # ========================================================================

    def _get_embeddings(
        self,
        x: np.ndarray,
        window_size: int = 76,
        step_size: int = 8,
        **kwargs
    ):
        """
        计算音频样本的完整 embeddings（两阶段）

        这是一个便捷方法，组合了 mel-spectrogram 提取和 embedding 提取。
        使用滑动窗口机制处理整个音频序列。

        Args:
            x (np.ndarray): 输入音频数据，16-bit PCM

            window_size (int): 滑动窗口大小（帧数）
                              默认 76 帧 ≈ 780ms
                              这是 embedding 模型的固定输入要求

            step_size (int): 滑动窗口步长（帧数）
                            默认 8 帧 ≈ 80ms
                            较小的步长提供更密集的特征
                            较大的步长计算更快但时间分辨率更低

            **kwargs: 传递给 _get_melspectrogram 的其他参数

        Returns:
            np.ndarray: 音频 embeddings
                       形状：(n_windows, 96)
                       - n_windows: 滑动窗口数量
                       - 96: embedding 维度

        工作原理：
        1. 计算整个音频的 mel-spectrogram
        2. 使用滑动窗口提取 76 帧的片段
        3. 对每个窗口计算 embedding
        4. 返回所有窗口的 embeddings

        示例：
            如果输入 4 秒音频（64000 采样点）：
            - Mel-spectrogram: ~388 帧
            - 滑动窗口：步长 8，窗口 76
            - 窗口数：(388 - 76) // 8 + 1 = 40 个
            - 输出形状：(40, 96)
        """
        # ====================================================================
        # 步骤 1: 计算 mel-spectrogram
        # ====================================================================

        spec = self._get_melspectrogram(x, **kwargs)

        # ====================================================================
        # 步骤 2: 滑动窗口提取
        # ====================================================================

        windows = []
        # 以步长 8 遍历 mel-spectrogram
        for i in range(0, spec.shape[0], 8):
            window = spec[i:i+window_size]
            # 只保留完整的窗口（76 帧）
            # 不足 76 帧的窗口被截断（忽略音频末尾）
            if window.shape[0] == window_size:
                windows.append(window)

        # ====================================================================
        # 步骤 3: 批量计算 embeddings
        # ====================================================================

        # 准备批次数据
        # 形状：(n_windows, 76, 32, 1)
        # 最后的 1 是通道维度（embedding 模型期望 4D 输入）
        batch = np.expand_dims(np.array(windows), axis=-1).astype(np.float32)

        # 运行 embedding 模型
        embedding = self.embedding_model_predict(batch)

        return embedding

    # ========================================================================
    # 公共方法：获取 Embedding 形状
    # ========================================================================

    def get_embedding_shape(self, audio_length: float, sr: int = 16000):
        """
        确定给定音频片段长度的输出 embedding 数组大小

        这是一个实用函数，帮助预测特征提取后的数组形状。
        对于分配内存和验证数据维度很有用。

        Args:
            audio_length (float): 音频长度（秒）
            sr (int): 采样率（默认 16000 Hz）

        Returns:
            tuple: Embedding 数组的形状 (n_frames, 96)

        工作原理：
        - 生成指定长度的随机音频
        - 计算其 embeddings
        - 返回输出形状

        示例：
            >>> preprocessor = AudioFeatures()
            >>> shape = preprocessor.get_embedding_shape(4.0)  # 4 秒音频
            >>> print(shape)
            (40, 96)  # 40 帧，每帧 96 维
        """
        # 生成随机音频数据
        x = (np.random.uniform(-1, 1, int(audio_length*sr))*32767).astype(np.int16)

        # 计算 embeddings 并返回形状
        return self._get_embeddings(x).shape

    # ========================================================================
    # 私有方法：批量计算 Mel-spectrogram
    # ========================================================================

    def _get_melspectrogram_batch(self, x, batch_size=128, ncpu=1):
        """
        批量计算输入音频样本的 mel-spectrogram

        这是一个优化的批量处理方法，适用于处理大量音频数据。
        支持多线程（CPU）和 GPU 加速。

        性能说明：
        最优性能取决于 device、batch_size 和 ncpu 的交互。
        建议用户实验不同的参数组合，通常可以看到 1-4 倍的性能差异。

        Args:
            x (ndarray): 16kHz 输入音频数据
                        形状：(N, samples)
                        假设所有音频长度相同

            batch_size (int): 批次大小（默认 128）
                             较大的批次可以提高 GPU 利用率
                             较小的批次减少内存占用

            ncpu (int): CPU 线程数（默认 1）
                       仅在 CPU 执行时有效
                       GPU 执行时此参数无效

        Returns:
            ndarray: Mel-spectrograms
                    形状：(N, frames, 32)
                    - N: 音频数量
                    - frames: 时间帧数
                    - 32: mel bins

        优化策略：
        - CPU: 使用 ThreadPool 并行处理
        - GPU: 直接批量处理
        """
        # ====================================================================
        # 步骤 1: 准备多线程池（如果需要）
        # ====================================================================

        pool = None
        # 只有在 CPU 执行时才使用多线程
        if "CPU" in self.onnx_execution_provider:
            pool = ThreadPool(processes=ncpu)

        # ====================================================================
        # 步骤 2: 计算输出形状并分配内存
        # ====================================================================

        # 计算帧数
        # 每 160 个采样点一帧，减去 3 帧的边界
        n_frames = int(np.ceil(x.shape[1]/160-3))

        # Mel bins 固定为 32（由模型决定）
        mel_bins = 32

        # 预分配输出数组
        melspecs = np.empty((x.shape[0], n_frames, mel_bins), dtype=np.float32)

        # ====================================================================
        # 步骤 3: 批量处理
        # ====================================================================

        for i in range(0, max(batch_size, x.shape[0]), batch_size):
            batch = x[i:i+batch_size]

            # 方式 A: GPU 执行
            if "CUDA" in self.onnx_execution_provider:
                # GPU 可以直接处理整个批次
                result = self._get_melspectrogram(batch)

            # 方式 B: CPU 多线程执行
            elif pool:
                # 计算每个线程的数据块大小
                chunksize = batch.shape[0]//ncpu if batch.shape[0] >= ncpu else 1

                # 使用 ThreadPool.map 并行处理
                # 每个线程处理 chunksize 个样本
                result = np.array(pool.map(
                    self._get_melspectrogram,
                    batch,
                    chunksize=chunksize
                ))

            # 存储结果
            melspecs[i:i+batch_size, :, :] = result.squeeze()

        # ====================================================================
        # 步骤 4: 清理资源
        # ====================================================================

        if pool:
            pool.close()

        return melspecs

    # ========================================================================
    # 私有方法：批量计算 Embeddings
    # ========================================================================

    def _get_embeddings_batch(self, x, batch_size=128, ncpu=1):
        """
        批量计算输入 mel-spectrograms 的 embeddings

        类似于 _get_melspectrogram_batch，这是一个优化的批量处理方法。

        性能说明：
        最优性能取决于 device、batch_size 和 ncpu 的交互。
        建议实验不同参数以找到最佳配置。

        Args:
            x (ndarray): Mel-spectrograms
                        形状：(N, frames, 32)
                        假设所有 mel-spectrograms 形状相同

            batch_size (int): 批次大小（默认 128）

            ncpu (int): CPU 线程数（默认 1）
                       仅在 CPU 执行时有效

        Returns:
            ndarray: Embeddings
                    形状：(N, frames, 96)
                    - N: mel-spectrogram 数量
                    - frames: 时间帧数（滑动窗口数）
                    - 96: embedding 维度
        """
        # ====================================================================
        # 步骤 1: 验证输入
        # ====================================================================

        # Embedding 模型要求至少 76 帧
        if x.shape[1] < 76:
            raise ValueError(
                "Embedding model requires the input melspectrograms "
                "to have at least 76 frames"
            )

        # ====================================================================
        # 步骤 2: 准备多线程池（如果需要）
        # ====================================================================

        pool = None
        if "CPU" in self.onnx_execution_provider:
            pool = ThreadPool(processes=ncpu)

        # ====================================================================
        # 步骤 3: 计算输出形状并分配内存
        # ====================================================================

        # 计算滑动窗口数量
        # (总帧数 - 窗口大小) // 步长 + 1
        n_frames = (x.shape[1] - 76)//8 + 1

        # Embedding 维度固定为 96
        embedding_dim = 96

        # 预分配输出数组
        embeddings = np.empty((x.shape[0], n_frames, embedding_dim), dtype=np.float32)

        # ====================================================================
        # 步骤 4: 提取滑动窗口并批量处理
        # ====================================================================

        batch = []  # 存储当前批次的窗口
        ndcs = []   # 记录每个窗口对应的原始索引

        for ndx, melspec in enumerate(x):
            window_size = 76

            # 对每个 mel-spectrogram 提取滑动窗口
            for i in range(0, melspec.shape[0], 8):
                window = melspec[i:i+window_size]
                # 只保留完整窗口（忽略太短的窗口，截断片段末尾）
                if window.shape[0] == window_size:
                    batch.append(window)
            ndcs.append(ndx)

            # 当批次满了或处理完所有数据时，执行推理
            if len(batch) >= batch_size or ndx+1 == x.shape[0]:
                batch = np.array(batch).astype(np.float32)

                # 方式 A: GPU 执行
                if "CUDA" in self.onnx_execution_provider:
                    result = self.embedding_model_predict(batch)

                # 方式 B: CPU 多线程执行
                elif pool:
                    chunksize = batch.shape[0]//ncpu if batch.shape[0] >= ncpu else 1
                    result = np.array(pool.map(
                        self._get_embeddings_from_melspec,
                        batch,
                        chunksize=chunksize
                    ))

                # 将结果分配回对应的位置
                # 每个 mel-spectrogram 有 n_frames 个窗口
                for j, ndx2 in zip(range(0, result.shape[0], n_frames), ndcs):
                    embeddings[ndx2, :, :] = result[j:j+n_frames]

                # 重置批次
                batch = []
                ndcs = []

        # ====================================================================
        # 步骤 5: 清理资源
        # ====================================================================

        if pool:
            pool.close()

        return embeddings

    # ========================================================================
    # 公共方法：嵌入音频片段
    # ========================================================================

    def embed_clips(self, x, batch_size=128, ncpu=1):
        """
        批量计算输入音频片段的 embeddings

        这是一个高级公共方法，组合了 mel-spectrogram 和 embedding 提取。
        适用于离线处理大量音频数据，如训练数据准备。

        性能说明：
        最优性能取决于 device、batch_size 和 ncpu 的交互。
        建议实验不同参数以找到最佳配置，通常可以看到 1-4 倍的性能差异。

        Args:
            x (ndarray): 16kHz 输入音频数据
                        形状：(N, samples)
                        假设所有音频长度相同

            batch_size (int): 批次大小（默认 128）

            ncpu (int): CPU 线程数（默认 1）
                       仅在 CPU 执行时有效
                       GPU 执行时无效

        Returns:
            ndarray: 音频片段的 embeddings
                    形状：(N, frames, 96)
                    - N: 音频片段数量
                    - frames: 时间帧数
                    - 96: embedding 维度

        使用示例：
            >>> preprocessor = AudioFeatures()
            >>> audio_clips = np.random.randint(-32768, 32767, (1000, 16000*4), dtype=np.int16)
            >>> features = preprocessor.embed_clips(audio_clips, batch_size=128, ncpu=4)
            >>> print(features.shape)
            (1000, 40, 96)  # 1000 个片段，每个 40 帧，96 维
        """
        # ====================================================================
        # 步骤 1: 计算 mel-spectrograms
        # ====================================================================

        melspecs = self._get_melspectrogram_batch(x, batch_size=batch_size, ncpu=ncpu)

        # ====================================================================
        # 步骤 2: 从 mel-spectrograms 计算 embeddings
        # ====================================================================

        # 添加通道维度：(N, frames, 32) → (N, frames, 32, 1)
        # Embedding 模型期望 4D 输入
        embeddings = self._get_embeddings_batch(
            melspecs[:, :, :, None],
            batch_size=batch_size,
            ncpu=ncpu
        )

        return embeddings

    # ========================================================================
    # 私有方法：流式 Mel-spectrogram 计算
    # ========================================================================

    def _streaming_melspectrogram(self, n_samples):
        """
        流式计算 mel-spectrogram

        注意：存在一些轻微的数值问题，取决于底层音频数据。
        流式方法的结果与计算整个片段的 mel-spectrogram 不完全相同。
        目前不清楚这种差异是否显著影响模型性能。
        特别是使用 0 或非常小的值填充时会明显看到差异。

        Args:
            n_samples (int): 要处理的采样点数

        工作原理：
        1. 从 raw_data_buffer 获取最近的音频
        2. 计算 mel-spectrogram
        3. 添加到 melspectrogram_buffer
        4. 维护缓冲区最大长度
        """
        # 验证缓冲区中有足够的数据
        # 至少需要 400 个采样点（25ms @ 16kHz）
        if len(self.raw_data_buffer) < 400:
            raise ValueError(
                "The number of input frames must be at least "
                "400 samples @ 16khz (25 ms)!"
            )

        # 计算 mel-spectrogram 并添加到缓冲区
        # 获取最近的 n_samples + 480 采样点（3 × 160）
        # 额外的 480 采样点用于边界处理
        self.melspectrogram_buffer = np.vstack(
            (
                self.melspectrogram_buffer,
                self._get_melspectrogram(
                    list(self.raw_data_buffer)[-n_samples-160*3:]
                )
            )
        )

        # 维护缓冲区最大长度（10 秒）
        if self.melspectrogram_buffer.shape[0] > self.melspectrogram_max_len:
            self.melspectrogram_buffer = self.melspectrogram_buffer[-self.melspectrogram_max_len:, :]

    # ========================================================================
    # 私有方法：缓冲原始音频数据
    # ========================================================================

    def _buffer_raw_data(self, x):
        """
        将原始音频数据添加到输入缓冲区

        Args:
            x: 音频数据，可以是 numpy 数组或列表

        工作原理：
        - 将新音频追加到 raw_data_buffer
        - deque 自动维护最大长度（10 秒）
        - 当超过最大长度时，自动丢弃最旧的数据
        """
        # 转换为列表并扩展到缓冲区
        self.raw_data_buffer.extend(x.tolist() if isinstance(x, np.ndarray) else x)

    # ========================================================================
    # 私有方法：流式特征提取
    # ========================================================================

    def _streaming_features(self, x):
        """
        流式特征提取的核心方法

        这个方法处理任意长度的输入音频，累积到 1280 采样点（80ms）时
        才进行特征提取。这确保了特征提取的时间一致性。

        Args:
            x: 输入音频数据（numpy 数组）

        Returns:
            int: 已处理的采样点数
                如果累积了足够样本并完成处理，返回处理的样本数
                否则返回当前累积的样本数

        工作流程：
        1. 处理余数（上次未处理完的音频）
        2. 累积新音频到缓冲区
        3. 当累积 ≥ 1280 采样点时，进行特征提取
        4. 更新所有缓冲区
        5. 返回处理状态
        """
        # ====================================================================
        # 步骤 1: 初始化和处理余数
        # ====================================================================

        processed_samples = 0

        # 如果有上次未处理完的余数，先拼接
        if self.raw_data_remainder.shape[0] != 0:
            x = np.concatenate((self.raw_data_remainder, x))
            self.raw_data_remainder = np.empty(0)

        # ====================================================================
        # 步骤 2: 处理音频数据，确保 1280 对齐
        # ====================================================================

        # 如果累积的样本足够进行特征提取（≥ 1280）
        if self.accumulated_samples + x.shape[0] >= 1280:
            # 计算余数
            remainder = (self.accumulated_samples + x.shape[0]) % 1280

            # 情况 A: 有余数，需要保存
            if remainder != 0:
                # 分离出整数倍的部分
                x_even_chunks = x[0:-remainder]
                self._buffer_raw_data(x_even_chunks)
                self.accumulated_samples += len(x_even_chunks)

                # 保存余数部分到下次处理
                self.raw_data_remainder = x[-remainder:]

            # 情况 B: 正好是 1280 的整数倍
            elif remainder == 0:
                self._buffer_raw_data(x)
                self.accumulated_samples += x.shape[0]
                self.raw_data_remainder = np.empty(0)

        # 样本不足 1280，继续累积
        else:
            self.accumulated_samples += x.shape[0]
            self._buffer_raw_data(x)

        # ====================================================================
        # 步骤 3: 如果累积了足够样本，计算特征
        # ====================================================================

        # 只有当累积样本是 1280 的整数倍时才处理
        if self.accumulated_samples >= 1280 and self.accumulated_samples % 1280 == 0:
            # ------------------------------------------------------------
            # 3.1 计算 mel-spectrogram
            # ------------------------------------------------------------
            self._streaming_melspectrogram(self.accumulated_samples)

            # ------------------------------------------------------------
            # 3.2 基于更新的 mel-spectrogram 计算音频特征
            # ------------------------------------------------------------

            # 对每个 80ms 块计算特征
            # accumulated_samples//1280: 有多少个 80ms 块
            for i in np.arange(self.accumulated_samples//1280-1, -1, -1):
                # 计算索引
                # 每个块对应 mel-spectrogram 中的 8 帧
                ndx = -8*i
                ndx = ndx if ndx != 0 else len(self.melspectrogram_buffer)

                # 提取 76 帧的窗口（embedding 模型的输入）
                # 形状：(1, 76, 32, 1)
                x = self.melspectrogram_buffer[-76 + ndx:ndx].astype(np.float32)[None, :, :, None]

                # 确保窗口完整（76 帧）
                if x.shape[1] == 76:
                    # 计算 embedding 并添加到特征缓冲区
                    self.feature_buffer = np.vstack((
                        self.feature_buffer,
                        self.embedding_model_predict(x)
                    ))

            # ------------------------------------------------------------
            # 3.3 重置累积样本计数
            # ------------------------------------------------------------
            processed_samples = self.accumulated_samples
            self.accumulated_samples = 0

        # ====================================================================
        # 步骤 4: 维护特征缓冲区最大长度
        # ====================================================================

        if self.feature_buffer.shape[0] > self.feature_buffer_max_len:
            self.feature_buffer = self.feature_buffer[-self.feature_buffer_max_len:, :]

        # ====================================================================
        # 步骤 5: 返回处理状态
        # ====================================================================

        # 如果有处理样本，返回处理数；否则返回累积数
        return processed_samples if processed_samples != 0 else self.accumulated_samples

    # ========================================================================
    # 公共方法：获取特征
    # ========================================================================

    def get_features(self, n_feature_frames: int = 16, start_ndx: int = -1):
        """
        从特征缓冲区获取指定数量的特征帧

        这个方法用于从内部特征缓冲区提取特征，供唤醒词模型使用。

        Args:
            n_feature_frames (int): 要获取的特征帧数
                                   默认 16 帧
                                   唤醒词模型通常需要 16 帧作为输入

            start_ndx (int): 起始索引
                            默认 -1，表示从最后开始
                            可以指定其他负数索引来获取历史特征

        Returns:
            np.ndarray: 特征数组
                       形状：(1, n_feature_frames, 96)
                       - 1: batch 维度
                       - n_feature_frames: 时间维度
                       - 96: 特征维度

        使用示例：
            # 获取最近 16 帧（默认）
            features = preprocessor.get_features()

            # 获取倒数第 16-32 帧
            features = preprocessor.get_features(16, start_ndx=-32)
        """
        if start_ndx != -1:
            # 计算结束索引
            end_ndx = start_ndx + int(n_feature_frames) \
                if start_ndx + n_feature_frames != 0 else len(self.feature_buffer)
            # 提取指定范围的特征
            return self.feature_buffer[start_ndx:end_ndx, :][None, ].astype(np.float32)
        else:
            # 提取最后 n 帧
            return self.feature_buffer[int(-1*n_feature_frames):, :][None, ].astype(np.float32)

    # ========================================================================
    # __call__ 方法（使对象可调用）
    # ========================================================================

    def __call__(self, x):
        """
        使 AudioFeatures 对象可调用

        这是一个便捷方法，当对象像函数一样被调用时执行流式特征提取。

        Args:
            x: 输入音频数据

        Returns:
            int: 已处理的采样点数

        使用示例：
            >>> preprocessor = AudioFeatures()
            >>> audio_chunk = np.random.randint(-32768, 32767, 1280, dtype=np.int16)
            >>> n_processed = preprocessor(audio_chunk)
            >>> print(f"处理了 {n_processed} 个采样点")
            处理了 1280 个采样点
        """
        return self._streaming_features(x)


# ============================================================================
# 批量预测函数
# ============================================================================

def bulk_predict(
    file_paths: List[str],
    wakeword_models: List[str],
    prediction_function: str = 'predict_clip',
    ncpu: int = 1,
    inference_framework: str = "tflite",
    **kwargs
):
    """
    使用多进程并行批量预测输入文件

    这是一个高性能批量处理工具，适用于评估大量音频文件。
    使用 Python 的 multiprocessing 模块实现真正的并行处理。

    Args:
        file_paths (List[str]): 要预测的输入文件列表
                               每个文件应该是 16kHz 16-bit PCM WAV 格式

        wakeword_models (List[str]): 唤醒词模型文件路径列表
                                    可以是 .onnx 或 .tflite 文件

        prediction_function (str): 用于预测的方法名称
                                  默认是 'predict_clip' 方法
                                  也可以使用其他 Model 类的方法

        ncpu (int): 创建的进程数（最多到可用 CPU 数）
                   默认 1
                   建议设置为 CPU 核心数以最大化性能

        inference_framework (str): 推理框架
                                  选项："tflite" 或 "onnx"
                                  默认 "tflite"

        **kwargs: 传递给模型初始化或指定预测函数的其他关键字参数
                 例如：threshold, patience, chunk_size 等

    Returns:
        dict: 包含每个文件预测结果的字典
             键：文件路径
             值：预测结果（通常是帧级预测列表）

    工作原理：
    1. 将文件列表分成 ncpu 个块
    2. 为每个块创建一个独立进程
    3. 每个进程创建自己的 Model 实例
    4. 并行处理文件
    5. 通过 Queue 收集结果
    6. 合并所有结果并返回

    使用示例：
        >>> file_list = ['audio1.wav', 'audio2.wav', 'audio3.wav']
        >>> models = ['alexa.tflite']
        >>> results = bulk_predict(
        ...     file_list,
        ...     models,
        ...     ncpu=4,
        ...     threshold=0.5
        ... )
        >>> for file, predictions in results.items():
        ...     print(f"{file}: {len(predictions)} 帧")
    """
    # ====================================================================
    # 步骤 1: 分割文件列表
    # ====================================================================

    # 计算每个进程处理的文件数
    n_batches = max(1, len(file_paths)//ncpu)
    remainder = len(file_paths) % ncpu

    # 创建数据块
    chunks = [file_paths[i:i+n_batches]
              for i in range(0, max(1, len(file_paths)-remainder), n_batches)]

    # 分配余数文件到前面的块
    for i in range(1, remainder+1):
        chunks[i-1].append(file_paths[-1*i])

    # ====================================================================
    # 步骤 2: 创建进程和模型
    # ====================================================================

    ps = []      # 进程列表
    mdls = []    # 模型列表
    q: Queue = Queue()  # 进程间通信队列

    for chunk in chunks:
        # 过滤出适用于 Model.__init__ 的参数
        filtered_kwargs = {
            key: value for key, value in kwargs.items()
            if key in openwakeword.Model.__init__.__code__.co_varnames
        }

        # 创建 Model 实例
        oww = openwakeword.Model(
            wakeword_models=wakeword_models,
            inference_framework=inference_framework,
            **filtered_kwargs
        )
        mdls.append(oww)

        # 定义进程工作函数
        def f(clips):
            """
            进程工作函数：处理分配的音频文件

            Args:
                clips: 要处理的文件路径列表
            """
            results = []
            for clip in clips:
                # 获取预测函数
                func = getattr(mdls[-1], prediction_function)

                # 过滤出适用于预测函数的参数
                filtered_kwargs = {
                    key: value for key, value in kwargs.items()
                    if key in func.__code__.co_varnames
                }

                # 执行预测并保存结果
                results.append({clip: func(clip, **filtered_kwargs)})

            # 通过队列发送结果
            q.put(results)

        # 创建进程
        ps.append(Process(target=f, args=(chunk,)))

    # ====================================================================
    # 步骤 3: 启动所有进程
    # ====================================================================

    for p in ps:
        p.start()

    # ====================================================================
    # 步骤 4: 收集结果
    # ====================================================================

    results = []
    for p in ps:
        # 等待队列有数据
        while q.empty():
            time.sleep(0.01)
        results.extend(q.get())

    # ====================================================================
    # 步骤 5: 整合结果并返回
    # ====================================================================

    # 将结果列表转换为字典
    # 每个结果是 {文件路径: 预测结果}
    return {list(i.keys())[0]: list(i.values())[0] for i in results}


# ============================================================================
# 从生成器计算特征
# ============================================================================

def compute_features_from_generator(
    generator,
    n_total,
    clip_duration,
    output_file,
    device="cpu",
    ncpu=1
):
    """
    从生成器计算音频特征

    这个函数处理由生成器产生的音频数据，计算特征并保存到磁盘。
    使用内存映射数组（memmap）可以处理超过可用内存的大规模数据。

    Args:
        generator (Generator): 产生音频数据的生成器
                              应该生成形状为 (batch_size, samples) 的数组
                              包含 16-bit PCM 音频数据

        n_total (int): 生成器将产生的总行数（音频片段数）
                      理想情况下应该精确，但也可以是近似值
                      输出 .npy 文件会自动修剪以删除空值

        clip_duration (float): 生成器产生的音频持续时间（采样点数）
                              例如：16000 表示 1 秒音频 @ 16kHz

        output_file (str): 输出文件（.npy）包含音频特征
                          使用 memmap 数组写入，可以远大于可用内存

        device (str): 计算特征使用的设备（"cpu" 或 "gpu"）
                     默认 "cpu"

        ncpu (int): 处理音频特征时使用的核心数（CPU 计算时）
                   默认 1

    Returns:
        None (结果保存到文件)

    工作原理：
    1. 创建 AudioFeatures 对象
    2. 确定输出形状并创建 memmap 文件
    3. 从生成器逐批获取音频
    4. 计算特征并写入文件
    5. 修剪空行

    使用示例：
        >>> def audio_generator():
        ...     for i in range(100):
        ...         # 生成 10 个 4 秒音频片段
        ...         yield np.random.randint(-32768, 32767, (10, 16000*4), dtype=np.int16)
        ...
        >>> compute_features_from_generator(
        ...     audio_generator(),
        ...     n_total=1000,
        ...     clip_duration=16000*4,
        ...     output_file='features.npy',
        ...     ncpu=4
        ... )
    """
    # ====================================================================
    # 步骤 1: 导入和初始化
    # ====================================================================

    # 导入数据处理函数
    from openwakeword.data import trim_mmap

    # 创建音频特征对象
    F = AudioFeatures(device=device)

    # ====================================================================
    # 步骤 2: 确定输出形状并创建输出文件
    # ====================================================================

    # 计算单个音频片段的特征形状
    n_feature_cols = F.get_embedding_shape(clip_duration/16000)

    # 输出形状：(n_total, n_frames, 96)
    output_shape = (n_total, n_feature_cols[0], n_feature_cols[1])

    # 创建内存映射文件
    # mode='w+': 写入模式
    # dtype=np.float32: 特征数据类型
    fp = open_memmap(output_file, mode='w+', dtype=np.float32, shape=output_shape)

    # ====================================================================
    # 步骤 3: 处理第一批数据以确定批次大小
    # ====================================================================

    row_counter = 0
    audio_data = next(generator)
    batch_size = audio_data.shape[0]

    # 验证 n_total 是否合理
    if batch_size > n_total:
        raise ValueError(
            f"The value of 'n_total' ({n_total}) is less than the batch size ({batch_size})."
            " Please increase 'n_total' to be >= batch size."
        )

    # 计算特征并保存
    features = F.embed_clips(audio_data, batch_size=batch_size)
    fp[row_counter:row_counter+features.shape[0], :, :] = features
    row_counter += features.shape[0]
    fp.flush()  # 确保数据写入磁盘

    # ====================================================================
    # 步骤 4: 处理剩余数据
    # ====================================================================

    for audio_data in tqdm(generator, total=n_total//batch_size, desc="Computing features"):
        # 如果已经处理了足够的行，停止
        if row_counter >= n_total:
            break

        # 计算特征
        features = F.embed_clips(audio_data, batch_size=batch_size, ncpu=ncpu)

        # 如果超出预期，截断
        if row_counter + features.shape[0] > n_total:
            features = features[0:n_total-row_counter]

        # 保存到文件
        fp[row_counter:row_counter+features.shape[0], :, :] = features
        row_counter += features.shape[0]
        fp.flush()

    # ====================================================================
    # 步骤 5: 修剪空行
    # ====================================================================

    # 删除 memmap 数组中的空行（如果 n_total 是近似值）
    trim_mmap(output_file)


# ============================================================================
# 文件下载函数
# ============================================================================

def download_file(url, target_directory, file_size=None):
    """
    从 URL 下载文件，带进度条

    使用 requests 库实现的简单下载函数，带有 tqdm 进度条。

    Args:
        url (str): 文件的 URL
        target_directory (str): 保存文件的目标目录
        file_size (int, optional): 文件大小（字节）
                                  如果提供，用于进度条
                                  如果不提供，从响应头获取

    Returns:
        None (文件保存到磁盘)

    使用示例：
        >>> download_file(
        ...     'https://github.com/.../model.onnx',
        ...     './models',
        ...     file_size=1024000
        ... )
    """
    # 从 URL 提取文件名
    local_filename = url.split('/')[-1]

    # 流式下载文件
    with requests.get(url, stream=True) as r:
        # 创建进度条
        if file_size is not None:
            progress_bar = tqdm(
                total=file_size,
                unit='iB',
                unit_scale=True,
                desc=f"{local_filename}"
            )
        else:
            # 从响应头获取文件大小
            total_size = int(r.headers.get('content-length', 0))
            progress_bar = tqdm(
                total=total_size,
                unit='iB',
                unit_scale=True,
                desc=f"{local_filename}"
            )

        # 写入文件
        with open(os.path.join(target_directory, local_filename), 'wb') as f:
            # 逐块读取和写入
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
                progress_bar.update(len(chunk))

    progress_bar.close()


# ============================================================================
# 模型下载函数
# ============================================================================

def download_models(
    model_names: List[str] = [],
    target_directory: str = os.path.join(
        pathlib.Path(__file__).parent.resolve(),
        "resources", "models"
    )
):
    """
    从 openWakeWord GitHub 仓库的 release assets 下载指定模型

    使用 openwakeword/__init__.py 中 MODELS 字典的官方 URL。

    Args:
        model_names (List[str]): 要下载的模型名称列表
                                例如：['hey_jarvis_v0.1']
                                ONNX 和 TFLite 模型都会被下载
                                如果不提供（默认），将下载所有模型的最新版本

        target_directory (str): 保存模型的目录
                               默认为 openWakeWord 安装位置
                               （即 `resources/models` 目录）

    Returns:
        None (模型保存到磁盘)

    使用示例：
        # 下载特定模型
        >>> download_models(['alexa', 'hey_jarvis'])

        # 下载所有模型
        >>> download_models()

        # 下载到自定义目录
        >>> download_models(['alexa'], target_directory='./my_models')
    """
    # ====================================================================
    # 步骤 1: 验证参数
    # ====================================================================

    if not isinstance(model_names, list):
        raise ValueError("The model_names argument must be a list of strings")

    # ====================================================================
    # 步骤 2: 创建目标目录
    # ====================================================================

    if not os.path.exists(target_directory):
        os.makedirs(target_directory)

    # ====================================================================
    # 步骤 3: 下载特征提取模型（总是需要）
    # ====================================================================

    for feature_model in openwakeword.FEATURE_MODELS.values():
        # 检查文件是否已存在
        if not os.path.exists(
            os.path.join(target_directory, feature_model["download_url"].split("/")[-1])
        ):
            # 下载 TFLite 版本
            download_file(feature_model["download_url"], target_directory)
            # 下载 ONNX 版本
            download_file(
                feature_model["download_url"].replace(".tflite", ".onnx"),
                target_directory
            )

    # ====================================================================
    # 步骤 4: 下载 VAD 模型（总是需要）
    # ====================================================================

    for vad_model in openwakeword.VAD_MODELS.values():
        if not os.path.exists(
            os.path.join(target_directory, vad_model["download_url"].split("/")[-1])
        ):
            download_file(vad_model["download_url"], target_directory)

    # ====================================================================
    # 步骤 5: 获取所有官方模型 URL
    # ====================================================================

    official_model_urls = [i["download_url"] for i in openwakeword.MODELS.values()]
    official_model_names = [i["download_url"].split("/")[-1] for i in openwakeword.MODELS.values()]

    # ====================================================================
    # 步骤 6: 下载指定的模型或所有模型
    # ====================================================================

    if model_names != []:
        # 下载指定的模型
        for model_name in model_names:
            # 查找匹配的 URL
            url = [i for i, j in zip(official_model_urls, official_model_names)
                   if model_name in j]
            if url != []:
                if not os.path.exists(
                    os.path.join(target_directory, url[0].split("/")[-1])
                ):
                    # 下载 TFLite 版本
                    download_file(url[0], target_directory)
                    # 下载 ONNX 版本
                    download_file(url[0].replace(".tflite", ".onnx"), target_directory)
    else:
        # 下载所有官方模型
        for official_model_url in official_model_urls:
            if not os.path.exists(
                os.path.join(target_directory, official_model_url.split("/")[-1])
            ):
                # 下载 TFLite 版本
                download_file(official_model_url, target_directory)
                # 下载 ONNX 版本
                download_file(official_model_url.replace(".tflite", ".onnx"), target_directory)


# ============================================================================
# 参数重命名装饰器
# ============================================================================

# Handle deprecated arguments and naming (thanks to https://stackoverflow.com/a/74564394)
def re_arg(kwarg_map):
    """
    处理废弃参数和重命名的装饰器

    这个装饰器用于向后兼容性，允许旧的参数名继续工作，
    同时发出警告提示用户使用新的参数名。

    Args:
        kwarg_map (dict): 参数映射字典
                         键：旧参数名
                         值：新参数名

    Returns:
        decorator: 装饰器函数

    使用示例：
        >>> @re_arg({"old_param": "new_param"})
        ... def my_function(new_param=10):
        ...     print(new_param)
        ...
        >>> my_function(old_param=20)  # 使用旧参数名
        WARNING: keyword argument 'old_param' is no longer valid...
        20

    在 openWakeWord 中的使用：
    - Model.__init__ 使用此装饰器处理 "wakeword_model_paths" → "wakeword_models"
    """
    def decorator(func):
        """装饰器"""
        def wrapped(*args, **kwargs):
            """包装函数"""
            new_kwargs = {}
            for k, v in kwargs.items():
                # 如果使用了旧参数名，发出警告
                if k in kwarg_map:
                    logging.warning(
                        f"DEPRECATION: keyword argument '{k}' is no longer valid and "
                        f"will be removed in future releases. Use '{kwarg_map[k]}' instead."
                    )
                # 映射到新参数名（如果存在映射）或保持原样
                new_kwargs[kwarg_map.get(k, k)] = v
            return func(*args, **new_kwargs)
        return wrapped
    return decorator
