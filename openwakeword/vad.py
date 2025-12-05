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

#######################
# Silero VAD License
#######################

# MIT License

# Copyright (c) 2020-present Silero Team

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

##################################################################################################
#
# 模块功能概述：语音活动检测（Voice Activity Detection, VAD）
#
# 本模块实现了基于 Silero VAD 模型的语音活动检测功能。
# VAD 用于区分音频中的语音段和非语音段（如静音、噪声、音乐等）。
#
# 核心功能：
# 1. 实时检测音频帧中是否包含语音活动
# 2. 输出 0-1 之间的置信度分数（越接近 1 表示越可能是语音）
# 3. 维护预测历史缓冲区（最近 10 秒，125 帧）
# 4. 支持流式处理，保持 LSTM 状态连续性
#
# Silero VAD 模型特点：
# - 轻量级：模型小（<1MB），推理快（<1ms/帧）
# - 高准确性：在多种语言和噪声环境下表现优秀
# - 实时性：专为实时流式音频设计
# - 开源：MIT 许可证，来自 Silero 团队
#
# 工作原理：
#
# ┌─────────────────────────────────────────────────────────────────┐
# │                      VAD 类架构                                 │
# ├─────────────────────────────────────────────────────────────────┤
# │                                                                 │
# │  输入音频 (16kHz, 16-bit PCM)                                  │
# │       ↓                                                         │
# │  分块处理 (默认 480 采样点 = 30ms)                            │
# │       ↓                                                         │
# │  归一化 (除以 32767，转换为 [-1, 1])                          │
# │       ↓                                                         │
# │  ┌───────────────────────────────┐                             │
# │  │   Silero VAD ONNX 模型        │                             │
# │  │   (LSTM 结构，有状态)         │                             │
# │  │                               │                             │
# │  │  输入: 音频块 + h + c + sr    │                             │
# │  │  输出: 分数 + 新h + 新c       │                             │
# │  └───────────────────────────────┘                             │
# │       ↓                                                         │
# │  平均多个块的预测分数                                          │
# │       ↓                                                         │
# │  添加到预测缓冲区 (保存最近 125 帧)                            │
# │       ↓                                                         │
# │  返回 VAD 分数 (0.0 - 1.0)                                     │
# │                                                                 │
# └─────────────────────────────────────────────────────────────────┘
#
# 关键概念：
#
# 1. **帧大小（Frame Size）**
#    - 默认：480 采样点 = 30ms @ 16kHz
#    - 可选：160-960 采样点（10-60ms）
#    - 越小：延迟越低，但准确性可能下降
#    - 越大：准确性更高，但延迟增加
#
# 2. **LSTM 状态（h 和 c）**
#    - h (hidden state): 隐藏状态，形状 (2, batch_size, 64)
#    - c (cell state): 细胞状态，形状 (2, batch_size, 64)
#    - 在连续帧之间传递，保持上下文信息
#    - 这使得 VAD 能理解语音的时序特性
#
# 3. **预测缓冲区**
#    - 大小：125 帧（deque，循环缓冲）
#    - 时长：约 10 秒（125 帧 × 80ms/帧）
#    - 用途：在 Model 类中用于时序过滤
#    - 示例：取 [-7:-4] 查看历史语音活动
#
# 4. **分数范围**
#    - 0.0: 确定不是语音（静音、噪声、音乐）
#    - 0.5: 不确定（边界情况）
#    - 1.0: 确定是语音
#    - 典型阈值：0.3-0.6（取决于应用场景）
#
# 5. **归一化**
#    - 输入：16-bit PCM，范围 [-32768, 32767]
#    - 归一化：除以 32767，得到 [-1.0, 1.0]
#    - 原因：神经网络模型期望的输入范围
#
# 使用场景：
#
# 1. **与 openWakeWord 集成**
#    - 在唤醒词检测前过滤非语音段
#    - 减少误报（如背景音乐触发检测）
#    - 提高整体准确性
#
# 2. **独立使用**
#    - 语音端点检测（Speech Endpoint Detection）
#    - 语音分段（Speech Segmentation）
#    - 语音/非语音分类
#
# 3. **典型工作流程**
#    ```python
#    vad = VAD()
#
#    while True:
#        audio_chunk = get_audio()  # 获取音频（16kHz, 16-bit PCM）
#        vad_score = vad.predict(audio_chunk)
#
#        if vad_score > 0.5:
#            print("检测到语音")
#        else:
#            print("非语音（静音/噪声）")
#    ```
#
# 性能特征：
# - 推理速度：<1ms/帧（CPU）
# - 内存占用：<10MB
# - 延迟：30-80ms（取决于帧大小）
# - 准确率：>95%（在干净语音上）
#
# 与 openWakeWord Model 类的集成：
# - Model 类在初始化时创建 VAD 实例（如果 vad_threshold > 0）
# - 每次 predict() 调用后，VAD 处理相同的音频
# - VAD 分数用于过滤唤醒词预测（model.py 第 879-901 行）
# - 如果 VAD 分数低于阈值，所有唤醒词预测归零
#
##################################################################################################

# This file contains the implementation of a class for voice activity detection (VAD),
# based on the pre-trained model from Silero (https://github.com/snakers4/silero-vad).
# It can be used as with the openWakeWord library, or independently.

# ============================================================================
# 导入必要的库
# ============================================================================

import onnxruntime as ort  # ONNX Runtime，用于运行 Silero VAD 模型
import numpy as np  # 数值计算和数组操作
import os  # 文件路径操作
from collections import deque  # 双端队列，用于固定长度的预测缓冲区


# ============================================================================
# VAD 类定义
# ============================================================================

class VAD():
    """
    基于 Silero 模型的语音活动检测（VAD）类

    这个类封装了 Silero VAD ONNX 模型，提供简单的接口用于检测音频中的语音活动。

    参考：
        https://github.com/snakers4/silero-vad

    特点：
    - 轻量级：模型文件小，推理速度快
    - 准确：在各种语言和噪声条件下表现优秀
    - 实时：专为流式音频设计，保持 LSTM 状态
    - 易用：简单的 API，可独立使用或与 openWakeWord 集成
    """

    def __init__(self,
                 model_path: str = os.path.join(
                    os.path.dirname(os.path.abspath(__file__)),
                    "resources",
                    "models",
                    "silero_vad.onnx"
                 ),
                 n_threads: int = 1
                 ):
        """
        初始化 VAD 模型对象

        加载 Silero VAD ONNX 模型并初始化内部状态。

        Args:
            model_path (str): Silero VAD ONNX 模型的路径
                             默认指向包内置的预训练模型
                             路径构建：当前文件所在目录/resources/models/silero_vad.onnx

            n_threads (int): ONNX Runtime 使用的线程数
                            默认为 1（单线程）
                            设置为 1 可以避免过度线程化，特别是当同时运行多个模型时
        """

        # ====================================================================
        # 步骤 1: 配置和加载 ONNX 模型
        # ====================================================================

        # 创建 ONNX Runtime 会话选项
        sessionOptions = ort.SessionOptions()

        # 设置线程数
        # inter_op_num_threads: 算子间并行的线程数
        # intra_op_num_threads: 算子内并行的线程数
        sessionOptions.inter_op_num_threads = n_threads
        sessionOptions.intra_op_num_threads = n_threads

        # 加载 Silero VAD ONNX 模型
        # providers=["CPUExecutionProvider"]: 使用 CPU 执行
        # （VAD 模型很轻量，CPU 已经足够快）
        self.model = ort.InferenceSession(
            model_path,
            sess_options=sessionOptions,
            providers=["CPUExecutionProvider"]
        )

        # ====================================================================
        # 步骤 2: 创建预测缓冲区
        # ====================================================================

        # 预测缓冲区：存储最近的 VAD 预测分数
        # maxlen=125: 最大长度 125 帧
        # 时长计算：125 帧 × 80ms/帧 = 10 秒
        #
        # 为什么是 125 帧？
        # - 在 openWakeWord 的 Model 类中，每次 predict() 调用约 80ms
        # - 125 帧提供约 10 秒的历史窗口
        # - 足够用于时序分析和过滤
        #
        # deque 特性：
        # - 当添加第 126 个元素时，自动移除最旧的元素
        # - O(1) 的添加和删除操作
        # - 内存效率高
        self.prediction_buffer: deque = deque(maxlen=125)

        # ====================================================================
        # 步骤 3: 设置模型参数
        # ====================================================================

        # 采样率：16000 Hz
        # 注意：
        # - 必须是 numpy 数组，dtype 为 int64
        # - 这是 Silero VAD 模型的输入要求之一
        # - VAD 模型支持 8000 和 16000 Hz，这里固定为 16000
        self.sample_rate = np.array(16000).astype(np.int64)

        # ====================================================================
        # 步骤 4: 重置 LSTM 状态
        # ====================================================================

        # 初始化 LSTM 的隐藏状态和细胞状态
        # 这确保模型从干净的状态开始
        self.reset_states()

    # ========================================================================
    # 重置 LSTM 状态方法
    # ========================================================================

    def reset_states(self, batch_size=1):
        """
        重置 VAD 模型的 LSTM 状态

        Silero VAD 使用 LSTM（长短期记忆网络）来捕获音频的时序信息。
        LSTM 有两个状态向量：
        - h (hidden state): 隐藏状态
        - c (cell state): 细胞状态

        这些状态在连续的音频帧之间传递，使模型能够"记住"之前的音频特征。

        当需要处理全新的音频流时（例如切换到新的音频源），
        应该调用此方法重置状态，避免之前的音频影响当前的预测。

        Args:
            batch_size (int): 批次大小，通常为 1（单个音频流）
                             对于批量处理，可以设置为更大的值
        """
        # 隐藏状态 h: 形状 (2, batch_size, 64)
        # - 2: LSTM 的两层
        # - batch_size: 批次大小
        # - 64: LSTM 单元的隐藏维度
        self._h = np.zeros((2, batch_size, 64)).astype('float32')

        # 细胞状态 c: 形状与 h 相同
        self._c = np.zeros((2, batch_size, 64)).astype('float32')

        # 这两个变量似乎未使用，可能是为了调试或未来功能预留
        self._last_sr = 0  # 最后使用的采样率
        self._last_batch_size = 0  # 最后使用的批次大小

    # ========================================================================
    # 预测方法
    # ========================================================================

    def predict(self, x, frame_size=480):
        """
        获取输入音频帧的 VAD 预测

        这是核心预测方法，处理输入音频并返回语音活动分数。

        处理流程：
        1. 将输入音频分割成固定大小的块（chunks）
        2. 对每个块进行归一化（转换为 [-1, 1] 范围）
        3. 依次将每个块送入 VAD 模型
        4. 更新 LSTM 状态（h 和 c）
        5. 返回所有块的平均预测分数

        Args:
            x (np.ndarray): 输入音频，必须是 16kHz 和 16-bit PCM 格式
                           形状: (n_samples,)
                           数据类型: 通常是 np.int16
                           长度要求: 必须是 frame_size 的整数倍

                           如果长度大于 frame_size，会被分割成多个块
                           每个块独立预测，最后取平均值

            frame_size (int): 帧大小（采样点数）
                             推荐默认值：480 采样点 = 30ms @ 16kHz

                             为什么是 480？
                             - Silero VAD 优化的帧大小
                             - 在延迟和准确性之间取得良好平衡
                             - 30ms 是语音处理的常见帧长

                             可选值：
                             - 160 (10ms): 更低延迟，但准确性可能下降
                             - 320 (20ms): 较低延迟
                             - 480 (30ms): 推荐，平衡
                             - 640 (40ms): 较高准确性
                             - 960 (60ms): 更高准确性，但延迟增加

        Returns:
            float: 平均预测分数，范围 [0.0, 1.0]
                  - 0.0: 确定不是语音（静音、噪声、音乐等）
                  - 0.5: 不确定（边界情况）
                  - 1.0: 确定是语音

                  典型分数范围：
                  - 语音: 0.7 - 1.0
                  - 边界/轻声: 0.3 - 0.7
                  - 非语音: 0.0 - 0.3

        示例：
            >>> vad = VAD()
            >>> audio = np.random.randint(-32768, 32767, 16000, dtype=np.int16)  # 1秒音频
            >>> score = vad.predict(audio, frame_size=480)
            >>> print(f"VAD 分数: {score:.3f}")
            VAD 分数: 0.234
            >>> if score > 0.5:
            ...     print("检测到语音")
            ... else:
            ...     print("非语音")
            非语音
        """

        # ====================================================================
        # 步骤 1: 分块和归一化
        # ====================================================================

        # 将输入音频分割成多个块，并进行归一化
        #
        # 分块逻辑：
        # - range(0, x.shape[0], frame_size): 从 0 开始，每次跳过 frame_size
        # - x[i:i+frame_size]: 提取一个块
        #
        # 归一化逻辑：
        # - 原始数据: 16-bit PCM，范围 [-32768, 32767]
        # - 除以 32767: 得到范围约 [-1.0, 1.0]
        # - 为什么是 32767 而不是 32768？
        #   * 16-bit 有符号整数范围是 [-32768, 32767]
        #   * 正值最大是 32767
        #   * 使用 32767 使得正负范围对称
        #
        # astype(np.float32): 转换为 32 位浮点数
        # - ONNX 模型要求 float32 输入
        chunks = [(x[i:i+frame_size]/32767).astype(np.float32)
                  for i in range(0, x.shape[0], frame_size)]

        # ====================================================================
        # 步骤 2: 对每个块进行预测
        # ====================================================================

        # 存储每个块的预测分数
        frame_predictions = []

        # 遍历所有块
        for chunk in chunks:
            # ================================================================
            # 2.1 准备 ONNX 模型输入
            # ================================================================

            # Silero VAD 模型需要 4 个输入：
            ort_inputs = {
                # 1. 'input': 音频块
                #    - chunk[None, ]: 添加 batch 维度，形状从 (480,) 变为 (1, 480)
                #    - 模型期望形状: (batch_size, frame_size)
                'input': chunk[None, ],

                # 2. 'h': LSTM 隐藏状态
                #    - 从上一个块传递过来的状态
                #    - 首次调用时是全零（通过 reset_states 初始化）
                'h': self._h,

                # 3. 'c': LSTM 细胞状态
                #    - 从上一个块传递过来的状态
                'c': self._c,

                # 4. 'sr': 采样率
                #    - 固定为 16000
                #    - 告诉模型音频的采样率
                'sr': self.sample_rate
            }

            # ================================================================
            # 2.2 运行 ONNX 模型推理
            # ================================================================

            # model.run() 返回模型的所有输出
            # None: 表示返回所有输出（不指定特定输出名称）
            ort_outs = self.model.run(None, ort_inputs)

            # ================================================================
            # 2.3 解析模型输出
            # ================================================================

            # Silero VAD 模型有 3 个输出：
            # 1. out: VAD 预测分数
            # 2. 新的 h: 更新后的隐藏状态
            # 3. 新的 c: 更新后的细胞状态
            out, self._h, self._c = ort_outs

            # ================================================================
            # 2.4 提取并保存预测分数
            # ================================================================

            # out 的形状: (1, 1)
            # - 第一个维度: batch_size
            # - 第二个维度: 输出维度（1 个分数）
            # out[0][0]: 提取实际的分数值（float）
            frame_predictions.append(out[0][0])

        # ====================================================================
        # 步骤 3: 计算平均分数并返回
        # ====================================================================

        # 如果输入音频包含多个块（例如 960 个采样点 = 2 个 480 的块）
        # 则返回所有块的平均分数
        #
        # 为什么取平均？
        # - 提供更平滑、稳定的预测
        # - 减少单个块的偶然波动影响
        # - 对于较长的输入，给出整体的语音活动评估
        return np.mean(frame_predictions)

    # ========================================================================
    # __call__ 方法（使对象可调用）
    # ========================================================================

    def __call__(self, x, frame_size=160*4):
        """
        使 VAD 对象可调用，自动将预测添加到缓冲区

        这是一个便捷方法，结合了 predict() 和缓冲区更新。
        当对象像函数一样被调用时（例如 vad(audio)），会执行此方法。

        与 predict() 的区别：
        - predict(): 只返回预测分数，不修改缓冲区
        - __call__(): 调用 predict() 并将结果添加到 prediction_buffer

        Args:
            x (np.ndarray): 输入音频，16kHz 16-bit PCM 格式

            frame_size (int): 帧大小
                             默认: 160*4 = 640 采样点 = 40ms @ 16kHz

                             为什么默认是 640 而不是 480？
                             - 在 openWakeWord 的使用场景中，每次调用约 80ms
                             - 使用 640 可以更好地匹配这个时间尺度
                             - 提供稍高的准确性

        Returns:
            None (无返回值)

        副作用：
            - 将预测分数添加到 self.prediction_buffer
            - 如果缓冲区已满（125 帧），自动移除最旧的预测

        使用示例：
            >>> vad = VAD()
            >>>
            >>> # 方式 1: 使用 predict()，手动管理缓冲区
            >>> score = vad.predict(audio)
            >>> print(f"分数: {score}")
            >>>
            >>> # 方式 2: 使用 __call__()，自动管理缓冲区
            >>> vad(audio)  # 等价于 vad.__call__(audio)
            >>> print(f"缓冲区长度: {len(vad.prediction_buffer)}")
            >>> recent_scores = list(vad.prediction_buffer)[-5:]  # 最近 5 帧
            >>> print(f"最近 5 帧分数: {recent_scores}")

        在 openWakeWord Model 类中的使用：
            ```python
            # model.py 第 884 行
            self.vad(x)  # 调用 __call__ 方法

            # model.py 第 892 行
            vad_frames = list(self.vad.prediction_buffer)[-7:-4]  # 获取历史分数
            ```
        """
        # 调用 predict() 获取分数，然后添加到缓冲区
        #
        # 执行流程：
        # 1. self.predict(x, frame_size) 返回 VAD 分数
        # 2. .append() 将分数添加到 prediction_buffer
        # 3. 如果缓冲区已满（125 帧），最旧的分数会被自动丢弃
        self.prediction_buffer.append(self.predict(x, frame_size))
