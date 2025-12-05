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
# 模块功能概述：openWakeWord 核心模型类
#
# 本模块实现了 openWakeWord 的核心 Model 类，这是整个唤醒词检测系统的中心组件。
#
# 核心功能：
# 1. 模型管理：加载和管理多个唤醒词检测模型（支持 TFLite 和 ONNX 格式）
# 2. 音频预处理：统一的音频特征提取预处理器（mel-spectrogram 特征）
# 3. 实时预测：流式音频预测，支持任意长度的音频输入
# 4. 高级特性：噪声抑制、语音活动检测(VAD)、自定义验证器
# 5. 预测优化：patience 机制、debounce 机制减少误报
#
# 架构设计：
#
# ┌─────────────────────────────────────────────────────────────────┐
# │                         Model 类                                │
# ├─────────────────────────────────────────────────────────────────┤
# │                                                                 │
# │  输入音频流 (16kHz, 16-bit PCM, mono)                          │
# │       ↓                                                         │
# │  [可选] Speex 噪声抑制                                          │
# │       ↓                                                         │
# │  AudioFeatures 预处理器 (mel-spectrogram)                      │
# │       ↓                                                         │
# │  ┌─────────── 对每个模型循环 ──────────┐                       │
# │  │  模型预测 (TFLite/ONNX)              │                       │
# │  │       ↓                               │                       │
# │  │  [可选] 自定义验证器 (二次确认)      │                       │
# │  │       ↓                               │                       │
# │  │  初始化归零 (前5帧=0)                │                       │
# │  └───────────────────────────────────────┘                       │
# │       ↓                                                         │
# │  [可选] Patience（耐心等待）/Debounce（防抖） 后处理 (跨所有模型)                  │
# │       ↓                                                         │
# │  更新预测缓冲区 (保存历史30帧)                                  │
# │       ↓                                                         │
# │  [可选] VAD 过滤 (语音活动检测)                                 │
# │       ↓                                                         │
# │  预测分数字典 {模型名: 分数}                                    │
# │                                                                 │
# └─────────────────────────────────────────────────────────────────┘
#
# 关键设计特点：
#
# 1. 共享预处理器架构
#    - 所有模型共享同一个 AudioFeatures 预处理器实例
#    - 减少重复计算，提高多模型并行效率
#    - 维护音频缓冲区，支持回溯获取历史音频
#
# 2. 灵活的推理框架
#    - 支持 TFLite (默认，更高效) 和 ONNX
#    - 自动回退机制：TFLite 不可用时尝试切换到 ONNX
#    - 统一的预测接口，屏蔽底层差异
#
# 3. 流式处理设计
#    - 支持任意长度的音频输入（不限于 80ms 块）
#    - 内部自动累积样本到 1280 采样点（80ms）
#    - 处理音频块 < 80ms 或 > 80ms 的情况
#
# 4. 预测缓冲机制
#    - 为每个模型维护最近 30 帧的预测历史
#    - 支持 patience（连续帧检查）和 debounce（去抖动）
#    - 初始化阶段（前5帧）自动归零，避免不稳定预测
#
# 5. 多模型输出类型支持
#    - 二分类模型：输出单个分数 (model_outputs == 1)
#    - 多分类模型：通过 class_mapping 映射到多个标签
#    - 支持自定义类别映射字典
#
# 6. 高级降噪特性
#    - SpeexDSP 噪声抑制：轻量级，适合稳态背景噪声
#    - Silero VAD：过滤非语音段，减少误报
#    - 两者可独立启用或组合使用
#
# 7. 自定义验证器
#    - 二次验证机制：当初步检测分数高时，使用更精确的验证器
#    - 基于 sklearn 的验证模型（通常是简单分类器）
#    - 可为不同的唤醒词配置不同的验证器
#
# 主要方法：
# - __init__(): 初始化模型、预处理器和各种组件
# - predict(): 核心预测方法，处理流式音频输入
# - predict_clip(): 对完整音频文件进行预测
# - reset(): 重置预测缓冲区和音频特征缓冲区
# - _get_positive_prediction_frames(): 提取误报样本的内部方法
# - _suppress_noise_with_speex(): Speex 噪声抑制的内部方法
#
# 典型使用流程：
# 1. 初始化：owwModel = Model(wakeword_models=[...])
# 2. 循环：
#    - 从麦克风读取音频块
#    - predictions = owwModel.predict(audio_chunk)
#    - 检查 predictions 字典中的分数
#    - 根据分数触发相应动作
#
# 性能考虑：
# - 每个模型的推理时间通常 < 5ms（在现代 CPU 上）
# - 预处理器时间 < 2ms
# - 可以在单核上实时运行 10+ 个模型
# - 使用 timing=True 参数可以分析性能瓶颈
#
##################################################################################################

# ============================================================================
# 导入必要的库
# ============================================================================

import numpy as np  # 数值计算和数组操作
import openwakeword  # openWakeWord 包，用于获取预训练模型
from openwakeword.utils import AudioFeatures, re_arg  # 音频特征提取器和参数处理装饰器

import wave  # 用于读取 WAV 音频文件
import os  # 文件路径和系统操作
import logging  # 日志记录
import functools  # 函数工具，用于创建偏函数
import pickle  # 用于加载自定义验证器模型
from collections import deque, defaultdict  # deque 用于固定长度缓冲区，defaultdict 用于预测缓冲
from functools import partial  # 创建偏函数
import time  # 性能计时
from typing import List, Union, DefaultDict, Dict  # 类型注解


# ============================================================================
# 定义主要的 Model 类
# ============================================================================

class Model():
    """
    openWakeWord 的主要模型类。

    创建一个模型对象，包含共享的音频预处理器和任意数量的自定义唤醒词/唤醒短语模型。

    这个类是 openWakeWord 的核心，负责：
    - 加载和管理多个唤醒词检测模型
    - 统一的音频预处理
    - 实时流式预测
    - 可选的噪声抑制和 VAD
    """

    # 使用装饰器处理参数名称变更的向后兼容性
    # 将旧的 "wakeword_model_paths" 参数名映射到新的 "wakeword_models"
    @re_arg({"wakeword_model_paths": "wakeword_models"})
    def __init__(
            self,
            wakeword_models: List[str] = [],
            class_mapping_dicts: List[dict] = [],
            enable_speex_noise_suppression: bool = False,
            vad_threshold: float = 0,
            custom_verifier_models: dict = {},
            custom_verifier_threshold: float = 0.1,
            inference_framework: str = "tflite",
            **kwargs
            ):
        """初始化 openWakeWord 模型对象。

        Args:
            wakeword_models (List[str]): 要加载到 openWakeWord 模型对象中的 ONNX/TFLite 模型路径列表。
                                         如果不提供，将加载所有预训练模型。
                                         也可以只提供预训练模型的名称来选择模型子集。

            class_mapping_dicts (List[dict]): 与 `wakeword_models` 参数中每个模型对应的
                                             整数到字符串类别映射字典列表
                                             (例如, {"0": "class_1", "1": "class_2"})
                                             用于多分类模型，将模型输出索引映射到有意义的标签。

            enable_speex_noise_suppression (bool): 是否使用 SpeexDSP 库的噪声抑制
                                                   来预处理所有输入音频。
                                                   当部署环境中存在相对稳定的背景噪声时，
                                                   可能会提高模型性能。
                                                   这个功能非常轻量级，启用它不会显著影响效率。

            vad_threshold (float): 是否使用来自 Silero 的语音活动检测模型 (VAD)
                                   (https://github.com/snakers4/silero-vad) 来过滤预测。
                                   对于每个输入音频帧，会获得一个 VAD 分数，
                                   只有 VAD 分数高于阈值的模型预测才会被返回。
                                   默认值 (0) 完全禁用语音活动检测。
                                   推荐值：0.0-1.0，常用值 0.5

            custom_verifier_models (dict): 自定义验证器模型的路径字典，
                                          其中键是模型名称（对应 openwakeword.MODELS 属性），
                                          值是自定义验证器模型的文件路径。
                                          验证器用于二次确认初步检测，提高准确性。

            custom_verifier_threshold (float): 使用自定义验证器模型的分数阈值。
                                              如果某帧的模型分数大于此值，
                                              关联的自定义验证器模型也会对该帧进行预测，
                                              并返回验证器分数。

            inference_framework (str): 用于模型预测的推理框架。
                                      选项有 "tflite" 或 "onnx"。
                                      默认是 "tflite"，因为在常见平台 (x86, ARM64) 上效率更高，
                                      但在某些部署场景中 ONNX 模型可能更合适。

            kwargs (dict): 传递给预处理器实例的其他关键字参数
        """

        # ====================================================================
        # 步骤 1: 处理和验证模型路径
        # ====================================================================

        # 获取所有预训练模型的路径（根据选择的推理框架）
        pretrained_model_paths = openwakeword.get_pretrained_model_paths(inference_framework)

        # 初始化模型名称列表（用于后续创建字典键）
        wakeword_model_names = []

        # 如果用户没有提供模型列表，加载所有预训练模型
        if wakeword_models == []:
            wakeword_models = pretrained_model_paths
            wakeword_model_names = list(openwakeword.MODELS.keys())

        # 如果用户提供了模型列表，需要解析每个模型
        elif len(wakeword_models) >= 1:
            for ndx, i in enumerate(wakeword_models):
                # 检查是否是完整的文件路径
                if os.path.exists(i):
                    # 从文件路径中提取模型名称（去掉扩展名）
                    wakeword_model_names.append(os.path.splitext(os.path.basename(i))[0])
                else:
                    # 如果不是完整路径，尝试通过模型名称在预训练模型中查找
                    # 替换空格为下划线（模型文件名格式）并在预训练路径中搜索
                    matching_model = [j for j in pretrained_model_paths
                                     if i.replace(" ", "_") in j.split(os.path.sep)[-1]]

                    # 如果没有找到匹配的预训练模型，抛出错误
                    if matching_model == []:
                        raise ValueError("Could not find pretrained model for model name '{}'".format(i))
                    else:
                        # 使用找到的预训练模型路径
                        wakeword_models[ndx] = matching_model[0]
                        wakeword_model_names.append(i)

        # ====================================================================
        # 步骤 2: 初始化模型存储属性
        # ====================================================================

        # models: 存储实际的模型对象（TFLite Interpreter 或 ONNX Session）
        self.models = {}

        # model_inputs: 存储每个模型的输入形状（特征帧数）
        self.model_inputs = {}

        # model_outputs: 存储每个模型的输出形状（类别数）
        self.model_outputs = {}

        # model_prediction_function: 存储每个模型的预测函数（偏函数）
        # 这样可以统一 TFLite 和 ONNX 的调用接口
        self.model_prediction_function = {}

        # class_mapping: 存储类别索引到标签名的映射
        # 例如：{"0": "alexa", "1": "hey_jarvis"}
        self.class_mapping = {}

        # custom_verifier_models: 存储自定义验证器模型
        self.custom_verifier_models = {}

        # 验证器阈值
        self.custom_verifier_threshold = custom_verifier_threshold

        # ====================================================================
        # 步骤 3: 导入和配置推理框架
        # ====================================================================

        # TFLite 推理框架设置
        if inference_framework == "tflite":
            try:
                # 尝试导入 ai-edge-litert（新的 TFLite runtime）
                import ai_edge_litert.interpreter as tflite

                # 定义 TFLite 预测函数
                # 这个函数封装了 TFLite Interpreter 的调用流程
                def tflite_predict(tflite_interpreter, input_index, output_index, x):
                    """
                    TFLite 模型预测函数

                    Args:
                        tflite_interpreter: TFLite 解释器实例
                        input_index: 输入张量的索引
                        output_index: 输出张量的索引
                        x: 输入数据

                    Returns:
                        预测结果，增加一个维度以保持与 ONNX 输出格式一致
                    """
                    # 设置输入张量
                    tflite_interpreter.set_tensor(input_index, x)
                    # 执行推理
                    tflite_interpreter.invoke()
                    # 获取输出张量并增加维度
                    return tflite_interpreter.get_tensor(output_index)[None, ]

            except ImportError:
                # 如果导入失败，记录警告并尝试切换到 ONNX
                logging.warning("Tried to import the tflite runtime, but it was not found. "
                                "Trying to switching to onnxruntime instead, if appropriate models are available.")

                # 检查是否所有提供的模型都是 ONNX 格式
                if wakeword_models != [] and all(['.onnx' in i for i in wakeword_models]):
                    inference_framework = "onnx"
                # 检查是否存在对应的 ONNX 版本模型
                elif wakeword_models != [] and all([os.path.exists(i.replace('.tflite', '.onnx'))
                                                     for i in wakeword_models]):
                    inference_framework = "onnx"
                    # 将路径从 .tflite 转换为 .onnx
                    wakeword_models = [i.replace('.tflite', '.onnx') for i in wakeword_models]
                else:
                    # 如果无法切换到 ONNX，抛出错误
                    raise ValueError("Tried to import the LiteRT runtime for provided LiteRT models, but it was not found. "
                                     "Please install it using `pip install ai-edge-litert`")

        # ONNX 推理框架设置
        if inference_framework == "onnx":
            try:
                # 导入 ONNX Runtime
                import onnxruntime as ort

                # 定义 ONNX 预测函数
                def onnx_predict(onnx_model, x):
                    """
                    ONNX 模型预测函数

                    Args:
                        onnx_model: ONNX InferenceSession 实例
                        x: 输入数据

                    Returns:
                        预测结果列表
                    """
                    # ONNX 的 run 方法需要输入字典 {输入名称: 数据}
                    return onnx_model.run(None, {onnx_model.get_inputs()[0].name: x})

            except ImportError:
                # 如果导入失败，抛出错误
                raise ValueError("Tried to import onnxruntime, but it was not found. "
                                "Please install it using `pip install onnxruntime`")

        # ====================================================================
        # 步骤 4: 加载每个唤醒词模型
        # ====================================================================

        # 遍历所有模型路径和名称
        for mdl_path, mdl_name in zip(wakeword_models, wakeword_model_names):
            # ================================================================
            # 4.1 加载 ONNX 模型
            # ================================================================
            if inference_framework == "onnx":
                # 验证模型文件格式
                if ".tflite" in mdl_path:
                    raise ValueError("The onnx inference framework is selected, "
                                   "but tflite models were provided!")

                # 配置 ONNX Session 选项
                sessionOptions = ort.SessionOptions()
                sessionOptions.inter_op_num_threads = 1  # 算子间并行线程数
                sessionOptions.intra_op_num_threads = 1  # 算子内并行线程数
                # 设置为 1 可以避免过度线程化，提高多模型并行效率

                # 创建 ONNX 推理会话
                self.models[mdl_name] = ort.InferenceSession(
                    mdl_path,
                    sess_options=sessionOptions,
                    providers=["CPUExecutionProvider"]  # 使用 CPU 执行
                )

                # 获取模型输入输出形状信息
                # model_inputs: 模型期望的输入帧数
                self.model_inputs[mdl_name] = self.models[mdl_name].get_inputs()[0].shape[1]
                # model_outputs: 模型输出的类别数（1 表示二分类）
                self.model_outputs[mdl_name] = self.models[mdl_name].get_outputs()[0].shape[1]

                # 创建预测偏函数，固定模型参数
                pred_function = functools.partial(onnx_predict, self.models[mdl_name])
                self.model_prediction_function[mdl_name] = pred_function

            # ================================================================
            # 4.2 加载 TFLite 模型
            # ================================================================
            if inference_framework == "tflite":
                # 验证模型文件格式
                if ".onnx" in mdl_path:
                    raise ValueError("The tflite inference framework is selected, "
                                   "but onnx models were provided!")

                # 创建 TFLite 解释器
                self.models[mdl_name] = tflite.Interpreter(
                    model_path=mdl_path,
                    num_threads=1  # 单线程执行
                )
                # 分配张量内存
                self.models[mdl_name].allocate_tensors()

                # 获取模型输入输出形状信息
                self.model_inputs[mdl_name] = self.models[mdl_name].get_input_details()[0]['shape'][1]
                self.model_outputs[mdl_name] = self.models[mdl_name].get_output_details()[0]['shape'][1]

                # 获取 TFLite 张量索引
                tflite_input_index = self.models[mdl_name].get_input_details()[0]['index']
                tflite_output_index = self.models[mdl_name].get_output_details()[0]['index']

                # 创建预测偏函数，固定解释器和张量索引
                pred_function = functools.partial(
                    tflite_predict,
                    self.models[mdl_name],
                    tflite_input_index,
                    tflite_output_index
                )
                self.model_prediction_function[mdl_name] = pred_function

            # ================================================================
            # 4.3 设置类别映射
            # ================================================================

            # 优先级：用户提供的映射 > 预定义映射 > 默认数字映射
            if class_mapping_dicts and class_mapping_dicts[wakeword_models.index(mdl_path)].get(mdl_name, None):
                # 使用用户提供的类别映射
                self.class_mapping[mdl_name] = class_mapping_dicts[wakeword_models.index(mdl_path)]
            elif openwakeword.model_class_mappings.get(mdl_name, None):
                # 使用预定义的类别映射
                self.class_mapping[mdl_name] = openwakeword.model_class_mappings[mdl_name]
            else:
                # 创建默认映射：{"0": "0", "1": "1", ...}
                self.class_mapping[mdl_name] = {
                    str(i): str(i) for i in range(0, self.model_outputs[mdl_name])
                }

            # ================================================================
            # 4.4 加载自定义验证器模型
            # ================================================================

            # 如果提供了自定义验证器字典
            if isinstance(custom_verifier_models, dict):
                # 如果当前模型有对应的验证器
                if custom_verifier_models.get(mdl_name, False):
                    # 使用 pickle 加载验证器模型（通常是 sklearn 模型）
                    self.custom_verifier_models[mdl_name] = pickle.load(
                        open(custom_verifier_models[mdl_name], 'rb')
                    )

            # 验证所有提供的验证器都已成功加载
            if len(self.custom_verifier_models.keys()) < len(custom_verifier_models.keys()):
                raise ValueError(
                    "Custom verifier models were provided, but some were not matched with a base model!"
                    " Make sure that the keys provided in the `custom_verifier_models` dictionary argument"
                    " exactly match that of the `.models` attribute of an instantiated openWakeWord Model object"
                    " that has the same base models but doesn't have custom verifier models."
                )

        # ====================================================================
        # 步骤 5: 创建预测缓冲区
        # ====================================================================

        # prediction_buffer: 存储每个模型最近 30 帧的预测分数
        # 使用 defaultdict + partial 的组合：
        # - defaultdict: 自动为新键创建值
        # - partial(deque, maxlen=30): 创建最大长度为 30 的双端队列
        # 这个缓冲区用于：
        # - patience 机制（检查连续帧）
        # - debounce 机制（去抖动）
        # - 初始化检测（前 5 帧归零）
        self.prediction_buffer: DefaultDict[str, deque] = defaultdict(partial(deque, maxlen=30))

        # ====================================================================
        # 步骤 6: 初始化 SpeexDSP 噪声抑制器（可选）
        # ====================================================================

        if enable_speex_noise_suppression:
            # 动态导入 SpeexDSP 噪声抑制模块
            from speexdsp_ns import NoiseSuppression

            # 创建噪声抑制实例
            # 参数：
            # - 160: 帧大小（10ms @ 16kHz）
            # - 16000: 采样率
            self.speex_ns = NoiseSuppression.create(160, 16000)
        else:
            self.speex_ns = None

        # ====================================================================
        # 步骤 7: 初始化 Silero VAD（可选）
        # ====================================================================

        # 保存 VAD 阈值
        self.vad_threshold = vad_threshold

        # 如果启用 VAD（阈值 > 0）
        if vad_threshold > 0:
            # 创建 VAD 实例
            # VAD 用于检测音频中是否包含语音
            # 只有包含语音的帧才会返回非零预测
            self.vad = openwakeword.VAD()

        # ====================================================================
        # 步骤 8: 创建音频特征提取器
        # ====================================================================

        # AudioFeatures: 核心预处理器
        # 功能：
        # - 提取 mel-spectrogram 特征
        # - 维护音频缓冲区
        # - 处理流式音频输入
        #
        # 这是所有模型共享的预处理器，确保：
        # - 特征提取只计算一次
        # - 所有模型使用相同的特征
        # - 音频缓冲区统一管理
        self.preprocessor = AudioFeatures(inference_framework=inference_framework, **kwargs)

    # ========================================================================
    # 辅助方法：根据标签获取父模型
    # ========================================================================

    def get_parent_model_from_label(self, label):
        """
        根据给定的预测标签获取关联的父模型名称

        这个方法用于处理多分类模型的情况。
        多分类模型可能输出多个类别标签，这个方法可以找到
        生成该标签的原始模型。

        Args:
            label (str): 预测标签名称

        Returns:
            str: 父模型的名称，如果未找到则返回空字符串

        示例：
            如果有模型 "my_model" 输出类别 {"0": "alexa", "1": "siri"}
            get_parent_model_from_label("alexa") 会返回 "my_model"
        """
        parent_model = ""

        # 遍历所有模型的类别映射
        for mdl in self.class_mapping.keys():
            # 检查标签是否在该模型的类别值中
            if label in self.class_mapping[mdl].values():
                parent_model = mdl
            # 检查标签是否就是模型名称本身（二分类模型的情况）
            elif label in self.class_mapping.keys() and label == mdl:
                parent_model = mdl

        return parent_model

    # ========================================================================
    # 重置方法
    # ========================================================================

    def reset(self):
        """
        重置预测缓冲区和音频特征缓冲区

        用于重新初始化模型状态。当频繁调用时可能效率不高，
        但在需要清除历史状态时很有用。

        使用场景：
        - 切换到新的音频源
        - 检测到长时间静音后重新开始
        - 测试和调试
        """
        # 重新创建预测缓冲区（清空所有历史预测）
        self.prediction_buffer = defaultdict(partial(deque, maxlen=30))

        # 重置预处理器（清空音频缓冲区和特征缓冲区）
        self.preprocessor.reset()

    # ========================================================================
    # 核心预测方法
    # ========================================================================

    def predict(self, x: np.ndarray, patience: dict = {},
                threshold: dict = {}, debounce_time: float = 0.0, timing: bool = False):
        """
        使用所有唤醒词模型对输入音频帧进行预测

        这是 openWakeWord 的核心方法，处理流式音频输入并返回预测分数。

        设计特点：
        - 支持任意长度的输入（会自动处理累积和分块）
        - 自动处理预处理、预测、后处理的完整流程
        - 支持多种降噪和过滤机制
        - 可选的性能计时分析

        Args:
            x (ndarray): 要预测的输入音频数据。
                        理想情况下应该是 80ms (1280 个采样点) 的倍数，
                        更长的长度可以减少整体 CPU 使用率，但会增加检测延迟。
                        也支持持续时间大于或小于 80ms 的输入音频，
                        但这会增加最多 80ms 的检测延迟，因为需要累积到合适的采样点数。

            patience (dict): 在当前帧返回非零值之前，
                           必须观察到超过阈值的连续帧数（每帧 1280 采样点或 80ms）。
                           必须以字典形式提供，其中键是模型名称，值是帧数。
                           可以减少误报检测，但代价是降低真阳性率。
                           默认情况下，此行为被禁用。
                           示例：{"alexa": 3} 表示需要连续 3 帧超过阈值

            threshold (dict): 启用 `patience` 或 `debounce_time` 行为时使用的阈值。
                            必须以字典形式提供，其中键是模型名称，值是阈值。
                            示例：{"alexa": 0.5}

            debounce_time (float): 在返回非零预测后，
                                  等待的时间（秒）才会返回另一个非零预测。
                                  可以防止同一个唤醒词的多次检测。
                                  示例：1.0 表示检测后 1 秒内忽略后续检测

            timing (bool): 是否返回模型的计时信息。
                          对于调试和评估模型在当前硬件上的运行效率很有用。

        Returns:
            dict: 每个模型的分数字典，分数在 0 到 1 之间，
                 其中 0 表示未检测到唤醒词/唤醒短语。
                 如果 `timing` 参数为 true，
                 返回包含模型预测和计时信息的元组。

        示例：
            >>> predictions = model.predict(audio_chunk)
            >>> print(predictions)
            {'alexa': 0.95, 'hey_mycroft': 0.01}

            >>> predictions, timing = model.predict(audio_chunk, timing=True)
            >>> print(timing)
            {'models': {'preprocessor': 0.002, 'alexa': 0.004, 'hey_mycroft': 0.003}}
        """

        # ====================================================================
        # 步骤 1: 输入验证
        # ====================================================================

        # 检查输入数据类型
        if not isinstance(x, np.ndarray):
            raise ValueError(
                f"The input audio data (x) must by a Numpy array, "
                f"instead received an object of type {type(x)}."
            )

        # ====================================================================
        # 步骤 2: 设置计时字典（如果需要）
        # ====================================================================

        if timing:
            # 初始化计时字典
            timing_dict: Dict[str, Dict] = {}
            timing_dict["models"] = {}
            feature_start = time.time()

        # ====================================================================
        # 步骤 3: 音频预处理（提取特征）
        # ====================================================================

        # 如果启用了 Speex 噪声抑制
        if self.speex_ns:
            # 先进行噪声抑制，再提取特征
            # _suppress_noise_with_speex() 返回降噪后的音频
            # preprocessor() 处理音频并返回准备好的采样点数
            n_prepared_samples = self.preprocessor(self._suppress_noise_with_speex(x))
        else:
            # 直接提取特征
            # preprocessor() 将音频添加到缓冲区并更新特征
            # 返回值是累积的采样点数（可能与输入不同）
            n_prepared_samples = self.preprocessor(x)

        # 记录预处理时间
        if timing:
            timing_dict["models"]["preprocessor"] = time.time() - feature_start

        # ====================================================================
        # 步骤 4: 模型预测
        # ====================================================================

        # 初始化预测结果字典
        predictions = {}

        # 遍历所有加载的模型
        for mdl in self.models.keys():
            if timing:
                model_start = time.time()

            # ================================================================
            # 4.1 根据累积的采样点数决定预测策略
            # ================================================================

            # 情况 A: 累积的采样点 > 1280（即有多个完整的 80ms 帧）
            if n_prepared_samples > 1280:
                # 对每个完整的 80ms 帧进行预测，然后取最大值
                # 这确保了不会错过任何潜在的唤醒词
                group_predictions = []

                # 计算有多少个完整的 80ms 帧
                n_frames = n_prepared_samples // 1280

                # 从最新到最旧遍历每一帧
                for i in np.arange(n_frames - 1, -1, -1):
                    # 获取该帧的特征
                    # start_ndx 指定从哪个位置开始获取特征
                    features = self.preprocessor.get_features(
                        self.model_inputs[mdl],
                        start_ndx=-self.model_inputs[mdl] - i
                    )

                    # 使用模型预测
                    group_predictions.extend(
                        self.model_prediction_function[mdl](features)
                    )

                # 取所有帧预测的最大值作为最终预测
                # 这是一种保守策略，确保不会错过任何激活
                prediction = np.array(group_predictions).max(axis=0)[None, ]

            # 情况 B: 累积的采样点 == 1280（正好一个 80ms 帧）
            elif n_prepared_samples == 1280:
                # 直接获取特征并预测
                features = self.preprocessor.get_features(self.model_inputs[mdl])
                prediction = self.model_prediction_function[mdl](features)

            # 情况 C: 累积的采样点 < 1280（不足一个完整帧）
            elif n_prepared_samples < 1280:
                # 返回上一帧的预测结果
                # 这避免了在累积足够样本之前返回不稳定的预测

                # 对于二分类模型（输出维度为 1）
                if self.model_outputs[mdl] == 1:
                    if len(self.prediction_buffer[mdl]) > 0:
                        # 使用缓冲区中的最后一个预测
                        prediction = [[[self.prediction_buffer[mdl][-1]]]]
                    else:
                        # 如果缓冲区为空，返回 0
                        prediction = [[[0]]]

                # 对于多分类模型
                elif self.model_outputs[mdl] != 1:
                    # 获取类别数
                    n_classes = max([int(i) for i in self.class_mapping[mdl].keys()])
                    # 返回全零向量
                    prediction = [[[0] * (n_classes + 1)]]

            # ================================================================
            # 4.2 解析预测结果
            # ================================================================

            # 对于二分类模型
            if self.model_outputs[mdl] == 1:
                # 直接使用模型名称作为键，输出单个分数
                predictions[mdl] = prediction[0][0][0]
            # 对于多分类模型
            else:
                # 使用类别映射将每个输出索引映射到类别名称
                for int_label, cls in self.class_mapping[mdl].items():
                    predictions[cls] = prediction[0][0][int(int_label)]

            # ================================================================
            # 4.3 自定义验证器更新分数（如果存在）
            # ================================================================

            # 如果配置了自定义验证器
            if self.custom_verifier_models != {}:
                # 遍历所有预测类别
                for cls in predictions.keys():
                    # 如果预测分数超过验证器阈值
                    if predictions[cls] >= self.custom_verifier_threshold:
                        # 获取该类别的父模型
                        parent_model = self.get_parent_model_from_label(cls)

                        # 如果该父模型有验证器
                        if self.custom_verifier_models.get(parent_model, False):
                            # 使用验证器重新评分
                            # 验证器通常是更精确但更慢的模型
                            verifier_prediction = self.custom_verifier_models[parent_model].predict_proba(
                                self.preprocessor.get_features(self.model_inputs[mdl])
                            )[0][-1]

                            # 使用验证器分数替换原始分数
                            predictions[cls] = verifier_prediction

            # ================================================================
            # 4.4 初始化期间将预测归零
            # ================================================================

            # 对于每个预测类别
            for cls in predictions.keys():
                # 如果该类别的预测缓冲区少于 5 帧
                # 说明模型还在初始化阶段
                if len(self.prediction_buffer[cls]) < 5:
                    # 将预测设为 0，避免初始化期间的不稳定预测
                    predictions[cls] = 0.0

            # ================================================================
            # 4.5 记录模型计时
            # ================================================================

            if timing:
                timing_dict["models"][mdl] = time.time() - model_start

        # ====================================================================
        # 步骤 5: 基于 patience 或 debounce_time 更新分数
        # ====================================================================

        # 如果启用了 patience 或 debounce_time 机制
        if patience != {} or debounce_time > 0:
            # 必须同时提供阈值
            if threshold == {}:
                raise ValueError(
                    "Error! When using the `patience` argument, threshold "
                    "values must be provided via the `threshold` argument!"
                )

            # patience 和 debounce_time 不能同时使用
            if patience != {} and debounce_time > 0:
                raise ValueError(
                    "Error! The `patience` and `debounce_time` arguments cannot be used together!"
                )

            # 遍历所有预测
            for mdl in predictions.keys():
                # 获取父模型名称
                parent_model = self.get_parent_model_from_label(mdl)

                # 只处理非零预测
                if predictions[mdl] != 0.0:
                    # ========================================================
                    # 5.1 Patience 机制
                    # ========================================================
                    # 要求连续 N 帧都超过阈值才认为是有效检测
                    if parent_model in patience.keys():
                        # 获取最近 N 帧的预测分数
                        scores = np.array(self.prediction_buffer[mdl])[-patience[parent_model]:]

                        # 统计有多少帧超过阈值
                        n_above_threshold = (scores >= threshold[parent_model]).sum()

                        # 如果超过阈值的帧数少于要求的 patience 值
                        if n_above_threshold < patience[parent_model]:
                            # 将当前预测归零
                            predictions[mdl] = 0.0

                    # ========================================================
                    # 5.2 Debounce 机制
                    # ========================================================
                    # 在一次检测后的一段时间内忽略后续检测
                    elif debounce_time > 0:
                        if parent_model in threshold.keys():
                            # 计算 debounce 时间对应的帧数
                            # debounce_time (秒) / (样本数 / 采样率) = 帧数
                            n_frames = int(np.ceil(debounce_time / (n_prepared_samples / 16000)))

                            # 获取最近 N 帧的预测
                            recent_predictions = np.array(self.prediction_buffer[mdl])[-n_frames:]

                            # 如果当前预测超过阈值，且最近 N 帧中有其他预测也超过阈值
                            # 说明这是重复检测，应该忽略
                            if predictions[mdl] >= threshold[parent_model] and \
                               (recent_predictions >= threshold[parent_model]).sum() > 0:
                                predictions[mdl] = 0.0

        # ====================================================================
        # 步骤 6: 更新预测缓冲区
        # ====================================================================

        # 将当前预测添加到每个模型的缓冲区
        # deque 会自动维护固定长度（maxlen=30），旧的预测会被自动移除
        for mdl in predictions.keys():
            self.prediction_buffer[mdl].append(predictions[mdl])

        # ====================================================================
        # 步骤 7: 语音活动检测（VAD）过滤
        # ====================================================================

        # 如果启用了 VAD
        if self.vad_threshold > 0:
            if timing:
                vad_start = time.time()

            # 使用 VAD 模型处理音频
            self.vad(x)

            if timing:
                timing_dict["models"]["vad"] = time.time() - vad_start

            # 获取 VAD 分数
            # 从当前帧前 0.4 到 0.56 秒（约 3 帧）的 VAD 分数
            # 索引 [-7:-4] 对应这个时间范围
            vad_frames = list(self.vad.prediction_buffer)[-7:-4]

            # 取这些帧的最大 VAD 分数
            vad_max_score = np.max(vad_frames) if len(vad_frames) > 0 else 0

            # 如果最大 VAD 分数低于阈值（说明没有语音）
            for mdl in predictions.keys():
                if vad_max_score < self.vad_threshold:
                    # 将所有模型的预测归零
                    predictions[mdl] = 0.0

        # ====================================================================
        # 步骤 8: 返回结果
        # ====================================================================

        if timing:
            # 返回预测和计时信息的元组
            return predictions, timing_dict
        else:
            # 只返回预测
            return predictions

    # ========================================================================
    # 音频片段预测方法
    # ========================================================================

    def predict_clip(self, clip: Union[str, np.ndarray], padding: int = 1,
                     chunk_size=1280, **kwargs):
        """
        对完整的音频片段进行预测，模拟流式预测

        这个方法用于对预先录制的音频文件进行批量预测，
        适用于离线评估、测试和调试。

        输入的音频片段必须是 16-bit, 16kHz, 单声道 WAV 文件。

        Args:
            clip (Union[str, np.ndarray]): 16-bit PCM, 16kHz, 单声道 WAV 文件的路径，
                                          或包含相同类型数据的 1D 数组

            padding (int): 在片段开头/结尾填充的静音秒数，
                          以确保短片段可以正确处理（默认: 1）
                          填充可以确保片段边缘的唤醒词也能被检测到

            chunk_size (int): 传递给模型的每个音频块的大小（采样点数）
                             默认 1280 对应 80ms

            kwargs: 传递给类 `predict` 方法的任何关键字参数
                   例如 patience, threshold, debounce_time 等

        Returns:
            list: 包含音频片段的逐帧预测字典的列表
                 每个元素是一个 predict() 方法返回的字典

        示例：
            >>> predictions = model.predict_clip('audio.wav')
            >>> for i, pred in enumerate(predictions):
            ...     print(f"Frame {i}: {pred}")
            Frame 0: {'alexa': 0.01, 'hey_mycroft': 0.02}
            Frame 1: {'alexa': 0.05, 'hey_mycroft': 0.01}
            ...
        """
        # ====================================================================
        # 步骤 1: 加载音频数据
        # ====================================================================

        if isinstance(clip, str):
            # 如果输入是文件路径，加载 WAV 文件
            with wave.open(clip, mode='rb') as f:
                # 读取所有帧并转换为 16-bit 整数数组
                data = np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16)
        elif isinstance(clip, np.ndarray):
            # 如果输入已经是数组，直接使用
            data = clip

        # ====================================================================
        # 步骤 2: 添加静音填充
        # ====================================================================

        if padding:
            # 在音频前后添加指定秒数的静音
            # 这确保了：
            # - 片段开头的唤醒词有足够的上下文
            # - 片段结尾的唤醒词不会被截断
            data = np.concatenate(
                (
                    np.zeros(16000 * padding).astype(np.int16),  # 前置静音
                    data,                                         # 原始音频
                    np.zeros(16000 * padding).astype(np.int16)   # 后置静音
                )
            )

        # ====================================================================
        # 步骤 3: 逐块预测
        # ====================================================================

        # 初始化预测列表
        predictions = []
        step_size = chunk_size

        # 以步长为 chunk_size 遍历整个音频
        for i in range(0, data.shape[0] - step_size, step_size):
            # 提取当前块
            chunk = data[i:i + step_size]

            # 使用 predict 方法进行预测
            # kwargs 可以包含 patience, threshold 等参数
            predictions.append(self.predict(chunk, **kwargs))

        return predictions

    # ========================================================================
    # 内部方法：获取误报预测帧
    # ========================================================================

    def _get_positive_prediction_frames(
            self,
            file: str,
            threshold: float = 0.5,
            return_type: str = "features",
            **kwargs
            ):
        """
        获取输入音频数据的预测，并返回所有分数高于 `threshold` 参数的帧的
        音频特征（embeddings）或音频数据

        这是一个内部方法，主要用于收集误报预测样本，以便后续用于
        改进模型训练。

        工作流程：
        1. 对音频文件逐帧预测
        2. 当预测分数超过阈值时，记录该帧
        3. 提取该帧的特征或原始音频
        4. 合并所有误报帧并返回

        Args:
            file (str): 要处理的 16-bit 16kHz WAV 音频文件的路径

            threshold (float): 音频特征帧被返回所需的最低分数
                              默认 0.5

            return_type (str): 检测到阳性预测时返回的数据类型
                             可以是 'features' 或 'audio'，
                             分别返回音频 embeddings 或原始音频数据

            kwargs: 传递给类 `predict` 方法的任何关键字参数

        Returns:
            dict: 以文件名为键，N x M 数组为值的字典，
                 其中 N 是样本数，M 是音频特征数，
                 取决于模型输入形状

        示例：
            >>> false_positives = model._get_positive_prediction_frames(
            ...     'background_noise.wav',
            ...     threshold=0.5,
            ...     return_type='features'
            ... )
            >>> print(false_positives)
            {'alexa': array([[...], [...], ...]),  # N个误报帧的特征
             'hey_mycroft': array([[...]])}
        """
        # ====================================================================
        # 步骤 1: 加载音频文件
        # ====================================================================

        # 使用 wave 模块加载 WAV 文件
        with wave.open(file, mode='rb') as f:
            # 读取所有帧并转换为 16-bit 整数数组
            data = np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16)

        # ====================================================================
        # 步骤 2: 逐帧预测并收集阳性样本
        # ====================================================================

        # 使用 defaultdict 存储每个标签的阳性数据
        positive_data = defaultdict(list)
        step_size = 1280  # 80ms 步长

        # 遍历整个音频
        for i in range(0, data.shape[0] - step_size, step_size):
            # 对当前块进行预测
            predictions = self.predict(data[i:i + step_size], **kwargs)

            # 检查每个标签的预测分数
            for lbl in predictions.keys():
                # 如果分数超过阈值
                if predictions[lbl] >= threshold:
                    # 获取该标签的父模型
                    mdl = self.get_parent_model_from_label(lbl)

                    # 获取该帧的特征
                    features = self.preprocessor.get_features(self.model_inputs[mdl])

                    # 根据返回类型保存数据
                    if return_type == 'features':
                        # 保存特征向量
                        positive_data[lbl].append(features)

                    if return_type == 'audio':
                        # 保存原始音频上下文
                        # 包含激活前 3 秒和激活后 1 秒，共 4 秒
                        context = data[max(0, i - 16000*3):i + 16000]

                        # 只保存完整的 4 秒片段
                        if len(context) == 16000 * 4:
                            positive_data[lbl].append(context)

        # ====================================================================
        # 步骤 3: 合并数据
        # ====================================================================

        # 将列表中的数据垂直堆叠成 2D 数组
        positive_data_combined = {}
        for lbl in positive_data.keys():
            positive_data_combined[lbl] = np.vstack(positive_data[lbl])

        return positive_data_combined

    # ========================================================================
    # 内部方法：Speex 噪声抑制
    # ========================================================================

    def _suppress_noise_with_speex(self, x: np.ndarray, frame_size: int = 160):
        """
        使用 SpeexDSP 噪声抑制算法处理输入音频

        注意：此函数会更新现有 Speex 噪声抑制对象的状态，
        不应在外部调用。

        SpeexDSP 特点：
        - 轻量级，CPU 开销小
        - 适合稳态背景噪声（如风扇、空调噪声）
        - 处理流式音频，维护内部状态
        - 需要固定的帧大小（160 采样点 = 10ms）

        Args:
            x (ndarray): 要处理的 16-bit, 16kHz 音频
                        必须始终是 `frame_size` 的整数倍

            frame_size (int): Speex 噪声抑制器使用的帧大小
                             必须与噪声抑制器初始化时指定的帧大小匹配
                             默认 160（对应 10ms @ 16kHz）

        Returns:
            ndarray: 应用噪声抑制后的输入音频

        工作原理：
        1. 将输入音频分成固定大小的帧
        2. 对每一帧应用 Speex 噪声抑制
        3. 将处理后的帧重新组合成完整音频
        """
        # ====================================================================
        # 逐帧处理音频
        # ====================================================================

        cleaned = []

        # 以 frame_size 为步长遍历音频
        for i in range(0, x.shape[0], frame_size):
            # 提取当前帧
            chunk = x[i:i + frame_size]

            # 使用 Speex 处理该帧
            # process() 方法接收字节流，返回处理后的字节流
            # tobytes() 将 numpy 数组转换为字节
            cleaned.append(self.speex_ns.process(chunk.tobytes()))

        # ====================================================================
        # 重组音频
        # ====================================================================

        # 将所有处理后的帧连接成一个字节串
        cleaned_bytestring = b''.join(cleaned)

        # 将字节串转换回 numpy 数组
        cleaned_array = np.frombuffer(cleaned_bytestring, np.int16)

        return cleaned_array
