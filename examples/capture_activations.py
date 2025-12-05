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
# 脚本功能概述：唤醒词激活音频捕获工具
#
# 本脚本是一个持续运行的唤醒词检测和音频捕获工具，主要用于收集唤醒词激活时的音频样本。
#
# 核心功能：
# 1. 实时监听麦克风输入的音频流
# 2. 使用 openWakeWord 模型持续检测唤醒词
# 3. 当检测到唤醒词（分数超过阈值）时，自动保存包含激活前后语境的音频片段
# 4. 每个激活片段保存为独立的 WAV 文件，文件名包含时间戳和模型名称
#
# 工作流程：
# 1. 初始化阶段：
#    - 解析命令行参数（输出目录、阈值、模型路径等）
#    - 根据操作系统选择合适的音频库（Windows 使用 PyAudioWPatch，其他系统使用 PyAudio）
#    - 配置音频流参数（16kHz 单声道，16位 PCM）
#    - 加载 openWakeWord 模型（可以是特定模型或所有预训练模型）
#
# 2. 检测循环：
#    - 从麦克风读取音频块（默认 1280 个采样点，约 80ms）
#    - 将音频送入 openWakeWord 模型进行预测
#    - 检查每个模型的预测分数是否超过阈值
#    - 如果超过阈值，记录激活时间
#
# 3. 音频保存机制：
#    - 等待 1 秒延迟（save_delay），以捕获激活后的音频上下文
#    - 检查是否满足冷却时间（cooldown，4秒），避免重复保存同一次激活
#    - 从 preprocessor 的缓冲区中提取最近 5 秒的原始音频
#    - 保存为 WAV 文件，文件名格式：YYYY_MM_DD_HH_MM_SS_modelname.wav
#    - 可选：播放提示音以通知用户检测到激活
#
# 关键设计考虑：
# - 使用缓冲区机制：openWakeWord 的预处理器内部维护一个原始音频缓冲区，
#   这使得我们可以在检测到激活后回溯获取激活之前的音频
# - 延迟保存策略：在检测到激活后等待 1 秒再保存，这样可以捕获激活后的音频上下文，
#   使得保存的音频片段更完整（激活点大约在音频的第 4 秒位置）
# - 冷却机制：设置 4 秒冷却期，防止同一次唤醒被重复保存多次
# - 跨平台兼容性：Windows 和其他操作系统使用不同的 PyAudio 版本
#
# 应用场景：
# - 收集真实环境中的唤醒词样本用于模型评估
# - 分析误报和漏报的具体案例
# - 构建训练数据集
# - 调试和优化唤醒词检测性能
#
##################################################################################################

# This example scripts runs openWakeWord continuously on a microphone stream,
# and saves 5 seconds of audio immediately before the activation as WAV clips
# in the specified output location.

##################################

# ============================================================================
# 导入必要的库
# ============================================================================

import os  # 用于文件和目录操作
import platform  # 用于检测操作系统类型
import collections  # 用于 defaultdict，存储每个模型的激活时间列表
import time  # 用于时间戳和延迟控制

# 根据操作系统选择合适的音频库
# Windows 系统需要使用 PyAudioWPatch 来正确捕获音频
# 其他系统（Linux、macOS）使用标准的 PyAudio
if platform.system() == "Windows":
    import pyaudiowpatch as pyaudio
else:
    import pyaudio

import numpy as np  # 用于音频数据的数组处理
from openwakeword.model import Model  # openWakeWord 的核心模型类
import openwakeword  # 用于获取预训练模型路径
import scipy.io.wavfile  # 用于保存 WAV 音频文件
import datetime  # 用于生成带时间戳的文件名
import argparse  # 用于解析命令行参数
from utils.beep import playBeep  # 用于播放激活提示音

# ============================================================================
# 命令行参数解析
# ============================================================================

# 创建参数解析器
parser = argparse.ArgumentParser()

# --output_dir: 保存激活音频片段的目录（必需参数）
parser.add_argument(
    "--output_dir",
    help="Where to save the audio that resulted in an activation",
    type=str,
    default="./",
    required=True
)

# --threshold: 激活阈值，模型预测分数超过此值才认为检测到唤醒词
# 默认值 0.5 在大多数情况下是一个平衡误报率和召回率的良好起点
parser.add_argument(
    "--threshold",
    help="The score threshold for an activation",
    type=float,
    default=0.5,
    required=False
)

# --vad_threshold: 语音活动检测（Voice Activity Detection）阈值
# 0.0 表示禁用 VAD，启用后可以过滤掉非语音音频段，减少误报
parser.add_argument(
    "--vad_threshold",
    help="""The threshold to use for voice activity detection (VAD) in the openWakeWord instance.
            The default (0.0), disables VAD.""",
    type=float,
    default=0.0,
    required=False
)

# --noise_suppression: 是否启用 Speex 噪声抑制
# 在嘈杂环境中启用此选项可以提高检测准确性
parser.add_argument(
    "--noise_suppression",
    help="Whether to enable speex noise suppression in the openWakeWord instance.",
    type=bool,
    default=False,
    required=False
)

# 注意：这里重新创建了 parser，会覆盖之前的参数定义
# 这可能是代码中的一个小问题，但实际运行时所有参数都会被重新添加
parser = argparse.ArgumentParser()

# --chunk_size: 每次处理的音频采样点数量
# 默认 1280 采样点 = 80ms 的音频（在 16kHz 采样率下）
# 较小的块大小可以降低延迟，但会增加 CPU 负载
parser.add_argument(
    "--chunk_size",
    help="How much audio (in number of 16khz samples) to predict on at once",
    type=int,
    default=1280,
    required=False
)

# --model_path: 指定要加载的模型名称或路径
# 如果为空，则加载所有预训练模型
# 可以是模型名称的一部分，脚本会在预训练模型中搜索匹配项
parser.add_argument(
    "--model_path",
    help="The path of a specific model to load",
    type=str,
    default="",
    required=False
)

# --inference_framework: 推理框架选择
# 'tflite' 通常更快且内存占用更小
# 'onnx' 在某些平台上可能有更好的兼容性
parser.add_argument(
    "--inference_framework",
    help="The inference framework to use (either 'onnx' or 'tflite'",
    type=str,
    default='tflite',
    required=False
)

# --disable_activation_sound: 禁用激活提示音
# 默认情况下，检测到唤醒词时会播放提示音
# 使用此标志可以静默捕获，适合在后台运行
parser.add_argument(
    "--disable_activation_sound",
    help="Disables the activation sound, clips are silently captured",
    action='store_true',  # 这是一个布尔标志，出现即为 True
    required=False
)

# 解析所有命令行参数
args = parser.parse_args()

# ============================================================================
# 配置和初始化麦克风音频流
# ============================================================================

# 音频格式配置
FORMAT = pyaudio.paInt16  # 16位整数格式（PCM）
CHANNELS = 1  # 单声道（mono）- openWakeWord 只需要单声道音频
RATE = 16000  # 采样率 16kHz - openWakeWord 的标准采样率
CHUNK = args.chunk_size  # 每次读取的音频帧数

# 创建 PyAudio 实例
audio = pyaudio.PyAudio()

# 打开麦克风输入流
# format: 音频数据格式
# channels: 声道数
# rate: 采样率
# input: True 表示这是输入流（从麦克风读取）
# frames_per_buffer: 每次读取的帧数，影响延迟和性能
mic_stream = audio.open(
    format=FORMAT,
    channels=CHANNELS,
    rate=RATE,
    input=True,
    frames_per_buffer=CHUNK
)

# ============================================================================
# 加载 openWakeWord 模型
# ============================================================================

# 如果用户指定了模型路径
if args.model_path:
    # 获取所有预训练模型的路径列表
    model_paths = openwakeword.get_pretrained_model_paths()

    # 在预训练模型中搜索匹配用户指定名称的模型
    # 这里使用简单的子串匹配，所以用户只需提供模型名称的一部分
    for path in model_paths:
        if args.model_path in path:
            model_path = path

    # 如果找到了匹配的模型
    if model_path:
        # 创建 Model 实例，加载指定的模型
        owwModel = Model(
            wakeword_models=[model_path],  # 只加载这一个模型
            enable_speex_noise_suppression=args.noise_suppression,  # 噪声抑制设置
            vad_threshold=args.vad_threshold,  # VAD 阈值设置
            inference_framework=args.inference_framework  # 推理框架选择
        )
    else:
        # 如果没有找到匹配的模型，打印错误信息并退出
        print(f'Could not find model "{args.model_path}"')
        exit()
else:
    # 如果用户没有指定模型，加载所有预训练模型
    # 这将加载 openWakeWord 提供的所有默认唤醒词模型
    owwModel = Model(
        enable_speex_noise_suppression=args.noise_suppression,
        vad_threshold=args.vad_threshold
    )

# ============================================================================
# 配置音频保存的时间参数
# ============================================================================

# save_delay: 检测到激活后等待的时间（秒）
# 这个延迟确保我们能捕获到唤醒词之后的音频上下文
# 例如，用户可能说 "Hey Siri, what's the weather?"
# 延迟 1 秒可以捕获 "what's the weather?" 的开头部分
save_delay = 1  # seconds

# cooldown: 冷却时间（秒）
# 在保存一个激活片段后，需要等待这么长时间才能保存下一个
# 这防止同一次唤醒被多次保存（因为模型可能连续多帧都输出高分数）
cooldown = 4  # seconds

# ============================================================================
# 创建输出目录
# ============================================================================

# 如果指定的输出目录不存在，则创建它
if not os.path.exists(args.output_dir):
    os.mkdir(args.output_dir)

# ============================================================================
# 主检测循环
# ============================================================================

if __name__ == "__main__":
    # 初始化状态变量

    # last_save: 记录上次保存音频的时间戳
    # 用于实现冷却机制，确保两次保存之间至少间隔 cooldown 秒
    last_save = time.time()

    # activation_times: 使用 defaultdict(list) 存储每个模型的激活时间列表
    # 键是模型名称，值是时间戳列表
    # defaultdict 的好处是访问不存在的键时会自动创建一个空列表
    activation_times = collections.defaultdict(list)

    # 打印提示信息，告知用户脚本已开始监听
    print("\n\nListening for wakewords...\n")

    # 无限循环，持续监听和检测
    while True:
        # ====================================================================
        # 步骤 1: 从麦克风读取音频数据
        # ====================================================================

        # mic_stream.read(CHUNK) 从麦克风读取 CHUNK 个音频帧
        # 返回的是字节流，需要转换为 numpy 数组
        # dtype=np.int16 指定数据类型为 16 位有符号整数
        mic_audio = np.frombuffer(mic_stream.read(CHUNK), dtype=np.int16)

        # ====================================================================
        # 步骤 2: 将音频送入 openWakeWord 模型进行预测
        # ====================================================================

        # predict() 方法处理音频并返回所有模型的预测分数
        # 返回值是一个字典：{模型名称: 预测分数}
        # 预测分数范围通常是 0.0 到 1.0，越高表示越可能是唤醒词
        prediction = owwModel.predict(mic_audio)

        # ====================================================================
        # 步骤 3: 检查每个模型的激活状态并决定是否保存音频
        # ====================================================================

        # 遍历所有模型的预测结果
        for mdl in prediction.keys():
            # 子步骤 3.1: 检查预测分数是否超过阈值
            if prediction[mdl] >= args.threshold:
                # 如果超过阈值，记录当前时间戳到该模型的激活时间列表
                # 这样我们可以跟踪激活持续的时间
                activation_times[mdl].append(time.time())

            # 子步骤 3.2: 检查是否应该保存音频片段
            # 需要同时满足三个条件：
            # 1. activation_times.get(mdl) 不为空（表示该模型有激活记录）
            # 2. (time.time() - last_save) >= cooldown（距离上次保存已过冷却时间）
            # 3. (time.time() - activation_times.get(mdl)[0]) >= save_delay
            #    （距离首次激活已经过了延迟时间）
            if activation_times.get(mdl) and (time.time() - last_save) >= cooldown \
               and (time.time() - activation_times.get(mdl)[0]) >= save_delay:

                # ============================================================
                # 满足保存条件，执行音频保存流程
                # ============================================================

                # 更新最后保存时间为当前时间
                last_save = time.time()

                # 清空该模型的激活时间列表，为下次激活做准备
                activation_times[mdl] = []

                # 生成带时间戳的文件名
                # 格式：YYYY_MM_DD_HH_MM_SS
                detect_time = datetime.datetime.now().strftime("%Y_%m_%d_%H_%M_%S")

                # 打印检测信息到控制台
                print(f'Detected activation from "{mdl}" model at time {detect_time}!')

                # ============================================================
                # 从缓冲区提取音频数据
                # ============================================================

                # owwModel.preprocessor.raw_data_buffer 是预处理器维护的原始音频缓冲区
                # 它持续存储最近的音频数据，使我们能够回溯获取激活前的音频
                #
                # [-16000*5:] 表示取最后 5 秒的音频
                # 计算：16000 采样点/秒 × 5 秒 = 80000 个采样点
                #
                # 为什么是 5 秒？
                # - 包含激活前约 4 秒的音频上下文
                # - 包含激活后约 1 秒的音频上下文（因为 save_delay=1）
                # - 这样激活点大约在音频的 80% 位置，提供了充足的前后语境
                #
                # list() 转换 deque 为列表，np.array() 转换为 numpy 数组
                # .astype(np.int16) 确保数据类型为 16 位整数
                audio_context = np.array(
                    list(owwModel.preprocessor.raw_data_buffer)[-16000*5:]
                ).astype(np.int16)

                # 构建完整的文件名：时间戳_模型名.wav
                fname = detect_time + f"_{mdl}.wav"

                # 使用 scipy 保存为 WAV 文件
                # 参数：
                # - 完整路径（输出目录 + 文件名）
                # - 采样率（16000 Hz）
                # - 音频数据（numpy 数组）
                scipy.io.wavfile.write(
                    os.path.join(os.path.abspath(args.output_dir), fname),
                    16000,
                    audio_context
                )

                # ============================================================
                # 播放激活提示音（如果未禁用）
                # ============================================================

                # 如果用户没有使用 --disable_activation_sound 标志
                if not args.disable_activation_sound:
                    # 播放预设的激活提示音
                    # 提示音文件位于脚本同级目录的 audio/activation.wav
                    playBeep(
                        os.path.join(os.path.dirname(__file__), 'audio', 'activation.wav'),
                        audio  # 传入 PyAudio 实例用于播放
                    )
