#!/usr/bin/env python3
"""
自定义麦克风检测示例 - 只加载指定的唤醒词模型
"""

import pyaudio
import numpy as np
from openwakeword.model import Model

# 配置：指定要加载的模型
MODELS_TO_LOAD = [
    "hey_jarvis",  # 可以只写名字
    #"alexa",       # 或者完整路径
]

# 麦克风参数
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 16000
CHUNK = 1280

# 初始化音频流
audio = pyaudio.PyAudio()
mic_stream = audio.open(format=FORMAT, channels=CHANNELS, rate=RATE, input=True, frames_per_buffer=CHUNK)

# 加载指定的模型（使用 ONNX 框架）
print(f"加载模型: {MODELS_TO_LOAD}")
owwModel = Model(
    wakeword_models=MODELS_TO_LOAD,
    inference_framework="onnx"
)

n_models = len(owwModel.models.keys())
print(f"已加载 {n_models} 个模型")

# 监听循环
if __name__ == "__main__":
    print("\n" + "="*100)
    print("开始监听唤醒词...")
    print("="*100)
    print("\n"*(n_models*3))

    try:
        while True:
            # 获取音频数据
            audio_data = np.frombuffer(mic_stream.read(CHUNK), dtype=np.int16)

            # 预测
            prediction = owwModel.predict(audio_data)

            # 格式化输出
            n_spaces = 16
            output_header = """
            模型名称           | 分数  | 状态
            --------------------------------------
            """

            for mdl in owwModel.prediction_buffer.keys():
                scores = list(owwModel.prediction_buffer[mdl])
                curr_score = format(scores[-1], '.20f').replace("-", "")

                status = "检测到唤醒词!" if scores[-1] > 0.5 else "--"
                output_header += f"""{mdl}{" "*(n_spaces - len(mdl))}   | {curr_score[0:5]} | {status}
            """

            # 打印结果（覆盖之前的输出）
            print("\033[F"*(4*n_models+1))
            print(output_header, "                             ", end='\r')

    except KeyboardInterrupt:
        print("\n\n停止监听")
        mic_stream.stop_stream()
        mic_stream.close()
        audio.terminate()
