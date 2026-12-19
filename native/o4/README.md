# Breeze O4 音频子进程

GitHub v0.3.0 提供源码，GGUF 权重准备发布到 Hugging Face：<https://huggingface.co/lilillk233/qwen4-35b-a3b-audio-encoder-prepreview>。参见[权重清单](../../RUNTIME.md)和[模型卡](../../HF_MODEL_CARD.md)。独立编码只需自行编译的程序和一个 GGUF，推荐 F16。输出是 SVE3 嵌入文件，生成转写、回答或工具调用还需要另行接入宿主。

## 运行

在仓库根目录打开 PowerShell，准备好 CMake 3.18+、支持 OpenMP 的 C++17 编译器和 Visual Studio 生成器。将 F16 权重和自己的 16 kHz PCM16 音频放到仓库根目录。

    cmake -S native/o4 -B build/o4
    cmake --build build/o4 --config Release
    .\build\o4\Release\strata-audio.exe --model o4_native-f16.gguf --backend cpu --threads 6 --wav clip.wav --out demo.sve3 --json

Linux x86_64 CUDA 12 版按「重建和验收」一节构建（sm_70 + OpenMP），拷贝后用 chmod +x strata-audio 恢复权限。将设备号替换为可用的逻辑 GPU 编号。

    ./strata-audio --model o4_native-f16.gguf --backend gpu --device 3 --wav clip.wav --out demo.sve3 --json

输入为 16 kHz PCM16 WAV，30 ms 至 300 秒，多通道取均值。使用可信的本地权重和文件。输出路径的父目录需存在。auto 在 CUDA 初始化失败时走 CPU，显式 gpu 失败会报错。CUDA 版在显存缓存展开为 FP32 的大型矩阵，CPU 负责 log-mel 及软 token 拼接，卷积、两组 Transformer、池化和桥在 GPU 上运行。Q8_0 节省磁盘，显存仍需约 4 GB 加运行时和激活空间。首次请求包含权重展开和上传。长录音的内存开销和延迟更高，未做上限压测。

## 常驻与 Strata

将编译好的程序、权重、clip.wav 和 worker.py 放在同一目录，使用 Python 标准库封装，同一实例可连续编码。调用方在引擎读完记录后负责清理输出文件。

    from worker import O4Worker
    with O4Worker("o4_native-f16.gguf", "encoded", backend="cpu") as encoder:
        path, n = encoder.encode("clip.wav")
        print(path, n, encoder.last)

直接使用 --serve 时省略 --wav、--out。读取 stdout 的 ready 行后，每次向 stdin 写入 WAV 路径、一个制表符、输出路径和换行，刷新后读一行 JSON。路径可含空格。发送 quit 换行结束。遇错误进程退出，父进程应检查退出码并重建实例。请串行提交，写入和读取的路径均由父进程控制。

自己重写封装时留意一个坑：请求锁必须可重入，否则在持锁路径里再调启动逻辑就会永久卡住且不报错。我们发布的第一版 [integration/native_audio_subprocess.py](integration/native_audio_subprocess.py) 正好踩了它——格式级测试全过，只有对着真实编码器端到端跑才暴露；现已改为 `RLock` 并把启动移出请求锁。

Strata 现有 terminal/serve/server.py 的音频分支接受 encode(source) 返回 (Path, n)。从 worker 导入 strata_decode 并传入 decode=strata_decode 可复用原服务对非 WAV 来源的解码。在服务生命周期中持有一个 O4Worker 并在退出时 close。保持 audio_native_tokens=False，_mode 为 sve3_o4，no_default_prompt=True。在音频槽放置 n 个 pad，并使用现有嵌入文件通路传给 engine/src/program/generate.cpp。不要再次加边界或软 token。此处是接入示例，未替换线上服务。

## 权重与记录

使用 Breeze 1217 pilot 第 32 步的 pilot_32.npz，SHA-256 为 ace57feba4997178288ab72af87ecb5241d8b214cc19cfc113c22cfc6b788c53。源 Omni 3B 是 Q8_0，F16 版来自反量化与融合。每份包含 552 个张量。投影及前四层 Thinker 共 29 个 LoRA 更新已融合。保留固定模板的 15 行前缀和 3 行后缀向量，移除完整词表和语言生成路径。四层 Thinker 参与音频特征计算。

处理顺序为 log-mel、两层卷积、32 层音频塔、池化与投影、固定模板包裹、四层 Thinker、取音频位置、桥、门控逐通道卷积残差、左右软 token。桥为 z = x @ W_base + b_base + (x @ a) @ b，随后 z += conv1d(z, dw_w, dw_b, groups=8192, padding=1) * tanh(dw_gate)。桥和软 token 保存为原始 FP32。o4.left_ids 和 o4.right_ids 保存边界 ID。实际输出使用 o4.soft 的前五行、T 行音频、最后两行。

SVE3 开头是 5 个小端 int32，依次为 0x33455653、T+7、2、3、8192。标志 3 表示一维 RoPE 和第 0 层置零。随后是连续的小端 float32 行，在第 2 层替换完整 HC。文件大小为 20 + (T+7)*8192*4 字节。

## 重建和验收

源码在 native/o4。示例针对 V100 和具备 AVX2、F16C、FMA 的 CPU，其他设备须调整架构参数或关闭 O4_AVX2。从源码目录运行，可按需关闭 O4_CUDA。

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DO4_CUDA=ON -DO4_AVX2=ON -DCMAKE_CUDA_ARCHITECTURES=70
    cmake --build build --config Release
    python export_audio_encoder5.py --encoder /path/to/qwen2.5-omni-3b-q8 --adapter /path/to/pilot_32.npz --out /path/to/new-output

完整导出需原始两份 GGUF、处理器配置、Python、NumPy、gguf、PyTorch 和兼容 Qwen2.5 Omni 的 transformers。本次交付从已有融合包恢复，用以下路径剔除重复占位行并还原训练参数，未重跑完整源模型导出。请在仓库 native/o4 下运行，使用新的输出目录。

    python recover_1219c.py ../../weights/o4_1219/original .
    python pack.py . ../../results/q4_o4_agent/breeze_1217/pilot1/pilot_32.npz ./rebuilt   # pilot_32.npz 不入 git，见 ../../RUNTIME.md
    python verify.py

verify.py 针对本仓库已保存的 release 与原始参考数据，检查两份包哈希、模板、桥及软 token，比较保存的 SVE3。verification.json 中的误差排除了 7 行软 token，软 token 单独逐元素核对。ag_000 有 PyTorch FP32 参考，ag_003 用于跨后端和常驻检查。未验证完整主模型的生成质量。Q8_0 在首段的最低单行余弦约 0.910，建议优先使用 F16。

2026-12-19 提速版的回归测试见 [../../results/q4_o4_agent/AUDIO_AGENT_20261219.md](../../results/q4_o4_agent/AUDIO_AGENT_20261219.md) §4。目录里原有的 *.sve3 和 verification.json 保留最初导出的验证结果。

## 引擎侧接入

本程序只产出 SVE3 记录，不改动引擎。引擎需要的接受侧改造（记录头解析、占位行位置与第 0 层置零、第 inject_layer 层整块四流替换）和参考实现、校验器、常驻子进程驱动、可直接套用的补丁 `sve3_accept.patch`、验收测试均在 [integration/](integration/SVE3_CONTRACT.md)，可直接移植到其它引擎。该补丁是对上游 `main`（`209be8e612f9`）验证过 `git apply --check` 干净应用的，但没在那种构建上编译验证过，所以契约文档才是规范。
