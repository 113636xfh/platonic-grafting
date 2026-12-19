# HuggingFace 上传清单（2026-12-19 已上传，见 VERIFY.md 复核结果）

目标仓库：https://huggingface.co/lilillk233/qwen4-35b-a3b-audio-encoder-prepreview （公开）
上传目录（本地）：`weights/o4_1219/hf_upload/`

## 文件表

| # | 文件 | 字节 | SHA-256 | 结构 | 说明 | 备注 |
|---:|---|---:|:--|:--|:--|:--|
| 1 | `o4_native-f16.gguf` | `1,964,855,488` | `6d24a6f7156ef03e3177dab75df52f2cbb5ae62e34a51b2befda93ecf9747e1b` | GGUF v3, 552 tensors, 44 metadata keys | 运行时成品，推荐。mel 前端 + 32 层 Qwen2.5-Omni-3B 音频塔 + 塔→文本投影 + 前 4 层 Thinker + 18 行模板（15 前缀 / 3 后缀）+ 桥与 7 个边界软 token（FP32）。供体上的 r=64 LoRA（29 对）已合并进权重 | FP16 张量为主，桥与软 token 为 FP32 |
| 2 | `o4_native-q8_0.gguf` | `1,081,304,256` | `cc5957ec85191c62aec7c0dd8b3934dfcc0fec8bf95940de71ec793ca517d560` | GGUF v3, 552 tensors, 44 metadata keys | 同一张图的 Q8_0 版本，磁盘与内存更省。**最差单行余弦 0.9098**，优先用 F16 | 与 F16 包张量名一一对应 |
| 3 | `SHA256SUMS` | `171` | `80c518f51ce3fc2441b6540eb2080cc7aa301fe3c50a6f4889f5c17f1a88b675` | 纯文本 2 行，LF | 两个 GGUF 的校验和，下载后 `sha256sum -c SHA256SUMS` | 不含本文件自身，也不含下面三个 legal 文件 |
| 4 | `verification.json` | `2,048` | `1f292d54c074662048ac5de44b3ff5d563a1b5f1846beeb460de67c83b6cd5ce` | JSON，2,048 B | 随包的数值验收记录：两个包的 sha/bytes/tensors，以及 5 组与独立 PyTorch FP32 参考的比对（整段余弦、最差单行、相对 L2、最大绝对误差） | 用户可据此证明自己这份拷贝行为一致 |
| 5 | `NOTICE` | `2,277` | `a909d285dbf65e68395eef098617f487ddb66011c7945876d9c4de362028348c` | 纯文本 | Qwen 研究许可 §3 c 要求的署名声明 | 与 GitHub legal/NOTICE 逐字节相同 |
| 6 | `QWEN-LICENSE.txt` | `7,387` | `ae8ef9d3fb476f735d9b9abeaab73b7f778b121c77427cd918ec3da01eefbc44` | 纯文本 | Qwen Research License Agreement 全文原样 | 再分发权重时必须一并携带 |
| 7 | `QWEN-DERIVATIVE-CHANGES.md` | `4,348` | `8cdb6edf9eab40166afae6bbe679229dac332b53ded959d007817f1ea5b4b5e0` | 纯文本 | §3 b 要求的变更说明：删了什么、留但改了什么、加了什么、没动什么 | 与 GitHub legal/ 同名文件逐字节相同 |

合计 **3,046,175,975 字节 ≈ 3.05 GB**。

## 页正文（上传后成为权重页 README.md）

源文件：GitHub `HF_MODEL_CARD.md`（含 YAML front matter：`license: other / qwen-research-license`、`base_model: Qwen/Qwen2.5-Omni-3B`、`pretty_name …(pre-preview)…`）。它不进入上面的文件表校验，因为上传时改名。

## 不上传

- 引擎二进制（`strata-audio`、`strata-audio.exe`）、`strata_audio.cpp`、`gpu.cuh`、`CMakeLists.txt`、`worker.py` —— 源码轨只在 GitHub
- 宿主 LLM 权重、合成训练音频与底噪、引擎日志、训练缓存
- `example.sve3` 样例记录（本目录未放，若日后放需同步进 `SHA256SUMS`）

## 两个需要复核方知情的点

1. 两个 GGUF 的元数据里有一键 `breeze.adapter_sha256 = ace57feb…256`：这是打包时写入的取值来源指纹，**不指向任何已发布文件**，只是溯源。若要清掉它必须重新导出，包哈希会全变，STATUS / RUNTIME / 卡里的哈希与验收记录都要重算——不建议在发布这一刻动。
2. `SHA256SUMS` 只覆盖两个 GGUF（保持 `sha256sum -c SHA256SUMS` 在只下载两个包时可独立成立）。三个 legal 文件与 `verification.json` 不在其内，靠下表哈希核对。

## 上传后验收（在从未编译过的机器上）

```bash
hf download lilillk233/qwen4-35b-a3b-audio-encoder-prepreview \
  o4_native-f16.gguf o4_native-q8_0.gguf SHA256SUMS verification.json --local-dir ./dl
cd dl && sha256sum -c SHA256SUMS
# 逐个与上表 SHA-256 比对；legal 三件核对存在且非空
git clone --depth 1 --branch v0.3.0 https://github.com/113636xfh/platonic-grafting.git
cmake -S platonic-grafting/native/o4 -B build/o4 -DCMAKE_BUILD_TYPE=Release && cmake --build build/o4
build/o4/strata-audio --model dl/o4_native-f16.gguf --backend cpu --wav clip.wav --out clip.sve3 --json
PYTHONPATH=platonic-grafting/native/o4/integration python -c "from sve3 import validate; print(validate('clip.sve3', expect_width=8192, expect_layer=2))"
```
