# 发布复核 · 2026-12-19 上传批次

对象：<https://huggingface.co/lilillk233/qwen4-35b-a3b-audio-encoder-prepreview>（公开，不 gated）

## 1. 服务器上现在有什么

9 个条目，合计 `3,046,189,880` 字节：

| 条目 | 字节 | 存储 |
|---|---:|:--|
| `o4_native-f16.gguf` | `1,964,855,488` | LFS |
| `o4_native-q8_0.gguf` | `1,081,304,256` | LFS |
| `SHA256SUMS` | `171` | git |
| `verification.json` | `2,048` | git |
| `NOTICE` | `2,277` | git |
| `QWEN-LICENSE.txt` | `7,387` | git |
| `QWEN-DERIVATIVE-CHANGES.md` | `4,348` | git |
| `README.md`（模型卡页正文） | `12,275` | git |
| `.gitattributes` | `1,630` | git（含 `o4_native-f16.gguf`、`o4_native-q8_0.gguf` 的 LFS 规则） |

页正文的 front matter 被服务端解析成标签：`license:other`、`base_model:Qwen/Qwen2.5-Omni-3B`、`base_model:quantized:…`、`gguf`、`non-commercial` 等。

## 2. 已核对（字节级）

- **两个权重包**：服务端记录的 LFS SHA-256 与我们自己算的一致，即 `6d24a6f7…9747e1b`（F16）与 `cc5957ec…517d560`（Q8_0）；字节数一致。
- **文本文件**：从服务端重新拉回一份放在 `live_copy_20261219/`，逐个算 SHA-256 与待传清单一致（`NOTICE` `a909d285…`、`QWEN-LICENSE.txt` `ae8ef9d3…`、`QWEN-DERIVATIVE-CHANGES.md` `8cdb6edf…`、`SHA256SUMS` `80c518f5…`、`verification.json` `1f292d54…`）。
- **模型卡**：`live_copy_20261219/README.md` 与本目录 `README.md` 字节相同（`12,275`）。本目录的 `MANIFEST.md` 是我方最初的待传清单；页正文后来被改写（见 §5），两者不是同一文本。

## 3. 功能级验收（从服务器取权重，用编码器再编一遍）

状态：**进行中**。e5 直连 huggingface.co 与 github.com 超时，改用 `hf-mirror.com` 取 `o4_native-f16.gguf` / `o4_native-q8_0.gguf` / `SHA256SUMS` / `verification.json` / `README.md`，`sha256sum -c SHA256SUMS` 通过后用 12-19 那台机器上通过过验收的编码器分别以 CPU 与 CUDA 编同一录音，比对 SVE3 头（magic / `n_rows` / `inject_layer` / `flags` / `width` / 文件长 = `20 + n_rows·width·4`）与两段数据是否逐字节一致。结果回填本节。

```
（待回填）
```

## 4. 上传过程留下的痕迹（按用户决定：不处理）

| 提交 | 时间 (UTC) | 当时页正文 | 做了什么 |
|---|---|---:|:--|
| `8358b23d` | 13:07:59 | — | 建仓库 |
| `3f490e8a` | 13:22:26 | `12,444` B，`8ceea59e…` | 仅为预览临时上传我方草稿 |
| `31d95139` | 13:23:13 | 撤下 | |
| `9be9a862` | 14:02:57 | 无页正文 | 权重包、`SHA256SUMS`、`verification.json`、许可三件先入库 |
| `71ed30c3` | 14:07:58 | `11,562` B，`69410495…` | 正式发布页正文：讲清移植、并补 F16 与完整 Omni-3B 的对照 |
| `ded1ca50` | 14:35:04 | `12,275` B，`8f20697d…` = 现在页面上那份 | 补 OpenBookQA 的 `off` 对照与 `low` 推理行 |

预览那次的文本（`12,444` B）仍可在 HF 历史提交页读到；它是现在文案的早期草稿，同源、不含内部路径或凭据。

## 5. 与 GitHub 侧的一致性

页正文引用 `results/q4_o4_agent/RELEASE_EVAL.md`、`RUNTIME.md`、`legal/` 三件、`native/o4/integration/{SVE3_CONTRACT.md,engine_accept_code.md}` 与 `tree/v0.3.0/native/o4`：全部在 `origin/main` 上存在，无死链。页正文里的每个分数都在 `RELEASE_EVAL.md` 里有同一数字与样本量（`n`），抽查 OpenBookQA 的 `106/200`、`158/200`、推理 token 均值 `53.6` 与配对检验 `p = 2.7e-10` 与本批原始计数一致。

## 6. 本目录的约定

`weights/<批次>/upload_<日期>/` 只放一次发布的文字记录：页正文（`README.md`）、待传清单（`MANIFEST.md`）、本复核（`VERIFY.md`）、以及从服务器拉回的文字副本（`live_copy_<日期>/`）。权重二进制、训练与评测载荷一律不入 git（`weights/<批次>/.gitignore` 默认全忽略，只放行 `upload_*/`）。
