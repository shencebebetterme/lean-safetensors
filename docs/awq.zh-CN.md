# 从 Qwen AWQ 权重字节到 ONNX Runtime 的可复核反例

[English](awq.md) · [完整解码层实验](layer.zh-CN.md) · [检查自己的导出文件](#检查自己的导出文件)

两个 ONNX 图都通过了模型结构检查，也都能在 CPU 上运行。**只要在解包时把物理顺序当成通道顺序，就会有 309,780 个系数发生变化。** 我们在转换器中有意加入这一错误，用于检验工具是否能在上线前识别它。实验没有发现 Qwen、Safetensors 或 ONNX Runtime 本身存在缺陷。

![第一层查询投影中 128 行、8 列的差异分布，输入 205、输出 509 的符号翻转。](awq-order.svg)

## 重现实验

安装 [Elan](https://github.com/leanprover/elan)，使用支持 ONNX Runtime CPU 的 Python 3.11 至 3.13。输出目录必须是新目录。

```sh
lake build
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install --only-binary=:all: -r tests/requirements.txt
python3 examples/awq.py qwen7b --output awq-run
python3 examples/awq.py --from-capture awq-run/capture.json --output awq-offline
.lake/build/bin/awq-check awq-run/observations.safetensors
python3 scripts/awq_chart.py awq-run > order.svg
```

第一次运行访问固定版本的公开模型，读取配置、索引、两个分片头部和三段权重。第二次仅用本地记录重新生成图、推理输出和证明。`awq-check` 可以单独在没有 Python 的机器上复核整组记录。

| 探针 | 比较数量 | 正确转换的差异数 | 忽略通道置换的差异数 |
|---|---:|---:|---:|
| 128 个单位向量，全部输出 | 458,752 | 0 | 309,780 |
| 同一批输入，输出 504 至 511 | 1,024 | 0 | 599 |
| 128 维全 1 向量，全部输出 | 3,584 | 0 | 2,660 |

逐项比较的是完整的 binary32 位模式。全 1 输入下，第 509 号输出从 −0.421142578125 变成 +0.72998046875。这是第一层 `q_proj` 中一组输入对输出的贡献，尚未加偏置。[完整首层实验](layer.zh-CN.md)把同一通道放在真实词嵌入和全部 3,584 个输入分量上验证。

## 一个系数怎样翻转符号

[Qwen2.5-7B-Instruct-AWQ 的固定配置](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ/blob/b25037543e9394b818fdfca67ab2a00ecc7dd641/config.json)使用带零点的 4 位 AWQ GEMM，每 128 个输入一组。版本为 `b25037543e9394b818fdfca67ab2a00ecc7dd641`，采用 [Apache 2.0 许可](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ/blob/b25037543e9394b818fdfca67ab2a00ecc7dd641/LICENSE)。Lean 核对了两个分片中 731 个张量的索引和数据区布局。三次权重请求都位于第一个分片 `model-00001-of-00002.safetensors` 的 `model.layers.0.self_attn.q_proj`。

| 字段 | 存储形状 | 选取行，右端不含 | HTTP Range，含两端 |
|---|---|---|---|
| `qweight` | I32 [3584,448] | [128,256) | `bytes=110335808-110565183` |
| `qzeros` | I32 [28,448] | [1,2) | `bytes=116530752-116532543` |
| `scales` | F16 [28,3584] | [1,2) | `bytes=3911907136-3911914303` |

权重合计 238,336 字节，元数据 145,871 字节，响应体共 **384,207 字节**，不含协议开销及重试。保存的 `capture.json` 共 513,228 字节，包含原始元数据、对象长度和权重区间。在线、离线两条路径均核对 SHA-256 值 `10fd14e2fd8bbcb29824c3e09fafcbe55239ae2c1213213297a2ce6fe0544529`。

以零为起点编号。绝对误差最大的系数位于输入 205、输出 509，对应输入组 1、I32 字 63、逻辑通道 5。按[实际 AWQ 解码顺序](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/model_executor/layers/quantization/awq_triton.py#L53-L101)，从低到高的 8 个半字节存放通道 `[0,2,4,6,1,3,5,7]`。反置换 `[0,4,1,5,2,6,3,7]` 将逻辑通道 5 映射到物理位置 6。

| 字段 | 分片内文件偏移 | 小端字节 |
|---|---:|---|
| `qweight[205,63]` | 110,474,044 | `3e 0f ff 00` |
| `qzeros[1,63]` | 116,531,004 | `86 a5 55 aa` |
| `scales[1,509]` | 3,911,908,154 | `30 27` |

两个图使用相同的比例因子 0.028076171875。正确读取的编码差是 0 − 10，错误读取的编码差是 15 − 5。

| 位置 | CPU 输出 | binary32 位模式 |
|---|---:|---|
| 正确位置 6 | −0.28076171875 | `0xbe8fc000` |
| 顺序位置 5 | +0.28076171875 | `0x3e8fc000` |

[ONNX Runtime 1.24.4 的 MatMulNBits](https://github.com/microsoft/onnxruntime/blob/v1.24.4/docs/ContribOperators.md#com.microsoft.matmulnbits) 沿输入轴打包，同一输出的第 `2i` 和 `2i+1` 个输入分别占 `B[j,0,i]` 的低、高半字节。单组零点使用低半字节，本工具要求高半字节为零。

## 检查自己的导出文件

输入可用 `--index` 指向 Hugging Face 索引，也可用 `--file` 指向单文件。根据前缀选取 `qweight`、`qzeros`、`scales`，三者可以位于不同分片。`--group` 从零开始。文件需要在检查期间保持不变，使用者需要确认源模型采用相同的 AWQ GEMM 排列方式。

```sh
python3 examples/awq_group.py --index ./model.safetensors.index.json \
  --layer model.layers.0.self_attn.q_proj --group 1 --output local-awq
python3 examples/awq_group.py --from-capture awq-run/capture.json \
  --candidate awq-run/correct.onnx
python3 examples/awq_group.py --from-capture awq-run/capture.json \
  --candidate awq-run/naive.onnx
```

`--candidate` 只读取待测图中的三个参数缓冲区，**不会执行用户提供的图**。CPU 探针使用本地重建的两个图。最后一条命令应以状态 1 失败，并指出 `B` 的第 64 号字节发生变化。其低半字节对应全局输入 128、输出 1，期望 7，实为 5。逐字节比较还可以抓住权重和零点同时偏移、相减后恰巧相同的错误。

候选文件限 1,000,000 字节，只接受一个四输入的 `com.microsoft::MatMulNBits` v1 节点。`K=128`，`N` 与源一致，4 位，块大小 128，精度级别可省略或为 0、1。参数必须是图内唯一且无歧义的稠密 `raw_data`，形状如下表。若需检查多节点图中的整个矩阵，请使用[完整矩阵检查](layer.zh-CN.md#检查完整矩阵)。

## 复核文件与证明范围

`awq-check [--] observations.safetensors` 接受不超过 5,000,000 字节、头部不超过 64,000 字节的文件。令 `N=8P`，`1 ≤ P ≤ 448`。记录必须有 13 个张量。

| 字段 | 类型与形状 |
|---|---|
| `raw.qweight`、`raw.qzeros`、`raw.scales` | I32 [128,P]、I32 [1,P]、F16 [1,N] |
| `{correct,naive}.B` | U8 [N,1,64] |
| `{correct,naive}.zeros` | U8 [N,1] |
| `{correct,naive}.scales` | F32 [N,1] |
| `{correct,naive}.basis` | F32 [128,N] |
| `{correct,naive}.ones` | F32 [1,N] |

成功时退出码为 0，表示两个图分别符合各自的解释，控制组仍然可能有大量差异。`naive_mismatches` 给出两个图对单位向量的输出按位不同的数量。读取失败或记录不一致返回 1，参数错误返回 2。

- [基础定理](../SafeTensors/AWQ.lean)覆盖带符号 I32 右移、打包与解包往返、正的正规 F16 比例因子精确扩展至 F32，以及任意整数缩放输入的精确内积保持。[位级判据](../SafeTensors/AWQBits.lean)用 2⁻¹⁴⁹ 为单位，同时要求零使用正零。
- [整组检查定理](../SafeTensors/AWQGroup.lean)给出接受时所有参数、单位向量输出、全 1 输出满足的性质。实际整组由编译后的 Lean 检查。另取 128×8 个系数作为[内核复核样本](../examples/AwqTile.lean)，包含[物理位置](../SafeTensors/AWQLayout.lean)、599 个差异的精确计数和符号翻转反例。连同完整分片索引，共复核 21 个证明入口，Nanoda 检查了含依赖的 5,423 个声明。
- [遗漏置换的充要条件](../SafeTensors/AWQOrder.lean)说明哪些测试会漏报。令 `c[j]` 为通道 `j` 的权重编码减去零点。所有通道都保持不变，当且仅当 `c[1]=c[2]=c[4]` 且 `c[3]=c[6]=c[5]`。只有通道 0 和 7 对所有输入字都正确。每个字中受影响的编码数只能是 0 或 2 至 6 个，因此全组差异比例至多为 75%。只抽查每个字的第一列和最后一列，一定无法发现这一类错误。

证明从解析后的描述符、数值字段和记录的位模式出发。实际文件读取、ONNX 解析、Python 提取、原生编译以及记录是否来自指定运行，仍属于外部假设。精确线性映射的结论不规定浮点累加顺序。固定摘要用于发现记录漂移，无法证明发布者身份。输出目录包括原始权重、重排权重和含数据字面量的 Lean 源文件，应按相应模型的许可和访问要求保存。
