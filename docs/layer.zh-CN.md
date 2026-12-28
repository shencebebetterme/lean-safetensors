# 一个打包错误怎样改变 Qwen 的首层注意力

[English](layer.md) · [完整生成](generation.zh-CN.md) · [实测报告](qwen-layer.json) · [Transformers 交叉验证](qwen-transformers.json) · [检查完整矩阵](#检查完整矩阵) · [仅需 384 KB 的单组实验](awq.zh-CN.md)

用真实的 `Lean verifies AI.` 四个词元运行 Qwen2.5-7B-Instruct-AWQ 的第 0 层。两份 ONNX 图都加载成功并在 CPU 上完成计算。控制组只替换查询投影 `q_proj` 的权重与零点缓冲区，故意把 [AWQ 半字节的物理位置](awq.zh-CN.md#一个系数怎样翻转符号)当成逻辑通道。**首词元的第 509 号查询分量从 +20.922 变成 −19.770。** 这是人为注入的转换错误，实验未显示模型、文件格式或运行时本身存在缺陷。

![在编号 4 的注意力头中，末尾句点对自身的注意力从 2.26% 变为 84.51%。首个词元的最终隐藏向量保持完全相同。](qwen-layer.svg)

**只检查第一个词元的层输出就会漏报。** 因果掩码让第一个位置只能访问自己。无论查询怎样变化，唯一可见位置的概率始终是 1。虽然查询已经出现符号翻转，这个词元的 3,584 个最终隐藏分量仍逐位相同。后三个位置的 10,752 个分量全部改变。相对于正确输出，四个位置合计的 L2 相对差为 **20.97%**。注意力概率差异最大的坐标为头 4、查询 3、键 3，编号均从零开始。两次运行的输入归一化结果、键和值逐位一致。

## 重现首层推理

安装 [Elan](https://github.com/leanprover/elan)，使用支持 CPU 运行时的 Python 3.11 至 3.13。实测使用 x86-64 Linux、Python 3.13.2、ONNX 1.20.1 和 ONNX Runtime 1.24.4。请为图、数值对照和证明复核预留数 GiB 可用内存。每次指定新的输出目录。

```sh
lake build
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install --only-binary=:all: -r tests/requirements.txt
python3 examples/awq_layer.py qwen7b --output awq-layer

# 以下步骤复用已有记录，不再请求 Hub。
python3 examples/awq_layer.py --from-capture awq-layer/capture --output layer-offline
.lake/build/bin/awq-check --matrix awq-layer/q_proj.safetensors
python3 examples/awq.py --from-capture awq-layer/capture/capture.json --output awq-run
python3 scripts/awq_chart.py awq-layer/audit.json > attention.svg
```

同一台主机上联网和离线运行生成的图、观测值、证明文件逐字节相同。不同 CPU 或数值库可能产生略有差异的浮点输出。仓库只保留[数值报告](qwen-layer.json)、[交叉验证报告](qwen-transformers.json)和图表。只复现图表可运行 `python3 scripts/awq_chart.py docs/qwen-layer.json > attention.svg`。

**数据和许可。** 这是需要主动运行的实权重实验。脚本通过 HTTPS 下载 [Qwen2.5-7B-Instruct-AWQ 的固定版本](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ/tree/b25037543e9394b818fdfca67ab2a00ecc7dd641)，该版本采用 [Apache 2.0 许可](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ/blob/b25037543e9394b818fdfca67ab2a00ecc7dd641/LICENSE)。联网结果目录约为 256 MiB，还需额外临时及离线重放空间。`capture/`、`layer.onnx`、`q_proj.safetensors`、`states.safetensors` 和生成的 Lean 源文件含有原始权重、重排权重或激活值。请按模型许可和本地访问要求保管。常规 `safetensors-check` 头部检查以及 CI 都不下载模型参数。

## 回归测试怎样发现问题

```sh
python3 examples/awq_layer.py --from-capture awq-layer/capture --prefixes
```

可选的[前缀实验](qwen-prefixes.json)用同一份记录，为长度 1、2、3、4 的文本分别构建并执行两个 ONNX 图，覆盖 CPU 上单词元的执行路径。该命令不下载模型，只报告实测差异。下表按词元统计两种转换输出的 F32 位模式不同的分量数。

| 输入前缀 | 每个词元的查询差异数 | 每个词元的最终隐藏分量差异数 |
|---|---|---|
| `Lean` | 2,688 | **0** |
| `Lean verifies` | 2,688 · 2,688 | 0 · **3,584** |
| `Lean verifies AI` | 2,688 · 2,688 · 2,688 | 0 · 3,584 · 3,584 |
| `Lean verifies AI.` | 2,688 · 2,688 · 2,688 · 2,688 | 0 · 3,584 · 3,584 · 3,584 |

这个案例只需两个词元就能在层输出发现问题。控制组首词元的 509 号查询分量在单词元图中为 −19.7704868，四词元图中为 −19.7704716，两者有微小差异。下文的具体查询证书对应四词元运行。

查询输出有 448 个八通道字。[`dense_fixed` 和 `dense_limit`](../SafeTensors/AWQOrder.lean)证明，对这种置换错误，任意输入组数、任意整数缩放的激活向量，在偏置保持不变时，精确查询投影最多有 **448 × 6 = 2,688** 个分量发生变化。四次实测的每个位置都达到这个数量。该上界针对精确查询计算。注意力和后续稠密投影能将变化传播到全部输出坐标。

## 读取了哪些数据

[采集脚本](../examples/qwen_data.py)固定版本号、各文件长度和 SHA-256 摘要。在线和离线两种方式都检查了两个分片全部 731 个张量的归属。脚本使用原始 `tokenizer.json`，不套聊天模板，也不添加特殊词元。四个词元 ID 为 `[48762, 87856, 15235, 13]`，能解码回原文。根据头部校验读取区间后，长区间按每次最多 8 MiB 请求。单组实验直接复用其中的字节。

| 响应内容 | 字节数 | 第一个分片内的文件区间，右端不含 |
|---|---:|---|
| 配置、索引、两份头部及前缀 | 145,871 | |
| 分词器 | 7,031,645 | 独立的 JSON 对象 |
| 首层 14 个 I32 张量 | 117,433,344 | [70464, 117503808) |
| 首层 12 个 F16 张量 | 3,664,896 | [3908465472, 3912130368) |
| 4 行 F16 词嵌入 | 28,672 | 每行 7,168 字节 |
| **合计** | **128,304,428** | 不计 HTTP 头和重试 |

按文本顺序，四行嵌入的起始偏移为 3,167,996,736、3,448,222,528、2,927,675,200 和 2,818,563,904。实际拉取张量数据 121,126,912 字节，约占整个 5,570,747,392 字节数据区的 2.17%。程序不会运行模型仓库提供的 Python 代码。

## 运行路径和规模

[图构造代码](../examples/qwen_ort.py)把 F16 词嵌入扩展到 F32，依次执行 RMSNorm、带偏置的 Q/K/V、分半旋转的 RoPE、因果分组查询注意力、输出投影与残差、第二个 RMSNorm、SiLU 门控 MLP 与残差。查询头 28 个，键值头 4 个，每头维数 128。七个投影均使用 [MatMulNBits v1](https://github.com/microsoft/onnxruntime/blob/v1.24.4/docs/ContribOperators.md#com.microsoft.matmulnbits)，权重 4 位，块大小 128，显式零点，比例因子为 F32。[固定配置](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ/blob/b25037543e9394b818fdfca67ab2a00ecc7dd641/config.json)决定源量化方式和网络结构。这里采用 F32 激活、无缓存。实验不涵盖默认 F16 推理、其他层、生成文本、任务质量和 GPU 执行。

| 去掉 `model.layers.0.` 后的前缀 | 输入 × 输出 | 打包节点输出名 | 系数个数 |
|---|---|---|---:|
| `self_attn.q_proj` | 3584 × 3584 | `q_linear` | 12,845,056 |
| `self_attn.k_proj` | 3584 × 512 | `k_linear` | 1,835,008 |
| `self_attn.v_proj` | 3584 × 512 | `v_linear` | 1,835,008 |
| `self_attn.o_proj` | 3584 × 3584 | `o` | 12,845,056 |
| `mlp.gate_proj` | 3584 × 18944 | `gate` | 67,895,296 |
| `mlp.up_proj` | 3584 × 18944 | `up` | 67,895,296 |
| `mlp.down_proj` | 18944 × 3584 | `down` | 67,895,296 |
| **合计** | | | **233,046,016** |

两个图都通过了 ONNX 结构检查。原生 Lean 在执行前已经拒绝控制组，首个错误为 `B mismatch at inputs 0 and 1, output 1`。实验继续运行该图以观察数值影响。

## 证明得到了哪些结论

**整个矩阵的重排。** [原生 Lean](../AwqCheck.lean)逐一检查从已序列化图中提取的参数与原始权重，七个正确矩阵共 233,046,016 个系数通过检查。[`Field.digit_spec`、`Matrix.conversion`、`Matrix.zero_pair`](../SafeTensors/AWQMatrix.lean)证明只要检查通过，重排就符合 AWQ 字的数学解释，零点的高、低半字节均受约束。`Matrix.projection` 证明任意整数缩放激活向量的分组精确内积保持不变。所有有限 F32 数都能统一用 2⁻¹⁴⁹ 作单位。

**一个真实查询输出。** 第一个词元经 RMSNorm 后实际得到 3,584 个分量。[生成器](../examples/qwen_cert.py)提取这些位模式，以及第 509 号输出的原始权重字、零点、比例因子、两图重排结果和实际 CPU 输出。该通道包含[单个权重翻转反例](awq.zh-CN.md)。[`Probe.preserved`](../SafeTensors/AWQActivation.lean)分别在正确和错误两种解释下证明源内积与重排内积一致。`Probe.shared_zeros` 还证明相邻两组记录的是同一个零点字节，两个半字节均与源数据一致。用 2⁻²⁹⁸ 作单位对全部 28 组与偏置执行精确整数求和。`MeasuredQuery.error_bound` 证明两份实际输出分别与对应的精确结果相差小于 10⁻⁴。`MeasuredQuery.flip` 证明正确转换的两个数都大于 20，控制组的两个数都小于 −19。

| 词元 0、查询分量 509，在 RoPE 之前 | 正确 AWQ | 顺序读取 |
|---|---:|---:|
| 精确结果，显示时转为 F64 | +20.9219677935 | −19.7704879511 |
| CPU 实际输出 | +20.9219703674 | −19.7704715729 |
| 绝对误差 | 0.0000025740 | 0.0000163783 |

**文件位置。** 生成的 `Checkpoint.lean`、`LayerLayout.lean` 和 `MeasuredQuery.lean` 覆盖完整索引和布局、26 个首层张量与四行嵌入的字节归属、两段权重的连续覆盖和查询列各项的文件地址。Lean 复核 46 个证明入口，Nanoda 复核包含依赖的 5,058 个声明。具体神经网络输出的内核复核覆盖上述一个完整查询分量。七个完整矩阵用编译后的检查器实测。

**结论边界。** 证明始于已解码的描述符和记录的位模式。HTTP 数据怎样对应到这些记录仍依赖摘要、解析器、字节选择、序列化和原生执行。观测是否来自指定的 ORT 运行也属于外部假设。精确求和定理不规定浮点内核的累加次序。其余首层数值结论来自实验。摘要与证明都不能鉴别发布者身份。

## 独立数值对照

[NumPy 双精度实现](../examples/qwen_reference.py)使用带符号移位解码、复数旋转，按每个头的可见前缀计算注意力。两次运行各比较十个中间和最终数组。[独立 Transformers 验证](../examples/qwen_transformers.py)把解码后的参数严格加载进官方 [Qwen2DecoderLayer](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen2/modeling_qwen2.py#L47-L326)，各比较八个数组。每项均要求最大绝对差不超过 0.001 且 L2 相对差不超过 0.0002。

| 最终隐藏向量的对照 | 最大绝对差 | L2 相对差 |
|---|---:|---:|
| 正确图与 NumPy | 1.282 × 10⁻⁵ | 4.285 × 10⁻⁶ |
| 控制图与注入同样错误的 NumPy | 3.097 × 10⁻⁵ | 6.485 × 10⁻⁶ |
| 正确图与 Transformers | 1.526 × 10⁻⁵ | 5.032 × 10⁻⁶ |
| 控制图与注入同样错误的 Transformers | 3.457 × 10⁻⁵ | 6.766 × 10⁻⁶ |

NumPy 对照默认运行。额外的 Linux CPU Transformers 验证需要独立环境，以兼容其分词器与 Hub 依赖。PyTorch 安装包较大。脚本复用本地数据，不再下载模型。

```sh
python3 -m venv .reference
.reference/bin/python -m pip install --only-binary=:all: \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  'torch==2.9.1+cpu' 'transformers==4.51.3' 'tokenizers==0.21.4' \
  'safetensors==0.8.0' 'numpy==2.3.5'
.reference/bin/python examples/qwen_transformers.py \
  --from-capture awq-layer/capture --states awq-layer/states.safetensors
```

## 检查完整矩阵

指定一个源权重前缀和 ONNX 节点的输出张量名，即可检查三个参数缓冲区，也适用于其他转换器产生的图。

```sh
python3 examples/awq_matrix.py --from-capture awq-layer/capture \
  --layer model.layers.0.self_attn.q_proj \
  --candidate awq-layer/layer.onnx --node-output q_linear \
  --witness checked-query.safetensors
.lake/build/bin/awq-check --matrix checked-query.safetensors

python3 examples/awq_matrix.py --index ./model.safetensors.index.json \
  --layer model.layers.0.self_attn.q_proj \
  --candidate ./export.onnx --node-output q_linear
```

单个本地权重文件可用 `--file`。三个张量名无前缀时省略 `--layer`。若只有一个顶层 MatMulNBits 节点，可省略 `--node-output`。工具输出来源区间、各段摘要、图摘要、选定的节点输出名与原生检查结果。内容不相符时返回 1。该命令不运行候选图。检查范围是选中节点的三个图内参数，不保证图中数据连接、其余算子、输入、偏置与图本身的可执行性。

令 `K=128G`、`N=8P`。`awq-check --matrix` 的核验文件包含六个字段。

| 源字段 | 类型和形状 | 目标字段 | 类型和形状 |
|---|---|---|---|
| `raw.qweight` | I32 [K,P] | `B` | U8 [N,G,64] |
| `raw.qzeros` | I32 [G,P] | `zeros` | U8 [N,G/2] |
| `raw.scales` | F16 [G,N] | `scales` | F32 [N,G] |

工具限定 AWQ GEMM 顺序、无符号 4 位权重和零点、正的有限 F16 比例因子。[比例扩展证明](../SafeTensors/AWQScale.lean)覆盖 1,023 个正次正规数与 30,720 个正正规数。尾数位为 f 的 F16 次正规数代表 f × 2⁻²⁴，扩展后的 F32 必须是位模式完全相同的正规数，不能清零。独立的单组检查仍限定正正规数。输入组数为 2 至 148 的偶数，输出字数为 1 至 2,368，核验文件上限 75,000,000 字节，头部上限 64,000 字节。适配器会预留完整的头部额度。ONNX 文件上限 150,000,000 字节。只支持四输入 `com.microsoft::MatMulNBits` v1，块大小 128，4 位，精度级别省略或为 0、1。三个参数必须按表中形状作为无歧义的内嵌稠密 `raw_data` 提供，拒绝外部参数与可由输入覆盖的参数。形状不能单独确定源格式，使用者仍需确认模型版本和节点对应关系，并在检查期间保持文件不变。

### 即使形状相同也能定位错误绑定

把 `--node-output q_linear` 换成 `--node-output o`，会把查询投影的源参数与输出投影的参数进行比较。两者都是 3584 × 3584。以下命令应返回状态 1。

```sh
python3 examples/awq_matrix.py --from-capture awq-layer/capture \
  --layer model.layers.0.self_attn.q_proj \
  --candidate awq-layer/layer.onnx --node-output o
```

原生检查器报告 `B mismatch at inputs 0 and 1, output 0`。附带的 `first_difference` 指出 `B` 的第 0 号字节不一致，低半字节期望 7、实为 10，与之对应的 `qweight` 字节位于第一个分片的文件偏移 **110,106,432**。因此无需运行候选图，就能追溯源参数和导出结果。

原生检查器拒绝后，Python 按 `B`、`zeros`、`scales` 的顺序寻找一处差异。原生检查按输入组扫描，可能先报告另一处错误。`source_nibble` 和 `target_nibble` 使用 0 表示低半字节、1 表示高半字节。比例因子的差异会指向源文件中相应 F16 值的两个字节。若源比例因子无效，无法生成参考转换，工具只报告原生错误。定位信息是证明以外的辅助诊断。
