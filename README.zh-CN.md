# Lean Safetensors · Safetensors 模型权重

下载权重前先检查 Safetensors 文件头。加载后可核对参数共享，也可追踪权重转换后最先改变的词元。

[English](README.md) · [共享权重](docs/ties.zh-CN.md) · [头部检查](#读取权重前核对文件布局) · [LeanFactory](https://github.com/shencebebetterme/LeanFactory/blob/main/README.zh-CN.md)

> **两个 PyTorch 模型按名称读出的 16 个初值完全相同，损失都是 74。其中一个模型却对每个权重执行了两次衰减。**

恢复训练前，先检查词嵌入层和输出头是否仍指向同一个 `Parameter`。本例中，两个模型都通过了 `safetensors.torch.load_model` 的 `strict=True` 检查，但一个优化器看到了指向同一块存储的两个参数对象。

## 严格加载成功，一步 SGD 后八个权重全部不同

在仓库根目录离线复验两份 CPU 记录。两份 JSON 都内嵌了同一个 168 字节的检查点，[检查器](scripts/ties.py)只需 Lean 4.35.0 和 Python 3.11+ 标准库。

```sh
lake build SafeTensors.Ties
out=$(mktemp -d)
python3 -S scripts/ties.py examples/ties/tied.json \
  --write "$out/Tied.lean"
python3 -S scripts/ties.py examples/ties/tied.json \
  --verify "$out/Tied.lean"

# 反例，预期退出码 1
python3 -S scripts/ties.py examples/ties/split.json \
  --write "$out/Split.lean"
```

| CPU 记录 | 加载前后参数对象数 | 按名称比较的梯度差异 | SGD 后不同的存储位置 | 退出码 |
|---|---:|---:|---:|---:|
| [同一个参数对象](examples/ties/tied.json) | 1 → 1 | 0 / 16 | 0 / 8 | `0` |
| [两个对象共享存储](examples/ties/split.json) | 1 → 2 | 14 / 16 | **8 / 8** | `1` |

最后一条命令写出拒绝证书。`observed: true` 表示两次执行记录各自自洽。诊断 `parameter_identity` 指出参数绑定发生变化，`update_differences` 为 8。退出码 `2` 表示输入、文件或复验错误。

[对照模型](scripts/capture_ties.py)有意把同一块存储包装成新参数。SGD 以 1/8 的学习率和 1/16 的权重衰减系数访问每个位置两次。若设计要求权重绑定，在构建优化器前设置 `lm_head.weight = embedding.weight`，再确认优化器只列出该对象一次。

[Lean](SafeTensors/Ties.lean) 检查文件，分别重算两次执行的线性损失、梯度和 SGD 更新。若输出头偏移与参数共享关系也一致，在相同的确定性梯度计算与逐元素更新规则下，任意步数后两个模型对应的视图仍一致。双视图模型采用精确算术，信任采集的对象与存储标识、张量值和优化器顺序。

[五份案例及复采方法](docs/ties.zh-CN.md)还包含一例行视图偏移错误，连实测梯度和一步 SGD 结果都未暴露它。重新采集才需要 PyTorch 和 Safetensors。

## 其他权重检查

三个原生检查器均用 Lean 和标准库实现，运行 `lake build` 即可全部构建。

| 任务 | 工具 | 指南 |
|---|---|---|
| 核验头部，规划最小读取区间 | `safetensors-check` | [命令行接口](docs/cli.md) · [验证范围](docs/validation.md) |
| 从 BF16 权重追溯到 INT8 原图及重排图 | `bf16-check` | [BF16 → INT8](docs/int8.zh-CN.md) |
| 对照 AWQ 权重与 ONNX Runtime 打包参数，核验得分记录中的词元选择 | `awq-check` | [转换验证](docs/awq.zh-CN.md) · [首层实验](docs/layer.zh-CN.md) · [完整生成](docs/generation.zh-CN.md) |

[复验命令与证明](https://github.com/shencebebetterme/LeanFactory/blob/main/PROJECTS.md#lean-safetensors)

## 读取权重前核对文件布局

在模型入库、下载完成或推理启动前，先检查权重文件的物理布局。程序读取长度前缀和 JSON 头部，结合文件大小检查张量是否互相重叠、是否有空洞、形状与字节数是否一致。指定张量名，还可以直接得到 HTTP Range 请求所需的字节区间。

在 [Qwen2.5-7B-Instruct 实验](docs/shards.md)中，4 个文件总计约 15.23 GB。利用已知的文件长度，加上 **66,616 字节**的索引、长度前缀和头部，检查器核对了 339 个权重的归属及数据区总大小。程序直接检查头部和原始索引。网络响应提供远端文件长度，实验没有下载模型参数。

首次联网时可运行 `python3 examples/hub.py qwen7b --save-headers qwen.headers.json`。之后用 `python3 examples/hub.py qwen7b --from-headers qwen.headers.json --tensor model.embed_tokens.weight --rows 42 1` 离线重做完整检查，并计算一行的请求区间。[记录格式和校验值](docs/hub.md#check-once-online-and-replay-offline)可用于核对实验版本。模型参数值及服务器报告的文件长度仍需通过其他渠道确认。

**模型发布时可以保留一份可复核的布局证书。** 构建后，运行 `python3 examples/certify.py --index /models/run/model.safetensors.index.json --output checked-release` 检查自己的分片模型。对上述记录运行 `python3 examples/certify.py --from-headers qwen.headers.json --output checked-qwen`，还会证明 152,064 个嵌入矩阵行各自的最小读取区间和逐字节归属。证书由 Lean 与 Nanoda 独立复核，以解码后的描述符为起点。[证明范围和重放步骤](docs/certificates.md)说明了哪些信息仍需外部确认。

索引可以是符号链接。检查器和证书生成器均在**传入索引路径所在的目录**查找分片。例如，`release/index.json` 指向 `../shared/index.json` 时，分片仍须位于 `release/`，且分片本身必须是普通文件。证书保留张量名的 Unicode 原始拼写，Lean 会逐字核对，外观相似的字符可能对应不同张量。

[四个分片的元数据读取量](docs/qwen-shards.svg)

## 一个舍入比特改变了首词元

[Qwen2.5-0.5B-Instruct](docs/int8.zh-CN.md) 的 **494,032,768 个源参数全部复现对应导出表示**。直接用精确比例替代两步 F32 舍入，会改变 130 个投影字节。选取其中一处从 −63 改为 −64，189,696 个中间激活码仅一个变化，首词元随之改变。把这个激活码改回去，预填充全部得分和 KV 缓存摘要随之恢复。

执行 `lake build` 和 `python3 -S examples/qwen_int8_excerpt.py --json` 即可[离线核对公开记录](docs/int8.zh-CN.md#如何复现)。完整实验按两种布局检查 168 个真实矩阵，并以 15,193,600 个实测分数为前提复核严格胜者。[OpenVINO 记录复核](docs/qwen-compiler.json)独立定位全部已报告的编译差异，均在半峰位置。

[用两份原始记录复验 INT8 证书](docs/int8.zh-CN.md#复验已保存的证书)。
[计数证明](SafeTensors/BF16Policies.lean)根据半峰出现次数及各舍入策略的精度条件，
推导出三种策略改变的有符号字节数。原始输入中任意一个字节改变后，旧证书即失效。

[从两整行 Qwen 原始字节证明差异数](docs/int8.zh-CN.md#从整行字节证明差异数)。
运行 `python3 -S examples/qwen_int8_block.py --json` 可核验第 21 层的 896 个源权重
及 ONNX 对应列。内核证明精确比例、F64 除法和 F32 倒数乘法分别改变 3、0、3 个字节，
第 0 层另一整行对应为 0、1、0。每行的峰值、半峰频次与精度条件均由行内字节核验。

[故障样例](examples/qwen-bad-activation.json)仅将下投影的第一个输入改为零，保留原先的 INT8 编码。
运行 `python3 -S examples/qwen_int8_excerpt.py --json --decode examples/qwen-bad-activation.json`，
Lean 内核会否定该编码，命令以退出码 1 报告 `activation_mismatch (before)`。

## 转换时少做一次置换，列车出发时间变了

用 [Qwen2.5-7B-Instruct-AWQ 的完整 28 层模型](docs/generation.zh-CN.md)在 CPU 上做贪心生成。对照组仅在第 0 层查询投影漏掉通道置换。两组模型在三条冒烟测试上的回答逐字相同，其中包括法国首都问题。第四条要求把列车时刻翻译成法语，错误图仍用英语回答，还把 **7:30 写成了 7:31**。

[对照两次翻译的输出](docs/qwen-generation.svg)

Lean 原生检查器逐项核对 ONNX Runtime 全部 196 个 `MatMulNBits` 投影中的 **6,525,288,448 个系数**，并在推理前拒绝错误转换。[投影证明](SafeTensors/AWQBitMatrix.lean)还可以给出单个字节发生变化后，转换矩阵与原始 AWQ 矩阵每一列的内积差。[另一组实验](docs/generation.zh-CN.md)只改变最后一层打包权重的一个比特，影响一个系数，回答的第一个词也随之改变。

[对照一位权重变化前后的首词](docs/qwen-bits.svg)

ONNX Runtime 与独立的 Transformers 参考实现对照 29 条生成轨迹，共 **413 次选择**，每一步的严格第一名都相同。21 条到达结束符，8 条达到长度上限。Lean 和 Nanoda 以记录的 **125,604,864 个得分**为输入，复核每一步的胜出词元。构图、执行和记录仍需外部确认。故障均为人为注入，样例经过筛选，仅用于验证导出流程，无法估计日常问答质量。

**无需下载模型即可复核公开证据。** 安装 [Elan](https://github.com/leanprover/elan) 后，在项目目录执行以下命令，只需 Lean 工具链、仓库文件和 Python 标准库。

```sh
lake build
python3 -S examples/qwen_excerpt.py
```

[离线复核](docs/generation.zh-CN.md#离线复核公开记录)比较 22 组原图与对照图的词元序列，为首次分叉的两候选核验 96 个公开 F32 分数，并在明确前提下证明两个单比特矩阵增量公式。两个单比特案例的[八个实测分差](docs/generation.zh-CN.md#计入-rmsnorm-后的得分差)与基于 ORT 实测隐藏值的理想归一化分差相差均小于 0.0001。全词表的核验需要后面的完整实验。

[完整复现](docs/generation.zh-CN.md#在-cpu-上复现)需下载固定版本的 5.58 GB 权重。也可以直接阅读[生成记录](docs/qwen-generation.json)，或[本地检查自己的得分轨迹](docs/cli.md#check-two-greedy-score-traces)。下面的两个实验只需读取部分模型。

## 两个图都能运行，查询分量却翻转了符号

在 [Qwen2.5-7B-Instruct-AWQ 完整首层实验](docs/layer.zh-CN.md)中，我们故意在转换查询投影时漏掉一次通道置换。两个图都能加载和运行。输入 `Lean verifies AI.` 后，第一个词元的 509 号查询分量从 **+20.922 变成 −19.770**。[只输入一个词元](docs/layer.zh-CN.md#回归测试怎样发现问题)时，2,688 个查询分量发生变化，最终隐藏向量却**没有一位变化**。输入两个词元时，第二个词元的 3,584 个隐藏分量全部发生变化。

[对照两种打包顺序的注意力分布](docs/qwen-layer.svg)

实验使用真实词嵌入、RMSNorm、旋转位置编码、分组查询注意力与 MLP。原生 Lean 逐项核对七个投影的 **233,046,016 个系数**，并在推理前拒绝了错误的转换。对一个实测查询分量，Lean 与 Nanoda 另行复核了包含 3,584 个乘积和偏置的符号翻转证书。两个 CPU 观测值分别与各自的精确结果相差小于 10⁻⁴。其余运算使用 [NumPy](docs/qwen-layer.json) 和 [Transformers 的 Qwen2DecoderLayer](docs/qwen-transformers.json) 做数值对照。

使用 [Elan](https://github.com/leanprover/elan) 和 Python 3.11 至 3.13，可选[小规模单组实验](docs/awq.zh-CN.md)或[完整首层实验](docs/layer.zh-CN.md)。两者会下载真实的 [Apache 2.0 许可模型权重](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ/blob/b25037543e9394b818fdfca67ab2a00ecc7dd641/LICENSE)，输出目录包含原始和重排后的权重。[一分钟演示](#一分钟演示)仅用本地合成文件。

```sh
lake build
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install --only-binary=:all: -r tests/requirements.txt

# 384,207 字节响应体，覆盖 128 × 3,584 个系数。
python3 examples/awq.py qwen7b --output awq-run
.lake/build/bin/awq-check awq-run/observations.safetensors

# 128,304,428 字节响应体，覆盖 4 行真实词嵌入和首层全部 26 个张量。
python3 examples/awq_layer.py qwen7b --output awq-layer
.lake/build/bin/awq-check --matrix awq-layer/q_proj.safetensors
```

已有模型导出流程时，可以选取本地单文件或分片模型中的[完整矩阵](docs/layer.zh-CN.md#检查完整矩阵)或[单组输入](docs/awq.zh-CN.md#检查自己的导出文件)，核对 ONNX 图内的参数，无需执行候选图。首层实验使用 CPU 和 F32 激活，结论不涵盖完整语言模型的生成质量或吞吐量。


## 一分钟演示

安装 [Elan](https://github.com/leanprover/elan) 后运行以下命令。Lean 版本固定为 4.35.0，没有第三方 Lake 依赖。示例只需要 Python 标准库。

```sh
lake build
python3 examples/demo.py --output sample
check=.lake/build/bin/safetensors-check
"$check" --list sample/valid.safetensors
"$check" --json --tensor weight sample/valid.safetensors
"$check" --tensor packed --rows 1 1 sample/packed.safetensors
"$check" --byte 81 sample/packed.safetensors
"$check" --index --tensor weight sample/model.safetensors.index.json
"$check" --remote-size 68719476832 sample/remote.header
```

- 存储系统报告某个字节偏移时，`--byte` 可以反查对应张量及多维坐标。示例中绝对偏移 81 对应 F6 张量的两个元素，前 4 位属于 `[0,1]`，后 4 位属于 `[1,0]`。[反向定位定理](SafeTensors/Locate.lean) 证明查询所得坐标可以重建原始位偏移。
- 正常文件中，`weight` 的相对区间为 `[4,16)`，绝对区间为 `[220,232)`，对应 `Range: bytes=220-231`。空张量无需发出请求。
- 模拟远端文件只提供 **96 字节**的长度前缀和头部，以及同一对象的总长度。程序据此核验 64 GiB 数据区的布局。
- 两个合法分片也可能配上过期索引。`sample/misplaced.index.json` 把 `bias` 指向了第二个文件，检查器会报告实际所在的第一个文件。
- 截断样本应有 16 字节的数据区，实有 15 字节。重叠样本中 `weight` 从偏移 3 开始，上一个张量在偏移 4 结束。二者都会返回退出码 `1`。

## 定位一行词嵌入

Qwen2.5-7B-Instruct 的 `model.embed_tokens.weight` 是形状为 `[152064, 3584]` 的 BF16 矩阵，共 1,089,994,752 字节。访问 Hugging Face 时，可以运行以下命令定位下标为 42 的一行。

```sh
python3 examples/hub.py qwen7b --tensor model.embed_tokens.weight --rows 42 1
```

脚本把原始索引、四份头部及远端长度交给 Lean。核对全部张量后，`selected.rows.http_range` 给出第一个分片内的 **`bytes=310432-317599`**，恰好覆盖该行 3,584 个元素所需的 7,168 字节。脚本只输出读取计划，实验没有请求这段权重数据。完整张量的范围保留在外层 `selected.http_range`。

`--tensor 名称 --rows 起始行 行数` 从 0 开始计数，沿第 0 轴选取连续的整行。本地文件、分片索引和头部快照都支持这一用法。起始行与行数之和不得超过第一维，越界和标量查询均会失败。行数为 0 时允许从末尾开始。零行或任一维为 0 时，`rows.http_range` 和 `rows.file_offsets` 都为 `null`，无需请求字节。

F4、F6 可能让相邻行共用一个字节。例如上面的 `packed` 样本中，下标为 1 的行占用张量内的位区间 `[12,24)`。读取 `bytes=81-82` 后应跳过开头的 4 位。`leading_bits` 和 `trailing_bits` 分别表示两端要跳过的位数。程序描述连续位流中的位置，不解释数值编码。[行区间定理](SafeTensors/Rows.lean) 证明规划出的每个字节都包含所选元素的位，且全部所需位都在范围内。

## 验证内容

[`validate_iff`](SafeTensors/Check.lean) 证明，任意输入顺序的张量描述符经过排序和线性扫描后被接受，当且仅当它们满足全局布局规范。每个字节恰好归属一个张量，所有区间在界内，张量占用位数等于元素个数乘类型位宽。形状 `[]` 表示一个标量，任一维度为 0 时数据长度为 0。

[分片索引证明](SafeTensors/Index.lean) 说明，索引和已检查分片中的张量名分别唯一，名称与分片的对应关系双向成立。如果索引声明了数据区总大小，它恰好等于所有张量范围长度的总和。

[多维索引证明](SafeTensors/Access.lean) 覆盖行优先存储和 F4、F6 等跨字节访问。[文件封装](SafeTensors/Frame.lean) 与[张量数据分片](SafeTensors/Payload.lean) 分别证明编码和解码往返。JSON 解析、文件系统、编译器和 Rust 上游实现属于测试与假设范围。只读头部的检查路径不读取张量数值，无法判断权重内容是否被替换。

```sh
scripts/check.sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r tests/requirements.txt
scripts/check.sh --all
python3 scripts/replay.py
```

与 `safetensors==0.8.0` 的 Rust 实现交叉验证时，共同规则下的 1,783 个接受或拒绝结果全部相同。按报告的偏移切出 1,175 个张量，与参考实现逐字节一致。另有 6 个 JSON 严格性差异单独记录。用 Hugging Face 官方工具生成 5 种分片方案，共 49 个分片，170 个张量区间的内容均与 NumPy 原始数据相同。

[按行读取测试](tests/rows.py) 在 848 个由 Rust 解析的小型布局上枚举 30,528 个请求，并用 Rust 的 `get_slice` 和 NumPy 直接核对另 280 个切片。对于从第一维末尾开始的空切片，Rust 0.8.0 会拒绝，规划器返回空请求。测试单独记录了 25 个此类差异。Linux 上可运行 `python3 scripts/io_probe.py`，区分程序请求的头部长度与标准库缓冲产生的实际系统调用读取量。
