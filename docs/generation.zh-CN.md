# 一个打包错误怎样改变 Qwen 的完整回答

[English](generation.md) · [四个请求的实测记录](qwen-generation.json) · [单比特实测记录](qwen-bits.json) · [复现实验](#在-cpu-上复现) · [验证边界](#证明覆盖到哪里)

要求 Qwen2.5-7B-Instruct-AWQ 把 “The train leaves at 7:30.” 翻译成法语。故意在第 0 层的查询投影中漏掉一次通道置换后，模型改用英语作答，还把发车时间改成了 **7:31**。两次生成都经过 11 次选择并正常结束。同一个转换错误用另外三个请求测试，却连一个输出词元都没改变。

![正确图把首词元 Le 打到 35.726 分，故障图只给 13.155 分，首词元变为 The。](qwen-generation.svg)

这是为检验转换工具而注入的错误。模型文件从头到尾保持原样。所有分支使用同一版模型、相同提示词和相同解码规则。结果能用于设计回归测试，不能据此推断上游软件有缺陷、错误发生频率或模型整体质量。

## 离线复核公开记录

安装 [Elan](https://github.com/leanprover/elan) 后，可以先用[摘要复核程序](../examples/qwen_excerpt.py)检验公开记录，无需下载模型权重或安装数值计算库。

```sh
lake build
python3 -S examples/qwen_excerpt.py --json --output qwen-excerpt
```

第二条命令完全离线。两个选项都可省略。指定 `--output` 时请使用新目录，输出包含 `PublishedExamples.lean` 及 `excerpt.json`。程序只从两份公开记录中提取有界数值，重新构造 Lean 模块。Lean、`leanchecker` 与 Nanoda 复核了 56 条根定理。

- 29 条给定的词元轨迹均满足停止规则。22 组原图和对照图中，10 组的完整 ID 序列相同，其余 12 组都在首词元分叉。
- 每次分叉都取两候选，分别检查原图和对照图、两种框架的得分，合计 **96 个公开的 F32 数值**。两路实现中这两个候选的排序均翻转。若扰动不超过该候选对上两路得分的最大差，二选一的结果保持不变。
- 给定记录中的整数和，可以证明上述候选对中的八个实测分差与[计入 RMSNorm 后的理想结果](#计入-rmsnorm-后的得分差)相差均小于 0.0001。
- `Bit0.delta` 与 `Bit1.delta` 对满足所列前提的任意矩阵，证明下文两个 18,944 项内积的精确增量公式。前提包括给定的 4 位数值和打包缓冲区修改前的字节。

这份小型证明以公开数值为输入，未包含词表其他分数、原始隐藏值和权重。它不能证明全词表第一名、文件来源或一次真实的 CPU 执行。[完整实验](#在-cpu-上复现)会另行读取并验证仅保存在本地的数值证据。

## 改了哪些参数

[AWQ GEMM 顺序](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/model_executor/layers/quantization/awq_triton.py#L53-L101)在一个 I32 字中保存八个 4 位输出通道。逻辑列 0 至 7 依次读取物理槽 **0、4、1、5、2、6、3、7**。[转换器](../examples/qwen_ort.py)把打包轴改到输入侧，保持零点不变，并把 F16 比例因子精确扩展到 F32。每个 [MatMulNBits v1](https://github.com/microsoft/onnxruntime/blob/v1.24.4/docs/ContribOperators.md#com.microsoft.matmulnbits) 使用打包权重 B、比例因子和显式打包零点。首组对照实验只改变第 0 层某一个投影的权重和零点缓冲区，错误地按 0 至 7 顺序读槽。其他参数均不变。

每次构建都检查 **2 个分片的 731 个具名张量**。28 层解码器每层有 7 个量化投影，共 **196 个矩阵、6,525,288,448 个系数和 50,978,816 个比例因子**。词嵌入、归一化参数、偏置和最终分类矩阵使用原版稠密张量，未计入上述量化矩阵数量。每个故障图都先被 Lean 检查器拒绝，随后实验才专门运行这些反例。

从[首层实验](layer.zh-CN.md)扩展到全模型时，原本只允许正规数的检查器在第 1 层发现 **14 个正次正规 F16 比例因子**，其中 `gate_proj` 有 2 个，`up_proj` 有 12 个。现有[扩展定理](../SafeTensors/AWQScale.lean)和[穷举差分测试](../tests/qwen_layer.py)已覆盖全部 31,743 个正有限 F16 位模式。若转换时将其中任何一个正次正规数清零，矩阵检查就会失败。

### 四个请求，五种转换

下表各对照列只改变第 0 层的一个投影。“相同”表示完整词元 ID 序列和结束词元均相同。“到上限”表示生成了 32 个词元，尚未出现结束词元。[完整记录](qwen-generation.json)包括提示词、输出、第一次分叉、错误地址和两种执行结果的逐词比较。

| 请求 | 正确转换 | 查询 | 注意力输出 | 值 | MLP 下投影 |
|---|---|---|---|---|---|
| 法国首都 | The capital of France is Paris. | 相同 | 到上限 | 32 个 0，到上限 | 相同 |
| 只用一个词回答法国首都 | Paris | 相同 | 到上限 | 32 个 0，到上限 | 相同 |
| 中文提问 37 × 19 | 703 | 相同 | 到上限 | 32 个 0，到上限 | 相同 |
| 翻译成法语 | Le train part à 7h30. | The train leaves at 7:31. | 到上限 | 32 个 0，到上限 | Der Zug fährt um 7:30. |

翻译请求经过官方聊天模板后有 49 个输入词元。面对完全相同的前缀，原图首词元 `Le`（ID 2304）的 ORT 分数比 `The`（ID 785）高 14.661。漏掉查询投影的置换后，`The` 反过来高 11.592。[首层实验](layer.zh-CN.md)还展示了只检查单词元隐藏状态时为何可能漏掉这个问题。

## 如果只变一位

[第二组实验](qwen-bits.json)只在第 27 层 `mlp.down_proj` 的**一个半字节**上使用了错误的取槽顺序。[程序](../examples/qwen_model.py)把原图与两张故障图分别做完整的字节比较。每张末层 ONNX 图长 124,769,558 字节，每个对照恰好只有一位不同。其余 27 层和分类矩阵共享。

![打包字节的一位变化让一个隐藏分量从 −31.7337 变为 +53.6636，首词从 A 变成 Sure。](qwen-bits.svg)

这些反例经过有目的的筛选。先检查了前述原图的 25 个生成位置和另外 20 个短请求的首词位置，用末层实测激活、比例因子和输出权重，估计单个权重或零点误读对相近分数的影响。随后用两个框架从原始请求重新**完整执行**，确认真实输出。这里展示的是错误确实可以影响回答，不能用这些筛选样本估计发生概率。

| 局部变化 | 权重案例 | 零点案例 |
|---|---:|---:|
| 逻辑位置 | 输入行 3,279，输出列 2,570 | 输入组 31，输出列 1,788 |
| 第 2 分片内正确取值的字节位置 | 358,189,188 | 386,316,029 |
| 初始值缓冲区位置，从 0 计 | `B[24344679]` | `zeros[132327]` |
| 末层 ONNX 图中字节位置 | 112,779,114 | 124,636,214 |
| 十六进制字节变化 | `EE → 6E` | `47 → 67` |
| 受影响的系数个数 | **1** | **128** |
| 最终 3,584 维隐藏向量的变化 | 1 个分量 | 1 个分量 |
| 精确预测增量 | +85.397778 | −6.878241 |
| 实测 F32 增量 | +85.397308 | −6.878201 |
| 除以公共 RMS 分母前的精确分差 | +0.791328 → −1.897780 | +0.780762 → −0.136599 |

- **单权重案例。** 请模型给出一个常见英文名。名称依然是 Emma，回答前面多出了 “Sure!”。首词元从 32 变成 39,814。
- **单零点案例。** 请求为“写一个 Python 函数名表示读取模型权重，只输出函数名。”原图返回带代码围栏的 Python 函数声明。对照图只返回 `read_model_weights`。首词元从 73,594 变成 878。
- **交叉对照。** 每一种单比特变化都没有改变另一条请求的完整回答。两者对法国首都请求的完整回答也没有影响。九条轨迹都正常结束。

输出变化可能对用户无害，甚至让格式更符合要求。检查两个模型表示在转换前后是否完全一致时，差异本身仍然重要。

## 证明覆盖到哪里

两组实验共 **29 条轨迹**，使用七个请求位置，法国首都请求在两组各出现一次。21 条轨迹到达结束词元，8 条到达长度上限。连续 **413 次选择**中，两路执行的严格第一名完全一致，共检查 **62,802,432 对 F32 分数**。数值本身存在微小差异。第一组最大绝对差为 0.003725，第一、二名的最小分差为 0.011595。第二组对应为 0.000248 和 0.014006。

| 证据 | 结论与适用范围 |
|---|---|
| [矩阵检查器](../SafeTensors/AWQMatrix.lean) | 检查通过意味着源表示和转换表示的量化系数完全相同，包括每个零点字节的高、低半字节。对任意整数缩放输入，其精确内积相同。196 个实际矩阵由编译后的 Lean 检查器逐项扫描。 |
| [原生分数检查](../SafeTensors/AWQGeneration.lean) | 对每对输入分数检查有限性、两路严格第一名以及 ORT 的第二名。用 2⁻¹⁴⁹ 为单位，精确计算最大绝对差和第一、二名分差。413 步均满足“分差大于最大误差的两倍”。在该条件下，误差不超过实测最大误差的其他分数向量也会选中相同词元。 |
| [全词表证书](../SafeTensors/AWQPacked.lean) | 导出的 Lean 项包含两组、两种执行路径的 **125,604,864 个原始 F32 位模式**。用保护位批量比较，每块最多 256 个词表项，并证明批量判定对应每个分数。Lean、`leanchecker` 与 Nanoda 复核了每一步的完整词表、结束条件，以及两条轨迹的首次分叉或完全相等。批量证书要求最高分为正。原生检查支持任意有限严格最高分。 |
| [单比特证书](../SafeTensors/AWQBitChange.lean) | 在实测字节和其余缓冲区不变的前提下，`Digit.coefficients` 精确刻画哪些输入和输出坐标的系数改变。`Digit.shift` 对未改的配对数字给出通用精确增量公式。两个实例分别使用 1 或 128 个实测激活值、一个源字和一个比例因子。实测投影及隐藏分量的增量与精确预测相差均小于 0.001。 |
| [最终读出](../examples/qwen_impact.py) | 每个案例使用完整的 3,584 维实测隐藏状态、带符号 F16 归一化向量和两行 F16 分类权重。省去公共正数 RMS 分母，分差以 2⁻¹⁹⁷ 为单位精确计算。即便只给原始隐藏分量加上预测增量，两候选的先后顺序也会翻转。这项证明比较两个候选，全词表证书另行证明实测输出的全局第一名。 |

### 从一个字节到 18,944 项的完整内积

记 `x[k]` 为末层 MLP 的共同输入激活，`s` 为受影响组的正比例因子，`c` 为对应的输出列。系数按 `(权重码 − 零点) × 比例因子` 计算。[投影定理](../SafeTensors/AWQBitProjection.lean)考虑整个输入轴，包括同一字节中未改变的另一个半字节。[矩阵定理](../SafeTensors/AWQBitMatrix.lean)说明，只要原始导出通过检查，按这些物理字节位置算出的内积与源 AWQ 矩阵的精确内积相等。

两项实测证书分别生成 `source_projection` 定理，直接把改动一个比特后的 ONNX 初始值与**源模型的 AWQ 语义**比较。除 `c` 外，每列的精确内积差均为零。第 `c` 列的 18,944 个项相减后得到下表。

| 改动 | 第 `c` 列的精确增量 |
|---|---|
| 权重码从 14 变为 6 | `−8 × s × x[3279]` |
| 零点从 4 变为 6 | `−2 × s × sum(x[3968:4096])` |

切片右端不包含在内。定理适用于**任意**通过矩阵检查且该位置字节和比例因子与记录相符的源文件与导出结果。只需要受影响的输入激活与记录相符，无需指定其余 18,943 或 18,816 个输入的值。真实文件的加载和矩阵检查在内核外完成。

两份证书中的 `stable_order` 还证明，只要该隐藏分量的变化与精确预测相差严格小于 0.001，其余隐藏分量和读出权重不变，两个候选词元在精确读出分子上的先后顺序**一定翻转**。这项结论只比较两个候选，不能排除在另一种扰动下第三个词元胜出。

### 计入 RMSNorm 后的得分差

这两组候选的分数接近，只检查先后顺序可能漏掉数值偏差。我们进一步核对了**分差大小**。计算时分别使用原图和对照图末词元的 **3,584 个 ORT 实测隐藏值**、原始归一化权重和两个候选对应的分类矩阵行。

```text
M = sum(h[j] × norm[j] × (classifier[原词元,j] − classifier[替代词元,j]))
E = sum(h[j]²)
理想分差 = M / sqrt(E / 3584 + epsilon)
```

下表使用[模型配置](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ/blob/b25037543e9394b818fdfca67ab2a00ecc7dd641/config.json)中的 10⁻⁶。两个实测列都精确计算给定的两个 F32 分数之差。表格展示时才取六位小数。

| 末层案例 | 理想分差 | ORT | Transformers |
|---|---:|---:|---:|
| 单权重，原图 | +0.136487 | +0.136484 | +0.136538 |
| 单权重，改动后 | −0.324812 | −0.324816 | −0.324766 |
| 单零点，原图 | +0.136723 | +0.136723 | +0.136782 |
| 单零点，改动后 | −0.023837 | −0.023834 | −0.023779 |

[`RMS.enclosed`](../SafeTensors/AWQRMS.lean)核验了八个实测分差的符号和大小，**绝对误差均严格小于 0.0001**。对于介于正数 F32 位模式 `0x358637bd` 和精确十进制 10⁻⁶ 之间的任意有理数 epsilon，此界都成立。证明把非负区间端点的平方与理想分差绝对值的平方作精确的整数交叉相乘比较，再利用单调性覆盖整个区间，无需浮点开方。

[随附记录](qwen-bits.json)中 `margin_units` 和 `energy_units` 分别表示整数 M × 2¹⁹⁷ 和 E × 2²⁹⁸，用十进制字符串保存。离线摘要以这两个汇总值为前提，完整数值证书从全部坐标重新计算它们。Transformers 内部使用独立算出的隐藏状态，表中把它最终给出的分差也与基于 ORT 隐藏值的同一理想结果比较。这里的误差界针对两候选分差，不涵盖单个分数或每一步中间舍入。

**信任边界。** 内核检查所提供的具体数值。模型在已生成前缀上产生这些分数，是贪心路径定理的假设。真实文件来源、摘要、描述符解码、Python 提取、分词器、图的连线、CPU 内核和执行结果与记录的绑定，都在这项证明之外。两个独立实现对这些步骤做了实测。没有证明整个 Transformer 实现、所有 IEEE 舍入过程、GPU 路径或未运行的提示词。摘要用于关联记录和发现变更，不能单独证明某次执行确实发生过。

## 在 CPU 上复现

下载为可选操作。[固定版本 Qwen2.5-7B-Instruct-AWQ](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ/tree/b25037543e9394b818fdfca67ab2a00ecc7dd641) 使用 [Apache 2.0 许可证](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ/blob/b25037543e9394b818fdfca67ab2a00ecc7dd641/LICENSE)。8 个文件总计 **5,577,943,799 字节**。建议顺序执行时，除依赖外至少预留 12 GiB 本地存储和约 16 GiB 可用内存。核验证书可能耗时几十分钟或更久。在同一主机重新运行两组 ORT 演示后，29 个分数文件、3 个末层激活文件和 4 份生成及矩阵报告均逐字节一致。实测环境是 x86-64 Linux、Python 3.13.2、4 个运行时线程、ONNX Runtime 1.24.4 和 Transformers 4.51.3 搭配 PyTorch 2.9.1+cpu。

每次使用新的输出目录。模型文件、生成的 Lean 输入、实测报告和轨迹可能含原始权重、激活、完整词表分数、提示词和回答，请仅在本地保护好的目录保存。仓库随附的是标量摘要、哈希和示例回答。

```sh
lake build
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install --only-binary=:all: -r tests/requirements.txt
python3 -m venv .reference
.reference/bin/python -m pip install --only-binary=:all: \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  'torch==2.9.1+cpu' 'transformers==4.51.3' 'tokenizers==0.21.4' \
  'safetensors==0.8.0' 'numpy==2.3.5'
export LEAN_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
python3 examples/qwen_checkpoint.py --fetch qwen-awq
python3 examples/qwen_checkpoint.py --local qwen-awq
```

[下载程序](../examples/qwen_checkpoint.py)限制每次 HTTPS 请求的字节数、支持分片断点续传，检查全部 8 个 SHA-256 摘要，并调用 Lean 分片索引检查器。如果已经保存过首层数据，可以给下载命令附加 `--reuse-layer awq-layer/capture`。本次实测复用了已有内容，额外下载 5,449,620,480 字节，不含 HTTP 头部和重试。后续命令均可离线执行。CI 使用合成张量。

### 先复核翻译案例

```sh
python3 examples/awq_generate.py --local qwen-awq --demo --output qwen-run
.reference/bin/python examples/qwen_teacher.py --local qwen-awq \
  --run qwen-run --output qwen-verified
.lake/build/bin/awq-check --trace qwen-verified/request-3-q_order.safetensors
python3 examples/qwen_answers.py --run qwen-run --verified qwen-verified \
  --request 3 --control q_order --output qwen-answers/translation
```

最后一条命令核验两条完整翻译轨迹的 6,690,816 个分数，导出 Lean 源文件、摘要和审计结果。可以只做这一对，也可以执行下面的全部对照命令。若要输入自己的请求，把 `--demo` 换成 `--prompt 'What is the capital of France?' --control q_order`。只运行正确转换时使用 `--no-control`。每次最多 4 个请求、4 个对照。每个输入是一条普通用户消息，套用聊天模板后最多 128 个词元，最多生成 48 个新词元。

### 复核单比特变化

```sh
python3 examples/awq_generate.py --local qwen-awq --bit-demo --output qwen-bit-run
.reference/bin/python examples/qwen_teacher.py --local qwen-awq \
  --run qwen-bit-run --output qwen-bit-verified
python3 examples/qwen_impact.py --local qwen-awq --run qwen-bit-run \
  --verified qwen-bit-verified --output qwen-impact
```

影响分析命令重新构建最终解码层和两个单比特对照，检查源投影和故障初始值，再生成分片、位置、投影和读出证明。命令要求确实发生这两个特定事件。不同 CPU 内核可能产生不同数值。

### 核验全部选择并重新生成报告

```sh
for i in 0 1 2 3
do
  python3 examples/qwen_answers.py --run qwen-run --verified qwen-verified \
    --request "$i" --all-controls --output "qwen-answers/base-$i"
done
for i in 0 1 2
do
  python3 examples/qwen_answers.py --run qwen-bit-run --verified qwen-bit-verified \
    --request "$i" --all-controls --output "qwen-answers/bit-$i"
done
python3 examples/qwen_report.py --local qwen-awq --run qwen-run --verified qwen-verified \
  --answers qwen-answers/base-0 --answers qwen-answers/base-1 \
  --answers qwen-answers/base-2 --answers qwen-answers/base-3 > qwen-answers/generation.json
python3 examples/qwen_report.py --local qwen-awq --run qwen-bit-run --verified qwen-bit-verified \
  --answers qwen-answers/bit-0 --answers qwen-answers/bit-1 \
  --answers qwen-answers/bit-2 --impact qwen-impact > qwen-answers/bits.json
python3 scripts/generation_chart.py qwen-answers/generation.json > qwen-answers/translation.svg
python3 scripts/generation_chart.py qwen-answers/bits.json > qwen-answers/bits.svg
```

[汇总程序](../examples/qwen_report.py)重新调用原生检查器扫描每一对分数。传入证书目录后，它根据原始数值重新生成期望的证明文本，与目录中的文件逐字节核对，不执行外部提供的 Lean 代码。需要运行前面的证书命令才能完成内核检查，仅查看汇总无法替代证明复核。本次实验的七份全对照回答证书和一份单比特影响证书共生成 425 份 Lean 文件，合计 1,014,124,544 字节。Nanoda 分别复核了 563 条回答根定理和 74 条单比特根定理，按每次运行累加，其中有重名。

## 两条执行路径怎样独立对照

[ORT 路径](../examples/qwen_model.py)从序列化图里逐个读取实际打包节点的权重、零点和比例因子。它使用内存映射原始张量，每个解码层一个会话，分开维护键值缓存，共用覆盖全词表的 F32 输出投影。只有故障层需要为每个对照单独建立会话。[独立参考路径](../examples/qwen_teacher.py)通过 Rust Safetensors 重新读取分片，用 PyTorch 对带符号 I32 字移位解包，逐层严格加载[官方 Qwen2DecoderLayer](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen2/modeling_qwen2.py)。先检查官方分词器的聊天模板，再对记录的生成前缀使用因果掩码进行教师强制复算，不复用 KV 缓存，最终计算全部 152,064 行分类得分。任何一步的严格第一名不一致都会拒绝该轨迹。

两路均使用 F32 激活和确定性贪心选择，不设置重复惩罚。出现 ID 151,645 或 151,643 或达到长度上限时结束。这与模型的[默认采样设置](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ/blob/b25037543e9394b818fdfca67ab2a00ecc7dd641/generation_config.json)不同。只需验证自己的导出时，可以直接使用[本地投影检查](layer.zh-CN.md)或[双路得分轨迹检查](cli.md#check-two-greedy-score-traces)，无需下载该模型。
