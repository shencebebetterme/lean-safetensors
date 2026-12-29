# 从 BF16 文件字节追到下一个词元

[English](int8.md) · [逐矩阵结果](qwen-int8.json) · [CPU 实测](qwen-rounding.json) · [编译器记录核验](qwen-compiler.json)

对 Qwen2.5-0.5B-Instruct，**494,032,768 个 BF16 参数全部能复现社区 ONNX INT8 图中的对应表示**。如果直接用精确比例代替两步浮点舍入，投影中有 130 个字节改变。从中选一处只改最低位，模型首词元就发生了变化。

> Translate "The train leaves at 7:30." into French. Return only the translation.

| 权重策略 | 修改字节数 | 首 ID | 完整贪心回答 |
|---|---:|---:|---|
| 社区导出 | 0 | 785 | The train departs at 7:30. |
| 只改一个舍入决定 | 1 | 1 | "La train sort à 7:30." translates to French as "La train sort à 7:30." |
| 精确比例 | 130 | 2304 | Le train sort à 7:30. |

提示词和字节均经筛选。实验展示受控干预效果，无法由此估计一般错误率或翻译质量。

## 如何复现

公开版只需 Lean 工具链、仓库文件和 Python 3.11–3.13。Lean、leanchecker 和 Nanoda 复核 168 个峰值及比例、给定半峰频数时的变化统计、字节坐标、激活变化及三个首选词元间的实测分数比较。完整词表分数保留在本地。

```sh
lake build
python3 -S examples/qwen_int8_excerpt.py --json
```

## 复验已保存的证书

以下命令显式指定两份报告。第一条命令使用新的输出目录，第二条对照原始文件复验证书。

```sh
python3 -S examples/qwen_int8_excerpt.py --inventory docs/qwen-int8.json \
  --decode docs/qwen-rounding.json --output int8-excerpt --json
python3 -S examples/qwen_int8_excerpt.py --inventory docs/qwen-int8.json \
  --decode docs/qwen-rounding.json --verify-lean int8-excerpt/PublishedINT8.lean --json
```

验证器每份 JSON 仅读取一次，单份上限为 128 KiB。它核对证书注释中十六进制编码的两份原始文件，
包括所有空白，再重新生成整份 Lean 文件并逐字节比较。交给 Lean、`leanchecker` 和 Nanoda 的源码
均在本地重新生成，传入的证书文件不会被执行。**证书包含两份完整报告。**
退出码 0 表示通过，1 表示观测不符或证书错配，2 表示 JSON 语法、用法、文件、预算或工具错误。
任意一份报告末尾增加一个换行后再核对旧证书，都会返回 1 和 `certificate mismatch`。

**L5 范围限于给定数值记录。** [量化策略定理](../SafeTensors/BF16Policies.lean)
证明有符号字节不同的充要条件是该字幅值等于峰值的一半，且两种策略在该幅值舍入到不同整数。
由此可求任意符合条件的有限 BF16 序列在三种策略下的差异数。序列需具有给定的半峰频次，
幅值不超过峰值，每种策略对理想幅值的相对误差至多为 2⁻¹⁶，取最近整数且中点取偶数，结果在范围内。
内核逐一检查 168 行的正负半峰样本，并从两个字节码、输入激活及单处编辑前提推出所选点积的变化量。

在任意一条命令末尾添加 `--exhaustive`，即可对区间内所有幅值检查精度条件。
公开数据有 134 组不同的峰值和缩放因子。[原生扫描](../Bf16Check.lean)
检查 2,148,060 个幅值，`Summary.covered` 证明这些结果适用于正负两种符号，
共覆盖 4,296,120 个字与缩放因子的组合，包括两种零编码。扫描逐幅值计算随指数变化的 F64 间距。
内核复验 `changes_if_covered` 定理及半峰样本。穷举由编译后的 Lean 程序执行，结果见
`native_coverage`。

公开复验信任记录中的峰值、频次及运行时测量。不做原生穷举时，样本之外每个字的精度仍是显式前提。
每个分支仅比较三个选定分数，
全词表排名需要本地分数数组。JSON 适配、字节比较、工具链、图地址来源、分词和执行均在数学证明之外。
证书与记录一致也无法确认记录真实。[反例测试](../tests/int8_excerpt.py)包括一个结构检查通过、
在内核复验时被拒绝的激活观测。

## 从整行字节证明差异数

另有两份可独立复验的真实数据，取自 Qwen2.5-0.5B-Instruct 的 MLP 门控投影。
每份记录包含一个完整输出行的 1,792 个 BF16 源字节、对应 ONNX 列的 896 个 I8 字节、
F32 缩放因子和 I8 零点。每行都包含所在矩阵的绝对峰值。输入文件不含频次或差异数。

| 层 | 输出行 | 半峰输入通道 | 精确比例差异数 | F64 除法差异数 | F32 倒数乘法差异数 |
|---:|---:|---|---:|---:|---:|
| [21](qwen-int8-block.json) | 567 | 54、388、464 | 3 | 0 | 3 |
| [0](qwen-int8-block-wide.json) | 1486 | 144 | 0 | 1 | 0 |

第 21 层通道 54 的负权重在导出图中编码为 −63，三种替代策略分别得到 −64、−63、−64。
第 0 层通道 144 只有 F64 除法将 64 改为 63。输出 JSON 的 `sites` 各项依次列出输入通道、
BF16 位模式、实测有符号编码以及表中三种策略得到的有符号编码。行和通道均从 0 编号。

```sh
lake build
python3 -S examples/qwen_int8_block.py --input docs/qwen-int8-block.json \
  --output int8-block --json
python3 -S examples/qwen_int8_block.py --input docs/qwen-int8-block.json \
  --verify-lean int8-block/QwenBlock.lean --json
python3 -S examples/qwen_int8_block.py --input docs/qwen-int8-block-wide.json \
  --output int8-block-wide --json
```

**L5 适用范围。** [Block.count](../SafeTensors/BF16Block.lean)
以实际观测的 I8 字节为基准计算差异。内核从小端序的两个字节逐个还原 BF16 字，
检查候选峰值确实出现在行内且覆盖整行，核对缩放因子、零点、中间舍入、实际导出编码和
[四种策略的精度条件](../SafeTensors/BF16Policies.lean)。
`QwenBlock.frequency` 扫描半峰。由此得到的 `QwenBlock.changes` 不再要求预设行内频次、
幅值界或精度。Python 从字节计算候选结果，Lean 核验差异数及对应位置的编码，
`leanchecker` 和 Nanoda 复验。[反例测试](../tests/int8_block.py)
故意绕过输入摘要校验，确认 Lean 内核会拒绝错误的导出字节和虚报的差异数。

[离线验证器](../examples/qwen_int8_block.py)只接受这两份固定布局和字节内容。
它按 BF16、I8、缩放因子和零点的顺序拼接字节并核对 SHA-256，另将完整 JSON
逐字节绑定到证书，包括空白。只运行本地重新生成的源码。若仅在原始输入末尾追加一个换行，
旧证书也会报 `certificate mismatch` 并返回 1。成功返回 0，内容变动或断言被否定返回 1，
格式、布局、文件及工具错误返回 2。

使用下文完整 CPU 实验的依赖与本地文件，可从[固定版本](../examples/int8_pins.py)
重新提取数据。[提取程序](../examples/capture_int8_block.py)验证两份完整文件的摘要，
对照 Rust 读取结果和 Safetensors 原始字节，沿 ONNX 计算图找出初始化张量。
按 4,864 字节步长读出对应列，再将标量缩放因子和零点写为小端序。
这两份节选保留了 [Apache-2.0 Qwen 源权重](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/LICENSE)
和[社区 ONNX 图](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/tree/22942cb7d7ba4cc81bb4673549ca4d4614469b5e)的原始数值。

```sh
python3 examples/capture_int8_block.py --source qwen-int8/model.safetensors \
  --onnx qwen-int8/model_int8.onnx --output int8-captures
cmp docs/qwen-int8-block.json int8-captures/qwen-int8-block.json
cmp docs/qwen-int8-block-wide.json int8-captures/qwen-int8-block-wide.json
```

提取程序还用 ORT Python 量化器核对了两个 4,864 × 896 完整矩阵。
在这几种策略下，刻意选取的两行分别覆盖对应矩阵全部半峰和差异位置。
完整矩阵对照、文件来源、JSON 解码及 ONNX 提取仍属外部实测。
内核证明的是给定偏移下的地址算术和两份行内字节的结果。168 个矩阵的汇总仍保留前述假设。

## 完整 CPU 实验

完整实验建议小端 CPU、12 GiB 内存、6 GiB 可用磁盘。一次两图运行及干预耗时 3 分 39 秒，进程峰值约 5.6 GiB。全量证书复核另需时间。请在仓库根目录使用新输出目录。

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python3 -m pip install --only-binary=:all: -r tests/requirements.txt
export LEAN_NUM_THREADS=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 examples/qwen_int8.py --fetch qwen-int8
python3 examples/qwen_int8_repair.py qwen-int8/model_int8.onnx qwen-int8/perm.onnx
python3 examples/qwen_int8.py --source qwen-int8/model.safetensors \
  --onnx qwen-int8/model_int8.onnx --reordered qwen-int8/perm.onnx \
  --output int8-run --experiment qwen-int8/tokenizer.json > qwen-int8/observed.json
python3 examples/qwen_int8_proof.py --run int8-run \
  --tokenizer qwen-int8/tokenizer.json --output int8-proof
```

保存公开证书后，可以把它直接与本次运行产生的两份报告对照。
复验要求包括元数据和格式在内的所有字节完全一致。CPU 执行差异或数据变动都可能导致错配，
请先比较两份报告再决定是否采用新观测。

```sh
python3 -S examples/qwen_int8_excerpt.py --inventory qwen-int8/observed.json \
  --decode int8-run/decoding.json --verify-lean int8-excerpt/PublishedINT8.lean \
  --exhaustive --json
```

只有 `--fetch` 下载模型，按[固定版本、大小与 SHA-256](../examples/int8_pins.py)核对 [Apache-2.0 Qwen 权重](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/LICENSE)、[社区图和分词器](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/tree/22942cb7d7ba4cc81bb4673549ca4d4614469b5e)，共约 1.51 GB。权重、导出参数、轨迹及生成的证明源码请保留在本地。已有文件可直接使用。只验原图时仅传 `--source` 和 `--onnx`。

[24 个置换环](qwen-orders.json)重建的 `perm.onnx` 与 [lean-quantization](https://github.com/shencebebetterme/lean-quantization/tree/main/examples/qwen) 的文件逐字节一致。适配器检查节点、未改动的初始化张量及新增 Gather 连线。[Lean](../SafeTensors/BF16Order.lean) 检查每个重排字节，证明共用激活零点时整数内积不变。按相邻两项先求和、再做零点补偿的约定，可能溢出有符号 16 位的 U8 × I8 相邻对从 715 减到 0。

## 量化规则与边界

168 个投影含 357,826,560 个 I8 权重，转置并取零点 0。共享词嵌入及输出表的 136,134,656 个 U8 权重保持方向，零点 128。其余 121 个向量共 71,552 项均精确扩展为 F32。

设 P 为矩阵最大绝对值。I8 比例为 `RN32(P/127)`，U8 为 `RN32(2P/255)`。先将 BF16 扩展值除以保存的比例，舍入到 F32，按最近偶数舍入取整，加零点并截断。[Lean 矩阵检查器](../SafeTensors/BF16Matrix.lean)用精确整数和带证明的查表计算，[ORT Python 量化器](https://github.com/microsoft/onnxruntime/blob/v1.24.4/onnxruntime/python/tools/quantization/quant_utils.py)独立复算。这些结果无法唯一反推出历史导出器。即使把最后的正中舍入改成远离零，在本例 I8 上也复现全部字节。

| 替代策略 | 改动字节 | 涉及矩阵 |
|---|---:|---:|
| 直接取精确比例 127w/P | 130 | 12 |
| 用保存的比例做 F64 除法 | 316 | 41 |
| 乘 F32 倒数 | 102 | 18 |

[Boundary.different](../SafeTensors/BF16Boundary.lean) 证明，对于有序 BF16 绝对值和正峰值 P，若以 2⁻¹⁴⁹ 为单位的 P 与 127 互素，两种对 `127|w|/P` 相对误差至多 2⁻¹⁶ 的非负近似，经最近偶数取整后只可能在 **|w| = P/2** 相差 1，幅值为 63 与 64。要求零严格映射到零且结果在界内。峰值 254、权重 1 是去掉互素条件后的另一中点。

全部 168 个峰值符合条件。按矩阵去重后共 652,675 个 BF16 字，在 2⁻³² 单位下实测 F32 除法、F64 除法、乘 F32 倒数的相对误差上界分别为 456、226、558。1,075 处半峰中，F32 除法后仍有 826 处精确中点。

已有配套[编译记录](https://github.com/shencebebetterme/lean-quantization/tree/main/examples/reciprocal)时，还可离线执行以下命令。

```sh
python3 examples/qwen_int8_compiler.py --source qwen-int8/model.safetensors \
  --onnx qwen-int8/model_int8.onnx --record /path/to/ov.json --output int8-compiler
```

适配器用稀疏差异重建完整输出摘要，[Lean](../SafeTensors/BF16Compiler.lean) 复核差异坐标及舍入。实测 OpenVINO 2026.5.1 的常量、动态 QuantizeLinear 各改变 240、116 个字节。除法和倒数路线各改变 102 个。所有实测变化均在半峰。编译执行及内部误差不在证明范围。

## 一个比特如何传下去

第 0 层 `up_proj[4679,485]` 位于源文件字节 298,121,706，BF16 `0xbe0f` 对应 −0.1396484375。峰值 0.279296875，比例 `0x3b102041`，商的幅值 `0x427dffff` 比 63.5 小一个 F32 间隔。原图字节 162,572,708 为 `0xc1`（−63），精确比例得到 `0xc0`（−64）。重排后位于第 517 行、字节 162,754,881。[Lean 复核公式](../SafeTensors/BF16Impact.lean)。

位置 19 的激活为 143，零点 154，内积增加 11，从 −1,746 变到 −1,735。门控与动态量化后，189,696 个码中仅 `[0,19,4679]` 从 110 变成 109，下一投影该行 896 项中 843 项随之变化。对两个方向分别用 ScatterND 只替换这一激活，均复现另一图预填充 5,925,504 个分数及 48 个缓存输出的全部摘要。

ORT 1.24.4 CPU 使用四线程，关闭图优化，系统消息为 “You are a helpful assistant.”。每一步原布局和重排布局的全部输出摘要一致，决策得分另做逐字节比较。本地证书复核 50 对严格胜者，词表大小 151,936，共 **15,193,600 个 F32 分数**，另检查 39 和 896 个实测整数增量。轨迹证明以实测分数函数为前提。文件解析、图绑定、运行、干预、记录、哈希及原生程序执行在 Lean 内核外，CPU 指令选择可能影响复现。
