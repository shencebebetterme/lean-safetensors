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

只有 `--fetch` 下载模型，按[固定版本、大小与 SHA-256](../examples/int8_graph.py)核对 [Apache-2.0 Qwen 权重](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/LICENSE)、[社区图和分词器](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/tree/22942cb7d7ba4cc81bb4673549ca4d4614469b5e)，共约 1.51 GB。权重、导出参数、轨迹及生成的证明源码请保留在本地。已有文件可直接使用。只验原图时仅传 `--source` 和 `--onnx`。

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
