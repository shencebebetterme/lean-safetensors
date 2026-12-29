# 加载后还在共享同一个参数吗？

[English](ties.md) · [项目首页](../README.zh-CN.md) · [复验脚本](../scripts/ties.py) · [CPU 采集脚本](../scripts/capture_ties.py)

一个权重文件里可以只存一份矩阵。在 PyTorch 中，两个名称既可以指向同一个
`Parameter`，也可以各自指向共享存储的独立参数。优化器会逐个处理独立参数。
即使 `load_model(strict=True)` 没有报告任何缺失键或多余键，更新结果仍可能分叉。

## 无需安装 PyTorch 即可复验

在仓库根目录使用 Lean 4.35.0 和 Python 3.11 以上版本执行。

```sh
lake build
out=$(mktemp -d)
python3 -S scripts/ties.py examples/ties/tied.json --write "$out/Good.lean"
python3 -S scripts/ties.py examples/ties/tied.json --verify "$out/Good.lean"
python3 -S scripts/ties.py examples/ties/view.json
status=0
python3 -S scripts/ties.py examples/ties/split.json --write "$out/Split.lean" || status=$?
test "$status" -eq 1
status=0
python3 -S scripts/ties.py examples/ties/split.json --verify "$out/Split.lean" || status=$?
test "$status" -eq 1
```

| CPU 记录 | 参数数，原模型 → 加载后 | 输出头元素偏移 | 两次损失 | 不同的梯度读数 | SGD 后不同的物理单元 | 每个参数加一后 |
|---|---|---|---:|---:|---:|---:|
| [共享参数](../examples/ties/tied.json) | 1 → 1 | 0 → 0 | 74 | 0 / 16 | 0 / 8 | 0 / 8 |
| [连续行视图](../examples/ties/view.json) | 2 → 2 | 2 → 2 | 18 | 0 / 12 | 0 / 8 | 0 / 8 |
| [拆分叶子参数](../examples/ties/split.json) | 1 → 2 | 0 → 0 | 74 | 14 / 16 | **8 / 8** | 8 / 8 |
| [视图错位](../examples/ties/shifted.json) | 2 → 2 | 2 → 4 | 18 | 0 / 12 | **6 / 8** | 4 / 8 |
| [衰减掩盖错位](../examples/ties/silent.json) | 2 → 2 | 2 → 4 | −383 | 0 / 12 | 0 / 8 | **4 / 8** |

五次严格加载都成功了，按名称读出的全部初值均一致。第一、三行使用同一个
168 字节文件，第二、四行也使用同一个文件。最右列是另一次实验。
Lean 根据存储布局预言结果，可选的实测脚本重新加载每份文件，将每个优化器参数的梯度设为 −1，
学习率设为 1，关闭衰减，在 CPU 上执行一次 SGD。

主要对照把 `lm_head.weight = embedding.weight` 换成了
`nn.Parameter(embedding.weight.narrow(0, 0, rows))`。
新参数的数据地址、步幅、偏移和形状完全相同，却有独立的梯度缓冲区，
每个物理单元因此经历两次权重衰减。

行视图实验中，第 1 到 3 行的初值完全相同，行号从 0 开始。
两行的输出头从第 1、2 行移动到第 2、3 行后，读数没有变化。
最后一例中，这些行的梯度恰好抵消了衰减，两个模型都只有第 0 行发生更新。
逐个参数加一，才能从这次额外实验的结果看出哪些位置被重复写入。

## 证书证明什么

[Lean 库](../SafeTensors/Ties.lean)通过逐字节重建，核对这一受限模型由
`save_model` 产生的完整文件。包括小端长度前缀、带空格填充的 UTF-8 JSON 头、
从 `lm_head.weight` 到 `embedding.weight` 的元数据条目、形状、数据区偏移和全部
F32 小端字。每个模型都有完整嵌入矩阵和同一存储中的连续整行视图。
对任一名称，`Record.mapped` 都证明从文件中的绝对地址
`8 + 头部长度 + 4 × (元素偏移 + 展平下标)` 读取四个字节就能还原相应的初始位模式。
这一点在三份不兼容的记录中仍然成立。只看文件里的元数据无法确定目标模型使用哪几行，
也无法确定两个名称是否指向同一个参数。

采集器计算线性损失。词嵌入分支对一批词元查表，并给每次查表提供一行整数上游梯度。
输出头分支使用输入 `x` 和上游梯度 `dy`。检查器将相同词元的上游梯度逐行求和，
输出头第 `i` 行的系数则为 `dy[i] * x`。两组系数与相应权重的点积之和给出模型损失。
同一叶子参数累加两份梯度，两个独立叶子分别保留各自的梯度。

- [`Probe.difference`](../SafeTensors/TiedGradient.lean) 和
  [`Run.derivative`](../SafeTensors/Ties.lean) 证明，逐个扰动叶子参数的任一坐标时，
  记录的梯度分量恰好是线性损失的有限差分系数。扰动量可以取整数网格上的任意值。
  只有共用同一个参数时，该扰动才同时影响两个名称。
- [`Plan.cell`](../SafeTensors/TiedStep.lean) 按优化器顺序模拟写入。
  完整矩阵先写，独立输出头再写入它覆盖的区间。实测使用学习率 1/8、耦合权重衰减
  1/16、无动量的 SGD。权重 `w` 与梯度 `g` 每次产生 `(127w − 16g) / 128`。
  检查器要求以 2⁻¹⁴⁹ 为单位时每一步都能整除，包括同一位置两次写入之间的中间值。
- [`sound` 与 `complete`](../SafeTensors/Ties.lean) 给出充要条件。
  在两份执行记录各自成立的前提下，检查通过当且仅当对每种共同的确定性更新规则，
  两个模型在任意步数后都读出相同权重。梯度可以依赖步数和当前两组读数，
  单个标量的更新可以依赖步数、优化器槽位、参数内坐标、当前权重和梯度。
  每次访问加一就能区分本模型内任意不兼容的两种布局。
  两边实测 SGD 输出相等是推论，无需把它作为验收前提。

完整共享参数被拆成两个叶子时，生成的 `TiedReplay.delta` 会针对**每个物理位置**
实例化 [`Record.split_effect`](../SafeTensors/Ties.lean)。
设 `a` 为嵌入分支贡献的梯度，还没有加上输出头梯度。

```text
16384 × (拆分后的输出 − 共享参数的输出) = 16a − 127w
```

第 0 个位置满足 `w = a = 1`，两次更新结果分别是 0.61041259765625 和 0.6171875，
差值恰为 −111/16384。

## 输入和退出码

可以换成任意符合[同一格式](../examples/ties/tied.json)的记录。外层 UTF-8 JSON
最大 64 KiB，固定运行库版本、优化器选项及严格加载结果。`checkpoint`
用小写十六进制保存完整文件，最多 512 字节。两份执行记录都包含两个参数名、形状、
步幅、以元素计的偏移、以字节计的容量、局部存储和参数标号、优化器槽位、损失，
以及初值、梯度和更新后权重。F32 以无符号位模式记录，只比较同一执行内部的标号关系。
初值与梯度差异按两个名称分别计数，更新结果按物理存储计一次。
数值比较将正负零视为相等，校验文件与视图对应关系、同一梯度缓冲区的两次读数时要求逐位相等。
采集脚本还会核对更新前后的参数身份和存储布局是否保持不变。

矩阵维度须为正，每个矩阵至多含 64 个单元，每批至多 64 个词元。
探针系数用有符号 16 位整数，索引、位模式与标号用无符号 32 位整数。
规模较大的记录复验更慢。Python 适配器拒绝重复键、额外字段、浮点数和非整数标号。
Lean 内核独立核对有限 F32 位模式、存储布局、探针形状、损失、梯度和两个更新后视图。

| 退出码 | 含义 |
|---|---|
| 0 | `accepted: true`。内核核对 `TiedReplay.checked` 和 `TiedReplay.result`。 |
| 1 | 拒绝证书有效。`observed: true` 时报告 `parameter_identity` 或 `view_offset`，并给出能区分两种布局的更新规则。`observed: false` 时报告记录自身不一致，例如 `checkpoint_bytes` 或 `loaded_gradient`。 |
| 2 | 格式不合法、超出范围、读写或内核检查失败，或报告 `certificate mismatch`。 |

直接检查、`--write FILE` 和 `--verify FILE` 都用 `--trust=0` 检查重新生成的 Lean 源码。
前两种退出码在标准输出返回一条 JSON，记录自身成立时包含损失的精确比值。
`--write` 要求新路径，拒绝时也生成证书。验证先逐字节比较重新生成的内容，
从不执行用户提供的证明源码。文件移动后仍可复验，追加空白会改变原始字节，使旧证书失效。

## 在 CPU 上重新采集

已在 Linux x86-64、CPython 3.13.2 上验证。以下命令创建隔离环境。

```sh
work=$(mktemp -d)
python3 -m venv "$work/venv"
py="$work/venv/bin/python"
"$py" -m pip install --only-binary=:all: numpy==2.3.5 safetensors==0.8.0
"$py" -m pip install --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu torch==2.10.0+cpu
"$py" scripts/capture_ties.py --out "$work/captured"
diff -r examples/ties "$work/captured"
"$py" tests/ties_live.py
```

[实测脚本](../tests/ties_live.py)逐字节复采五份记录，再检查 28 次严格加载，
涵盖空查表批次、完整矩阵上的独立叶子与局部行视图。
[离线测试](../tests/ties.py)覆盖证书交叉替换、输入字节变动、错误的验收命题，
以及存储布局、梯度、算术和文件内容不一致的情况。

**适用范围。** 这条有界 L5 验证路径依赖采集器如实报告文件来源、PyTorch 参数身份、
存储关系、优化器遍历顺序和张量位模式。外层 JSON 适配、摘要绑定及框架运行位于证明边界之外。
内核复核精确算术模型，不涵盖任意 F32 舍入、自动微分实现或加载器实现。
其他序列化方式、额外参数、非连续视图、独立底层存储、优化器状态和并发写入均未覆盖。
对照实验有意改变了目标模型构造方式，不能据此认定 Safetensors 或 PyTorch 存在缺陷。
