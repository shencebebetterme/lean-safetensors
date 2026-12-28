# lean-safetensors

[English](README.md) · [真实模型实验](docs/hub.md) · [多分片检查](docs/shards.md) · [验证范围和可复现实验](docs/validation.md) · [命令行接口](docs/cli.md)

在模型入库、下载完成或推理启动前，先检查权重文件的物理布局。程序读取长度前缀和 JSON 头部，结合文件大小检查张量是否互相重叠、是否有空洞、形状与字节数是否一致。指定张量名，还可以直接得到 HTTP Range 请求所需的字节区间。

在 [Qwen2.5-7B-Instruct 实验](docs/shards.md)中，4 个文件总计约 15.23 GB。利用已知的文件长度，加上 **66,616 字节**的索引、长度前缀和头部，检查器核对了 339 个权重的归属及数据区总大小。程序直接检查头部和原始索引。网络响应提供远端文件长度，实验没有下载模型参数。

![Qwen2.5-7B-Instruct 的 4 个文件共约 15.23 GB，核对 339 个张量的索引、前缀和头部合计 66,616 字节。](docs/qwen-shards.svg)

## 一分钟演示

安装 [Elan](https://github.com/leanprover/elan) 后运行以下命令。Lean 版本固定为 4.35.0，没有第三方 Lake 依赖。示例只需要 Python 标准库。

```sh
lake build
python3 examples/demo.py --output sample
check=.lake/build/bin/safetensors-check
"$check" --list sample/valid.safetensors
"$check" --json --tensor weight sample/valid.safetensors
"$check" --byte 81 sample/packed.safetensors
"$check" --index --tensor weight sample/model.safetensors.index.json
"$check" --remote-size 68719476832 sample/remote.header
```

- 存储系统报告某个字节偏移时，`--byte` 可以反查对应张量及多维坐标。示例中绝对偏移 81 对应 F6 张量的两个元素，前 4 位属于 `[0,1]`，后 4 位属于 `[1,0]`。[反向定位定理](SafeTensors/Locate.lean) 证明查询所得坐标可以重建原始位偏移。
- 正常文件中，`weight` 的相对区间为 `[4,16)`，绝对区间为 `[220,232)`，对应 `Range: bytes=220-231`。空张量无需发出请求。
- 模拟远端文件只提供 **96 字节**的长度前缀和头部，以及同一对象的总长度。程序据此核验 64 GiB 数据区的布局。
- 两个合法分片也可能配上过期索引。`sample/misplaced.index.json` 把 `bias` 指向了第二个文件，检查器会报告实际所在的第一个文件。
- 截断样本应有 16 字节的数据区，实有 15 字节。重叠样本中 `weight` 从偏移 3 开始，上一个张量在偏移 4 结束。二者都会返回退出码 `1`。

若能访问 Hugging Face，可运行 `python3 examples/hub.py qwen7b --tensor model.layers.0.input_layernorm.weight`，用固定版本的公开模型重现实验中的 HTTP 区间读取。脚本把原始索引和四份头部一并交给 Lean，通过四个 `--shard-size` 参数提供远端长度。Lean 检查布局、每个张量所在的分片和声明的载荷总长。

## 验证内容

[`validate_iff`](SafeTensors/Check.lean) 证明，任意输入顺序的张量描述符经过排序和线性扫描后被接受，当且仅当它们满足全局布局规范。每个字节恰好归属一个张量，所有区间在界内，张量占用位数等于元素个数乘类型位宽。形状 `[]` 表示一个标量，任一维度为 0 时数据长度为 0。

[分片索引证明](SafeTensors/Index.lean) 说明，索引和已检查分片中的张量名分别唯一，名称与分片的对应关系双向成立。如果索引声明了数据区总大小，它恰好等于所有张量范围长度的总和。

[多维索引证明](SafeTensors/Access.lean) 覆盖行优先存储和 F4、F6 等跨字节访问。[文件封装](SafeTensors/Frame.lean) 与[张量数据分片](SafeTensors/Payload.lean) 分别证明编码和解码往返。JSON 解析、文件系统、编译器和 Rust 上游实现属于测试与假设范围。检查器不读取张量数值，无法判断权重内容是否被替换。

```sh
scripts/check.sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r tests/requirements.txt
scripts/check.sh --all
python3 scripts/replay.py
```

与 `safetensors==0.8.0` 的 Rust 实现交叉验证时，共同规则下的 1,783 个接受或拒绝结果全部相同。按报告的偏移切出 1,175 个张量，与参考实现逐字节一致。另有 6 个 JSON 严格性差异单独记录。用 Hugging Face 官方工具生成 5 种分片方案，共 49 个分片，170 个张量区间的内容均与 NumPy 原始数据相同。Linux 上可运行 `python3 scripts/io_probe.py`，区分程序请求的头部长度与标准库缓冲产生的实际系统调用读取量。
