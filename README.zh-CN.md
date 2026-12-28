# lean-safetensors

[English](README.md) · [验证范围和可复现实验](docs/validation.md) · [命令行接口](docs/cli.md)

在模型入库、下载完成或推理启动前，先检查权重文件的物理布局。程序读取长度前缀和 JSON 头部，结合文件大小检查张量是否互相重叠、是否有空洞、形状与字节数是否一致。指定张量名，还可以直接得到 HTTP Range 请求所需的字节区间。

## 一分钟演示

安装 [Elan](https://github.com/leanprover/elan) 后运行以下命令。Lean 版本固定为 4.35.0，没有第三方 Lake 依赖。示例只需要 Python 标准库。

```sh
lake build
python3 examples/demo.py --output sample
check=.lake/build/bin/safetensors-check
"$check" --list sample/valid.safetensors
"$check" --json --tensor weight sample/valid.safetensors
"$check" --remote-size 68719476832 sample/remote.header
```

- 正常文件中，`weight` 的相对区间为 `[4,16)`，绝对区间为 `[220,232)`，对应 `Range: bytes=220-231`。空张量无需发出请求。
- 模拟远端文件只提供 **96 字节**的长度前缀和头部，以及同一对象的总长度。程序据此核验 64 GiB 数据区的布局。
- 截断样本应有 16 字节的数据区，实有 15 字节。重叠样本中 `weight` 从偏移 3 开始，上一个张量在偏移 4 结束。二者都会返回退出码 `1`。

## 验证内容

[`validate_iff`](SafeTensors/Check.lean) 证明，任意输入顺序的张量描述符经过排序和线性扫描后被接受，当且仅当它们满足全局布局规范。每个字节恰好归属一个张量，所有区间在界内，张量占用位数等于元素个数乘类型位宽。形状 `[]` 表示一个标量，任一维度为 0 时数据长度为 0。

[多维索引证明](SafeTensors/Access.lean) 覆盖行优先存储和 F4、F6 等跨字节访问。[文件封装](SafeTensors/Frame.lean) 与[张量数据分片](SafeTensors/Payload.lean) 分别证明编码和解码往返。JSON 解析、文件系统、编译器和 Rust 上游实现属于测试与假设范围。检查器不读取张量数值，无法判断权重内容是否被替换。

```sh
scripts/check.sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r tests/requirements.txt
scripts/check.sh --all
```

与 `safetensors==0.8.0` 的 Rust 实现交叉验证时，共同规则下的 1,783 个接受或拒绝结果全部相同。按报告的偏移切出 1,175 个张量，与参考实现逐字节一致。另有 6 个 JSON 严格性差异单独记录。Linux 上可运行 `python3 scripts/io_probe.py`，区分程序请求的头部长度与标准库缓冲产生的实际系统调用读取量。
