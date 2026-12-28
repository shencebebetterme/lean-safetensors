# From Qwen AWQ bytes to a checked MatMulNBits group

[中文说明](awq.zh-CN.md) · [Full decoder layer](layer.md) · [Local exporters](#check-your-own-export) · [Observation format](#observation-format)

**Two ONNX graphs pass model checking and run on CPU. One flips the sign of a weight.** Both use the same 128 input channels, 3,584 output channels, group size and scales from Qwen. The negative control deliberately omits one permutation when unpacking 4-bit weights and zero points. This demonstrates a converter error. We found no defect in Qwen or ONNX Runtime.

![An incorrect AWQ conversion changes 599 coefficients in the replayed tile, including a sign flip at input 205 and output 509.](awq-order.svg)

## Reproduce the experiment

Use [Elan](https://github.com/leanprover/elan) and Python 3.11–3.13 on an ONNX Runtime CPU platform. Each output folder must be new.

```sh
lake build
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install --only-binary=:all: -r tests/requirements.txt
python3 examples/awq.py qwen7b --output awq-run
python3 examples/awq.py --from-capture awq-run/capture.json --output awq-offline
.lake/build/bin/awq-check awq-run/observations.safetensors
```

The first run reads the public index, config, two shard headers and three ranges of real weights. The second regenerates graphs and certificates offline. The last command checks the entire group using only the native Lean executable. To reproduce the plot, run `python3 scripts/awq_chart.py awq-run > order.svg`.

| Probe | Positions compared | Correct graph | Sequential-order graph |
|---|---:|---:|---:|
| 128 one-hot inputs, all outputs | 458,752 | 0 mismatches | 309,780 mismatches |
| Same inputs, columns 504–511 | 1,024 | 0 | 599 |
| One all-ones vector, all outputs | 3,584 | 0 | 2,660 |

Each comparison uses complete binary32 bit patterns. For the all-ones input, output 509 is **−0.421142578125** in the reference graph and **+0.72998046875** in the negative control. The graphs compute this input group's contribution to the first query projection before bias. The [full layer experiment](layer.md) follows the same channel through the complete query projection.

## Which bytes produced the sign flip?

The [pinned Qwen2.5-7B-Instruct-AWQ configuration](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ/blob/b25037543e9394b818fdfca67ab2a00ecc7dd641/config.json) specifies 4-bit AWQ GEMM with zero points and 128 inputs per group. The [checkpoint license](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ/blob/b25037543e9394b818fdfca67ab2a00ecc7dd641/LICENSE) is Apache 2.0. The [two-shard index](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ/blob/b25037543e9394b818fdfca67ab2a00ecc7dd641/model.safetensors.index.json) names 731 tensors. Lean validated their extents against 5,570,747,392 payload bytes.

For `model.layers.0.self_attn.q_proj`, all three ranges lie in `model-00001-of-00002.safetensors`. HTTP endpoints are inclusive. Tensor coordinates and file offsets start at zero.

| Suffix | Stored shape | Rows | HTTP range | Bytes |
|---|---|---|---|---:|
| `qweight` | I32 [3584,448] | [128,256) | `bytes=110335808-110565183` | 229,376 |
| `qzeros` | I32 [28,448] | [1,2) | `bytes=116530752-116532543` | 1,792 |
| `scales` | F16 [28,3584] | [1,2) | `bytes=3911907136-3911914303` | 7,168 |

The 238,336 weight bytes plus 145,871 metadata bytes total **384,207 response body bytes**, excluding protocol overhead and retries. The 513,228-byte canonical `capture.json` includes the original metadata, object sizes and range responses. Its SHA-256 is `10fd14e2fd8bbcb29824c3e09fafcbe55239ae2c1213213297a2ce6fe0544529`. Both modes check this digest. A changed recording fails before offline parsing.

The largest absolute error is at input **205**, output **509**, inside the tile selected for kernel replay. Integer division selects group `205 / 128 = 1`, word `509 / 8 = 63` and logical lane `509 % 8 = 5`.

| Source | File offset | Little-endian bytes |
|---|---:|---|
| `qweight[205,63]` | 110,474,044 | `3e 0f ff 00` |
| `qzeros[1,63]` | 116,531,004 | `86 a5 55 aa` |
| `scales[1,509]` | 3,911,908,154 | `30 27` |

Each I32 word stores logical channels in order `[0,2,4,6,1,3,5,7]` starting at the least significant nibble. The inverse permutation `[0,4,1,5,2,6,3,7]` chooses slot 6 for logical lane 5, as in the [vLLM AWQ decoder](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/model_executor/layers/quantization/awq_triton.py#L53-L101). Both graphs use scale 0.028076171875.

| Read | Weight | Zero point | Centered | CPU output | Binary32 bits |
|---|---:|---:|---:|---:|---|
| AWQ slot 6 | 0 | 10 | −10 | −0.28076171875 | `0xbe8fc000` |
| Sequential slot 5 | 15 | 5 | +10 | +0.28076171875 | `0x3e8fc000` |

The target [ONNX Runtime 1.24.4 MatMulNBits schema](https://github.com/microsoft/onnxruntime/blob/v1.24.4/docs/ContribOperators.md#com.microsoft.matmulnbits) packs along the input axis. For one group, byte `B[j,0,i]` holds inputs `2*i` and `2*i+1` of output `j`, low nibble first. Its zero point uses the low nibble of `zeros[j,0]`. This profile requires a zero high nibble. Each binary16 scale is widened exactly to binary32.

## Check your own export

For an immutable checkpoint with this AWQ profile, select three tensors by prefix and one zero-based 128-input group. An index may map the three tensors to three different shards. The reader checks the complete inventory, seeks to the planned ranges and reads only the selected weight bytes. Use `--file model.safetensors` for a single file. The caller is responsible for identifying AWQ GEMM packing, as the dtype and shape alone cannot identify the quantizer.

```sh
python3 examples/awq_group.py --index ./model.safetensors.index.json \
  --layer model.layers.0.self_attn.q_proj --group 1 --output local-awq
python3 examples/awq_group.py --from-capture awq-run/capture.json \
  --candidate awq-run/correct.onnx
python3 examples/awq_group.py --from-capture awq-run/capture.json \
  --candidate awq-run/naive.onnx
```

With `--candidate` the tool reads the external export's three inline buffers and compares them with the Lean-checked conversion. Both CPU graphs executed here are built locally from the selected weights. **The supplied graph is never executed.** The candidate must be a single four-input `com.microsoft::MatMulNBits` v1 node with `K=128`, `N` matching the source, 4 bits, block size 128 and accuracy level omitted, 0 or 1. It must have exactly three inline, dense `raw_data` initializers in the shapes below. The candidate file limit is 1,000,000 bytes. Ambiguous initializers and external weights are rejected.

The last command deliberately fails with status 1. The [group comparator](../examples/awq_group.py) identifies the first differing byte of `B`, offset 64, at global input 128 and output 1. Its low nibble is 5 instead of 7. `candidate.matches_naive` is true. A byte comparison can catch two incorrect digits that cancel after subtraction. For a [complete matrix in a multi-node graph](layer.md#check-a-complete-exported-projection), use `examples/awq_matrix.py`.

## Observation format

`awq-check [--] observations.safetensors` replays both conversions and observations. It reads at most a 5,000,000-byte file with a 64,000-byte header limit. For `N=8P`, `1 ≤ P ≤ 448`, the witness contains exactly 13 tensors.

| Field | Type and shape | Meaning |
|---|---|---|
| `raw.qweight` | I32 [128,P] | Group of input rows from the checkpoint |
| `raw.qzeros` | I32 [1,P] | One zero-point row |
| `raw.scales` | F16 [1,N] | Positive normal scale per output |
| `{correct,naive}.B` | U8 [N,1,64] | Bytes read back from the serialized graphs |
| `{correct,naive}.zeros` | U8 [N,1] | Packed low nibble, zero high nibble |
| `{correct,naive}.scales` | F32 [N,1] | Identical, exactly widened scales |
| `{correct,naive}.basis` | F32 [128,N] | CPU results for all coordinate vectors |
| `{correct,naive}.ones` | F32 [1,N] | CPU results for the all-ones input |

The checker emits one JSON result. Status 0 means both graphs match their respective specifications, including the intentionally wrong interpretation. `naive_mismatches` counts bitwise differences between the two sets of basis outputs. Status 1 signals an inconsistent witness or a read failure. Status 2 signals invalid usage.

## What is proved?

1. [Packing](../SafeTensors/AWQ.lean) proves the signed-I32 shift formula, both lane round trips, exact widening of positive normal binary16 scales, equality of coefficients and preservation of the exact dot product for every integer-scaled input. [Binary32 values](../SafeTensors/AWQBits.lean) use integer units of 2⁻¹⁴⁹. The group witness requires canonical positive zero when the exact result is zero.
2. [The group checker](../SafeTensors/AWQGroup.lean) proves the implications of success for all packs and all 128 inputs, both graph buffer layouts, all one-hot outputs and the all-ones probe. Native execution rechecks every one of the 458,752 coefficients in the Qwen group. The [replayed tile](../examples/AwqTile.lean) separately certifies 1,024 coefficients, both CPU bit patterns at the counterexample, the count of 599 differences and the connection to the planned [file addresses](../SafeTensors/AWQLayout.lean). The generated proofs include all 731 shard bindings. Lean and Nanoda replayed 21 requested roots and 5,423 transitive declarations in this run.
3. [The omission criterion](../SafeTensors/AWQOrder.lean) explains which tests can miss this bug. For a row, let `c[j]` be weight minus zero point at logical lane `j`. Reading sequentially preserves every output exactly when `c[1]=c[2]=c[4]` and `c[3]=c[6]=c[5]`. Only lanes 0 and 7 are safe for every possible word. The two three-cycles imply either zero or 2–6 changed codes per word and an upper bound of 75% changed basis outputs. Checking only the first and last columns of each pack cannot expose this omission.

The theorems quantify over decoded fields and observed bit patterns. They rely on the supplied model version, physical reads, ONNX parsing, Python extraction, native code generation, and attribution of observations to a particular CPU session. Theorems on exact linear maps do not specify floating-point reduction order. The offline check detects accidental capture drift under the committed digest. It does not authenticate a publisher. All output folders contain original or repacked weight data, including Lean literals. Keep them with the same access and redistribution controls as the source checkpoint.
