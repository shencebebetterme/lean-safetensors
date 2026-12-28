# What a packing error changes inside Qwen’s first decoder layer

[中文说明](layer.zh-CN.md) · [Full generation](generation.md) · [Measured CPU run](qwen-layer.json) · [Transformers comparison](qwen-transformers.json) · [Check your own export](#check-a-complete-exported-projection) · [A 384 KB version](awq.md)

A four-bit weight converter can preserve every shape and still move the output of a projection from **+20.922 to −19.770**. We ran two complete layer-0 graphs on the actual embeddings of `Lean verifies AI.`. The only changes were the query projection’s packed weight and zero-point buffers. The second graph deliberately treats [AWQ’s physical nibble order](awq.md#which-bytes-produced-the-sign-flip) as logical output order. This is a controlled converter error, with no evidence of a defect in Qwen, Safetensors or ONNX Runtime.

![At head 4 the last token's attention to itself rose from 2.26% to 84.51%. The first token's hidden state stayed the same.](qwen-layer.svg)

A one-token output check **would miss this error**. A causal attention row at position 0 has one allowed key. Its probability remains 1 for either query. Even though the first query changed, all 3,584 final hidden values at that position were bitwise identical. At the three later positions, all 10,752 values changed. Across the four positions the relative L2 change was **20.97%**, measured against the correct graph. The largest probability difference occurred at zero-based head 4, query 3, key 3. The graph used the same input normalization, keys and values in both runs.

## Reproduce the CPU run

Use [Elan](https://github.com/leanprover/elan) and Python 3.11–3.13 on a supported CPU platform. One recorded run used x86-64 Linux, Python 3.13.2, ONNX 1.20.1 and ONNX Runtime 1.24.4. The example runs on CPU with one ORT worker. It needs several GiB of free memory for the graph, exact references and proof checking. Each `--output` path must be new.

```sh
lake build
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install --only-binary=:all: -r tests/requirements.txt
python3 examples/awq_layer.py qwen7b --output awq-layer

# Replay from the recorded bytes without further Hub requests.
python3 examples/awq_layer.py --from-capture awq-layer/capture --output layer-offline
.lake/build/bin/awq-check --matrix awq-layer/q_proj.safetensors
python3 examples/awq.py --from-capture awq-layer/capture/capture.json --output awq-run
python3 scripts/awq_chart.py awq-layer/audit.json > attention.svg
```

The two layer runs produced byte-identical graphs, observations and certificates on this host. CPU features and numerical libraries may affect floating-point outputs on other systems. The repository includes the [run report](qwen-layer.json), [independent comparison](qwen-transformers.json) and chart, without a bundled checkpoint. To render just the chart use `python3 scripts/awq_chart.py docs/qwen-layer.json > attention.svg`.

**Data handling.** This optional experiment downloads real licensed weights over HTTPS. The pinned [Qwen2.5-7B-Instruct-AWQ release](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ/tree/b25037543e9394b818fdfca67ab2a00ecc7dd641) carries an [Apache 2.0 license](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ/blob/b25037543e9394b818fdfca67ab2a00ecc7dd641/LICENSE). Set aside about 256 MiB for the online result plus temporary and replay space. `capture/`, `layer.onnx`, `q_proj.safetensors`, `states.safetensors` and the generated Lean inputs contain original weight data, transformed weights or activations. Keep the directory private according to your model policy. The normal `safetensors-check` CLI and CI never fetch model payloads.

## Which regression test catches the error?

```sh
python3 examples/awq_layer.py --from-capture awq-layer/capture --prefixes
```

The optional [prefix study](qwen-prefixes.json) rebuilds **separate ONNX graphs** for prompt lengths 1, 2, 3 and 4. This also exercises the one-token CPU path. It performs no model download, and reports numerical comparisons only. The count is the number of F32 entries whose bits differ between the two conversions at each token.

| Input prefix | Query changes per token | Final hidden changes per token |
|---|---|---|
| `Lean` | 2,688 | **0** |
| `Lean verifies` | 2,688 · 2,688 | 0 · **3,584** |
| `Lean verifies AI` | 2,688 · 2,688 · 2,688 | 0 · 3,584 · 3,584 |
| `Lean verifies AI.` | 2,688 · 2,688 · 2,688 · 2,688 | 0 · 3,584 · 3,584 · 3,584 |

A two-token test suffices to expose this particular failure at the layer output. The one-token control query was −19.7704868, slightly different from the four-token control’s −19.7704716. The measured projection certificate below applies to the four-token run.

There are 448 eight-channel packs. [`dense_fixed` and `dense_limit`](../SafeTensors/AWQOrder.lean) prove that for this permutation error the exact projection can differ in at most **448 × 6 = 2,688** outputs, for any number of input groups, any integer-scaled activation and an unchanged bias. The observed query count equals that bound in every run. This is a bound on the exact query computation. Attention and subsequent dense layers can mix changed channels into every output coordinate.

## What was actually downloaded?

The [capture adapter](../examples/qwen_data.py) pins the revision, all lengths and SHA-256 digests. Both capture and replay validate all 731 tensor names in two shards. Tokenization uses the original `tokenizer.json` with no chat template or added special tokens. The four IDs `[48762, 87856, 15235, 13]` decode back to the prompt. The reader checks the descriptor ranges before decoding the selected weights. It divides the long runs into HTTP requests of at most 8 MiB. The group experiment reuses a subset of these bytes.

| Response bodies | Bytes | First-shard file intervals, end excluded |
|---|---:|---|
| Config, index and both shard headers | 145,871 | Includes the eight-byte prefixes |
| Tokenizer | 7,031,645 | Separate JSON object |
| 14 I32 tensors in layer 0 | 117,433,344 | [70,464, 117,503,808) |
| 12 F16 tensors in layer 0 | 3,664,896 | [3,908,465,472, 3,912,130,368) |
| Four F16 embedding rows | 28,672 | Each row is 7,168 bytes |
| **Total** | **128,304,428** | Excludes HTTP headers and retries |

The four embedding offsets in prompt order are 3,167,996,736, 3,448,222,528, 2,927,675,200 and 2,818,563,904. The actual tensor bytes total 121,126,912, about 2.17% of the checkpoint’s 5,570,747,392 payload bytes. The code reads no model-supplied Python.

## What ran?

The [graph builder](../examples/qwen_ort.py) widens F16 embeddings to F32. It applies RMSNorm, Q/K/V with biases, split-half rotary position embeddings, causal grouped-query attention with 28 query heads, 4 key/value heads and 128 dimensions per head, the output projection and first residual. A second RMSNorm, SiLU-gated MLP and residual complete the layer. All seven projections use [MatMulNBits v1](https://github.com/microsoft/onnxruntime/blob/v1.24.4/docs/ContribOperators.md#com.microsoft.matmulnbits) with four-bit weights, block size 128, explicit zero points and F32 scales. The [model config](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ/blob/b25037543e9394b818fdfca67ab2a00ecc7dd641/config.json) fixes the architecture and source quantization profile. This run uses F32 computation and no cache. It makes no claim about default F16 inference, later layers, generated text, task quality or GPU execution.

| Checkpoint projection after `model.layers.0.` | Inputs × outputs | Output of packed node | Coefficients |
|---|---|---|---:|
| `self_attn.q_proj` | 3584 × 3584 | `q_linear` | 12,845,056 |
| `self_attn.k_proj` | 3584 × 512 | `k_linear` | 1,835,008 |
| `self_attn.v_proj` | 3584 × 512 | `v_linear` | 1,835,008 |
| `self_attn.o_proj` | 3584 × 3584 | `o` | 12,845,056 |
| `mlp.gate_proj` | 3584 × 18944 | `gate` | 67,895,296 |
| `mlp.up_proj` | 3584 × 18944 | `up` | 67,895,296 |
| `mlp.down_proj` | 18944 × 3584 | `down` | 67,895,296 |
| **All seven** | | | **233,046,016** |

Both graphs passed ONNX structural checking and executed. The native Lean conversion check rejected the control before inference with `B mismatch at inputs 0 and 1, output 1`. The experiment then ran that graph deliberately to measure the effect.

## Which results have proofs?

**Matrix conversion.** The [native checker](../AwqCheck.lean) re-reads the individual initializer bytes from a six-tensor witness per projection. All 233,046,016 coefficients in the correct graph passed. [`Field.digit_spec`, `Matrix.conversion` and `Matrix.zero_pair`](../SafeTensors/AWQMatrix.lean) show that a successful check implies agreement with the AWQ word interpretation, including both nibbles of every zero-point byte. `Matrix.projection` proves preservation of the exact grouped sum for every integer-scaled activation vector. Every finite F32 input has a common unit of 2⁻¹⁴⁹. Native execution tests the seven concrete witnesses. The theorem applies to any checked matrix in the profile.

**One measured activation.** The [generator](../examples/qwen_cert.py) records the first token’s 3,584 measured RMSNorm values and follows channel 509 through all 28 groups and the bias, before RoPE. This channel also contains the [individual weight sign flip](awq.md). The proof uses the observed input bit patterns, source I32 words and F16 scales, repacked bytes in both graphs and the two CPU outputs. [`Probe.preserved`](../SafeTensors/AWQActivation.lean) relates source and converted sums separately for each order. `Probe.shared_zeros` proves that adjacent groups report the same physical zero-point byte and that both digits match the source. The sum, including bias, is an exact integer in units of 2⁻²⁹⁸. `MeasuredQuery.error_bound` proves that each CPU result is within 10⁻⁴ of its own exact sum. `MeasuredQuery.flip` proves both correct values exceed 20 and both control values are below −19.

| Query for token 0, channel 509 | AWQ | Sequential-order control |
|---|---:|---:|
| Exact result displayed as F64 | +20.9219677935 | −19.7704879511 |
| Recorded CPU result | +20.9219703674 | −19.7704715729 |
| Absolute error | 0.0000025740 | 0.0000163783 |

**File ownership.** `Checkpoint.lean`, `LayerLayout.lean` and `MeasuredQuery.lean` certify the index and layout, all 26 layer tensor ranges and four embedding requests, continuous coverage of the two runs and the query column’s cell addresses. The generated proof replay confirmed 46 requested roots. Nanoda checked 5,058 declarations including dependencies. This concrete replay covers one complete query output. Replaying every matrix entry in the kernel is outside this experiment.

**Boundary.** Proofs start from decoded descriptors and recorded scalar bits. The connection from HTTP bodies to these records relies on the pinned digests, parsers, selection code and serializer. The claims also depend on native execution and the identification of the recorded outputs with a particular ORT session. The conversion proof makes no assumptions about accumulation order in a real kernel. Numerical comparisons for the rest of the decoder are empirical. Neither the digest check nor the theorems certify publisher identity.

## Independent numerical checks

[The binary64 NumPy reference](../examples/qwen_reference.py) uses signed shifts, complex-valued rotations and separate prefix attention computations for each head. It checks ten intermediate and final arrays in both runs. [A second check](../examples/qwen_transformers.py) loads the decoded weights strictly into the official [Transformers Qwen2DecoderLayer](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen2/modeling_qwen2.py#L47-L326) on CPU and compares eight arrays. Each comparison requires a maximum absolute difference ≤ 0.001 and relative L2 difference ≤ 0.0002.

| Final hidden comparison | Maximum absolute difference | Relative L2 |
|---|---:|---:|
| AWQ vs NumPy | 1.282 × 10⁻⁵ | 4.285 × 10⁻⁶ |
| Control vs NumPy with the same error | 3.097 × 10⁻⁵ | 6.485 × 10⁻⁶ |
| AWQ vs Transformers | 1.526 × 10⁻⁵ | 5.032 × 10⁻⁶ |
| Control vs Transformers with the same error | 3.457 × 10⁻⁵ | 6.766 × 10⁻⁶ |

NumPy runs automatically. The optional Linux CPU Transformers check needs a separate environment for its tokenizer and Hub dependencies and a larger PyTorch wheel. It reuses the saved capture, with no model download.

```sh
python3 -m venv .reference
.reference/bin/python -m pip install --only-binary=:all: \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  'torch==2.9.1+cpu' 'transformers==4.51.3' 'tokenizers==0.21.4' \
  'safetensors==0.8.0' 'numpy==2.3.5'
.reference/bin/python examples/qwen_transformers.py \
  --from-capture awq-layer/capture --states awq-layer/states.safetensors
```

## Check a complete exported projection

Select a checkpoint prefix and an ONNX output tensor to inspect the three buffers entering a packed node. This also works on an export produced by a different converter.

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

Use `--file` for a local unsharded checkpoint. Omit `--layer` for unprefixed `qweight`, `qzeros` and `scales`. If the graph has one top-level MatMulNBits node, `--node-output` is optional. The example reports the source byte spans and digests, the graph digest, the selected output and the native result. It returns 1 on a mismatch. It never runs a supplied candidate. The check covers the selected inline buffers, with no claim about the graph’s routing, inputs, other operators, biases or executability.

For `K=128G` inputs and `N=8P` outputs, the native `--matrix` witness has exactly six fields.

| Source field | Type and shape | Exported field | Type and shape |
|---|---|---|---|
| `raw.qweight` | I32 [K,P] | `B` | U8 [N,G,64] |
| `raw.qzeros` | I32 [G,P] | `zeros` | U8 [N,G/2] |
| `raw.scales` | F16 [G,N] | `scales` | F32 [N,G] |

This profile assumes AWQ GEMM order, unsigned 4-bit codes and zero points, and positive finite F16 scales. [Scale widening](../SafeTensors/AWQScale.lean) covers all 1,023 positive subnormals as well as the 30,720 positive normals. An F16 subnormal with fraction f represents f × 2⁻²⁴. Its F32 encoding is normal and must match exactly. The separate single-group witness still requires normal scales. Supported dimensions are 2–148 groups in pairs and 1–2,368 packs, subject to a 75,000,000-byte witness and 64,000-byte header cap. The adapter conservatively budgets the full permitted header. The ONNX file limit is 150,000,000 bytes. Only four-input `com.microsoft::MatMulNBits` v1 with block size 128, 4 bits and accuracy level omitted, 0 or 1 is in scope. The selected parameters must be unambiguous, dense inline `raw_data` in the exact shapes above. External or overridable parameters fail. Shape alone cannot identify the source quantization format. Select the release and node explicitly and keep files immutable during inspection.

### Diagnose a same-shape substitution

Replace `--node-output q_linear` with `--node-output o` to bind the query source to the output projection. Both have shape 3584 × 3584. This comparison should fail even though the dimensions agree.

```sh
python3 examples/awq_matrix.py --from-capture awq-layer/capture \
  --layer model.layers.0.self_attn.q_proj \
  --candidate awq-layer/layer.onnx --node-output o
```

The command exits with status 1. The native message reports `B mismatch at inputs 0 and 1, output 0`. The accompanying `first_difference` points to byte 0 of `B`. The low nibble should be 7, but the candidate contains 10. The corresponding `qweight` byte is at offset **110,106,432** in the first shard. This lets a converter author inspect the source and target without executing the exported graph.

After the native checker rejects a conversion, Python compares the buffers in `B`, `zeros`, `scales` order to locate an example. The native group-first diagnostic may therefore identify a different mismatch. `source_nibble` and `target_nibble` are 0 for low and 1 for high. A scale difference points to both bytes of the corresponding F16 value. If invalid source scales prevent a reference conversion, only the native error is available. The localization is an additional diagnostic outside the proof.
