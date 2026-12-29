# From BF16 source bytes to the next token

[中文](int8.zh-CN.md) · [Matrix inventory](qwen-int8.json) · [CPU measurements](qwen-rounding.json) · [Compiler record check](qwen-compiler.json)

For Qwen2.5-0.5B-Instruct the validator reproduced **494,032,768 of 494,032,768** named BF16 parameters in the community ONNX INT8 graph. One plausible change to the rounding policy would change 130 signed bytes. We isolated one of these positions. Flipping just its low bit changed the first generated token.

> Translate "The train leaves at 7:30." into French. Return only the translation.

| Weight policy | Edited bytes | First ID | Complete greedy answer |
|---|---:|---:|---|
| Exported graph | 0 | 785 | The train departs at 7:30. |
| One rounding decision | 1 | 1 | "La train sort à 7:30." translates to French as "La train sort à 7:30." |
| Direct exact ratio | 130 | 2304 | Le train sort à 7:30. |

The prompt and byte were selected after exploring examples. These are controlled interventions. They give no estimate of typical error rates, translation quality or which policy a model should use.

## Reproduce

The public replay requires the Lean toolchain, this repository and Python 3.11–3.13. It uses published numerical summaries and selected scores. Lean, `leanchecker` and Nanoda check the 168 peak/scale records, half-peak counts given the supplied frequencies, byte coordinates, the activation change and pairwise comparisons for three first choices. Full-vocabulary evidence stays local.

```sh
lake build
python3 -S examples/qwen_int8_excerpt.py --json
```

## Verify a saved certificate

The offline command accepts explicit paths to both reports. Use a fresh
output directory. The second command verifies the saved certificate against
the exact files that it accompanies.

```sh
python3 -S examples/qwen_int8_excerpt.py --inventory docs/qwen-int8.json \
  --decode docs/qwen-rounding.json --output int8-excerpt --json
python3 -S examples/qwen_int8_excerpt.py --inventory docs/qwen-int8.json \
  --decode docs/qwen-rounding.json --verify-lean int8-excerpt/PublishedINT8.lean --json
```

The verifier reads each JSON file once, with a 128 KiB limit per file.
It compares both byte strings, including whitespace, with hex comments in
the certificate. It regenerates the entire Lean file and requires exact
equality. Only regenerated source enters Lean, `leanchecker` and Nanoda.
The supplied file is never executed. **The certificate contains both
complete reports.** Exit 0 means verified. Exit 1 means a rejected observation
or a certificate mismatch. Exit 2 covers malformed JSON, usage, file, budget
and tool errors. For example, adding a newline to either report gives
`certificate mismatch` and exit 1 when checked against the old certificate.

**L5 applies to the supplied numerical evidence.** The
[policy theorem](../SafeTensors/BF16Policies.lean) proves a necessary and
sufficient condition for signed-byte disagreement. A word must be at half
the peak and the policies must round that magnitude differently. This gives
the three difference counts for any finite BF16 list with the recorded
frequency, a peak bounding the words, and the precision assumptions below.
Each policy must approximate the ideal magnitude within 2⁻¹⁶ relative error,
round to the nearest even integer on ties, and stay in range. The kernel
checks both signs at half peak for all 168 rows and derives the selected
dot-product change from the two byte codes, input activation and the
single-edit hypothesis.

Add `--exhaustive` to either command to check the precision premise on every
in-range magnitude. The public data has 134 distinct (peak, scale) pairs.
[The native scan](../Bf16Check.lean) checks 2,148,060 magnitudes. The
`Summary.covered` theorem accounts for both signs, covering 4,296,120
word-and-scale combinations, including the two zero encodings. Binary64
spacing varies with the exponent. The scan computes it for every magnitude.
The kernel checks `changes_if_covered` and the half-peak cases. The extra
scan runs as compiled Lean code and its result appears in `native_coverage`.

The public replay trusts the recorded peaks, frequencies and runtime
measurements. Without the native scan, precision away from the samples
remains an explicit premise. The public replay compares three selected
scores per branch. Full-vocabulary rankings require the local score arrays.
The JSON adapter, byte comparison, toolchain, graph addresses, tokenization
and model execution remain outside the mathematical proof. A matching
certificate cannot authenticate a fabricated recording. The
[negative tests](../tests/int8_excerpt.py) include a changed activation that
passes structural checks and fails kernel replay.

## Prove counts from row bytes

Two complete rows from the Qwen2.5-0.5B-Instruct MLP gate projections
provide a stricter, independent replay. Each row contains its matrix's
absolute peak. Each includes 1,792 BF16 bytes, the 896 I8 bytes from the
corresponding ONNX column, the F32 scale and the I8 zero point. There are
no frequency or difference fields in either input.

| Layer | Output row | Half-peak input channels | Exact ratio changes | F64 division changes | F32 reciprocal changes |
|---:|---:|---|---:|---:|---:|
| [21](qwen-int8-block.json) | 567 | 54, 388, 464 | 3 | 0 | 3 |
| [0](qwen-int8-block-wide.json) | 1486 | 144 | 0 | 1 | 0 |

For instance, the negative BF16 word at channel 54 in layer 21 gives
−63 in the export, −64 by the exact ratio, −63 by F64 division and −64
by F32 reciprocal multiplication. At channel 144 in layer 0 only F64
division changes the code, from 64 to 63. In the JSON result, each
`sites` entry lists channel, BF16 bits, observed code and those three
alternate signed codes in table order. All indices start at zero.

```sh
lake build
python3 -S examples/qwen_int8_block.py --input docs/qwen-int8-block.json \
  --output int8-block --json
python3 -S examples/qwen_int8_block.py --input docs/qwen-int8-block.json \
  --verify-lean int8-block/QwenBlock.lean --json
python3 -S examples/qwen_int8_block.py --input docs/qwen-int8-block-wide.json \
  --output int8-block-wide --json
```

**L5 scope.** [Block.count](../SafeTensors/BF16Block.lean) counts
disagreements against the *observed* octets. The kernel combines the two
little-endian BF16 bytes at each position, checks that the proposed peak
occurs and bounds every entry, and verifies the scale and zero point.
It checks the rounded intermediates, signed deployed byte and four
[per-policy precision obligations](../SafeTensors/BF16Policies.lean)
at every word. `QwenBlock.frequency` scans for half peaks.
`QwenBlock.changes` proves the three resulting counts with no frequency,
order or precision hypotheses. Python proposes the numerical results
from the bytes. Lean checks each proposed count and the indexed witnesses.
`leanchecker` and Nanoda replay the proofs. The [tests](../tests/int8_block.py)
bypass the input pin to confirm that Lean rejects a wrong observed byte
and a false difference count.

The [offline verifier](../examples/qwen_int8_block.py) accepts these two
pinned layouts and byte payloads. It checks a SHA-256 over the concatenated
BF16, I8, scale and zero fields. It separately binds the entire JSON to the
generated source, including whitespace. Only locally regenerated code runs.
Adding one newline to a verified input yields `certificate mismatch` and
exit 1. Exit 0 means success, 1 covers changed bytes or a rejected claim,
and 2 covers malformed input, layout, file or tool errors.

To regenerate the excerpts from the [pinned releases](../examples/int8_pins.py),
use the packages and local files in the full CPU instructions below. The
[capture script](../examples/capture_int8_block.py) verifies both file hashes,
compares the Safetensors bytes with the Rust reader and checks both ONNX
initializers against the parsed graph. It takes each column in input order
with a stride of 4,864 bytes and serializes the scalar scale and zero point
in little-endian form. These small excerpts contain unmodified numerical
values from the [Apache-2.0 Qwen source](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/LICENSE)
and its [community ONNX export](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/tree/22942cb7d7ba4cc81bb4673549ca4d4614469b5e).

```sh
python3 examples/capture_int8_block.py --source qwen-int8/model.safetensors \
  --onnx qwen-int8/model_int8.onnx --output int8-captures
cmp docs/qwen-int8-block.json int8-captures/qwen-int8-block.json
cmp docs/qwen-int8-block-wide.json int8-captures/qwen-int8-block-wide.json
```

The recorder also compared both complete 4,864 × 896 matrices with ORT's
Python quantizer. These deliberately selected rows contain every half peak
and every changed byte of the two matrices for these policies. This
full-matrix check, file provenance, JSON decoding and ONNX extraction
remain external measurements. The kernel proves address arithmetic at
the recorded offsets and the results for the two supplied rows. The
168-matrix report still has the assumptions described above.

## Full CPU reproduction

For the full CPU run use a little-endian machine, 12 GiB RAM and 6 GiB free disk. The measured run through both layouts and the interventions took 3 min 39 s on one host, with a peak process RSS of 5.6 GiB. Full proof replay takes additional time. Run from the repository root with fresh output folders.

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

If you saved the public certificate above, compare it directly to the two
freshly measured files. This requires byte-identical reports, including
metadata and formatting. A mismatch can reflect a different CPU execution
or a change to the data. Inspect both reports before accepting a new record.

```sh
python3 -S examples/qwen_int8_excerpt.py --inventory qwen-int8/observed.json \
  --decode int8-run/decoding.json --verify-lean int8-excerpt/PublishedINT8.lean \
  --exhaustive --json
```

Only `--fetch` uses the network for the model files. It verifies the [Apache-2.0 Qwen source](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/LICENSE) and [community graph and tokenizer](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/tree/22942cb7d7ba4cc81bb4673549ca4d4614469b5e) by revision, size and SHA-256 against [local pins](../examples/int8_pins.py). Allow 1,507,226,054 response bytes. Keep these files, extracted initializers, traces and proof sources private. You can supply existing files directly. For just the original graph use `--source` and `--onnx` alone.

The [24 permutation cycles](qwen-orders.json) reproduce the exact `perm.onnx` from [lean-quantization](https://github.com/shencebebetterme/lean-quantization/tree/main/examples/qwen). We checked the two serialized files byte for byte. The adapter checks the parsed node list, unchanged initializers and the added Gather edges. [Lean](../SafeTensors/BF16Order.lean) checks every moved byte, proves integer dot preservation with a common activation zero point and checks that no adjacent U8 × I8 pair can overflow signed 16-bit addition. The original has 715 exposed pairs. The repaired graph has zero. This property concerns the specified adjacent pairing before zero-point correction.

## What the source explains

| BF16 source | Count | Matching ONNX representation |
|---|---:|---|
| 168 projection matrices | 357,826,560 | I8, transposed, zero point 0 |
| One shared embedding and output table | 136,134,656 | U8, original orientation, zero point 128 |
| 121 vectors | 71,552 | exact F32 widening |

Write `P` for the maximum absolute value of a matrix. For I8 the scale is `RN32(P / 127)`. For U8 it is `RN32(2P / 255)`. Divide the widened BF16 value by the stored scale, round to binary32, round to an integer with nearest-even ties, shift by the zero point and clip. The native [matrix checker](../SafeTensors/BF16Matrix.lean) uses exact dyadic integers and a certified lookup table. The separate [ORT Python quantizer](https://github.com/microsoft/onnxruntime/blob/v1.24.4/onnxruntime/python/tools/quantization/quant_utils.py) agrees. This establishes one reproducing rule. Even changing the final ties to away-from-zero matches these signed bytes.

| Alternative on signed matrices | Changed bytes | Affected matrices |
|---|---:|---:|
| Remove both F32 roundings and use 127w/P | 130 | 12 |
| Divide by the stored scale in F64 | 316 | 41 |
| Multiply by a rounded F32 reciprocal | 102 | 18 |

[Boundary.different](../SafeTensors/BF16Boundary.lean) proves that two nonnegative approximations to `127|w|/P` with relative error at most 2⁻¹⁶ can disagree after nearest-even rounding only at **|w| = P/2**, between magnitudes 63 and 64. It assumes ordered BF16 magnitudes, positive peak coprime to 127 in units of 2⁻¹⁴⁹, exact zero and codes in range. For peak 254 and weight 1 the coprimality guard fails and another midpoint exists. The proof factors out the smaller BF16 grid spacing and uses `254 × 255 < 65536`.

All measured signed peaks pass. Exact integer comparisons on 652,675 distinct words counted per matrix bound the observed relative errors of F32 division, F64 division and reciprocal multiplication by 456, 226 and 558 units of 2⁻³² respectively. Of 1,075 half-peak occurrences, 826 remain ties after F32 division.

Given an OpenVINO recording from the companion [weights experiment](https://github.com/shencebebetterme/lean-quantization/tree/main/examples/reciprocal), run the following offline check.

```sh
python3 examples/qwen_int8_compiler.py --source qwen-int8/model.safetensors \
  --onnx qwen-int8/model_int8.onnx --record /path/to/ov.json --output int8-compiler
```

The adapter reconstructs whole output digests from sparse changes. [Lean](../SafeTensors/BF16Compiler.lean) rechecks each reported change against source coordinates and scale arithmetic. For the measured OpenVINO 2026.5.1 report, constant and dynamic QuantizeLinear changed 240 and 116 codes respectively. Divide and reciprocal routes changed 102 each. Every change was a half-peak crossing. Compiler execution and its hidden intermediate errors remain external.

## Follow one bit

At layer 0 `up_proj[4679,485]`, source byte 298,121,706 begins BF16 `0xbe0f`, exactly −0.1396484375. Peak 0.279296875 gives scale `0x3b102041` and quotient magnitude `0x427dffff`, one F32 step below 63.5. Export byte 162,572,708 is `0xc1` (−63). Using the ideal ratio gives `0xc0` (−64). In the repaired graph this is row 517 at byte 162,754,881. [Lean checks the arithmetic](../SafeTensors/BF16Impact.lean).

At input position 19, activation 143 and zero point 154 give a dot delta of +11, from −1,746 to −1,735. The gate and dynamic quantizer left just **one** changed byte among 189,696 codes, `[0,19,4679]` from 110 to 109. The next projection changed 843 of 896 outputs in that row. Replacing just this activation via ScatterND in either direction reproduced the opposite prefill's fingerprints for all 5,925,504 logits and 48 cache outputs.

ORT 1.24.4 CPU used four threads, graph optimizations off and the explicit system message “You are a helpful assistant.” Both layouts agreed on the full output digests at every step. We also compared all decision scores byte for byte. The local proof checks 50 paired strict choices over 151,936 tokens, **15,193,600** F32 values, plus 39 and 896 measured integer deltas. The model-to-history theorem assumes the recorded score functions. File parsing, ONNX binding, inference, interventions, recorder fidelity, hashes and native execution remain outside the Lean kernel. CPU dispatch may change numerical results.
