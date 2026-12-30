# Lean Safetensors

Inspect Safetensors headers before downloading weights, then check parameter sharing or trace a conversion to its first changed token.

[中文说明](README.zh-CN.md) · [Tied weights](docs/ties.md) · [Header checks](#check-a-checkpoint-before-loading-its-weights) · [LeanFactory](https://github.com/shencebebetterme/LeanFactory)

> **Both PyTorch models read the same 16 initial values and returned loss 74. One applied weight decay twice.**

Before resuming training, check whether the embedding and output head still refer to the same `Parameter`. Here both models passed `safetensors.torch.load_model` with `strict=True`, even though one optimizer saw two parameters sharing the same bytes.

## Strict loading passed, then all eight weights diverged

Run the [offline checker](scripts/ties.py) at the repository root with Lean 4.35.0 and Python 3.11+ (standard library only). Each CPU recording contains the same 168-byte checkpoint.

```sh
lake build SafeTensors.Ties
out=$(mktemp -d)
python3 -S scripts/ties.py examples/ties/tied.json \
  --write "$out/Tied.lean"
python3 -S scripts/ties.py examples/ties/tied.json \
  --verify "$out/Tied.lean"

# Counterexample, expected exit 1
python3 -S scripts/ties.py examples/ties/split.json \
  --write "$out/Split.lean"
```

| CPU recording | Parameters before → after loading | Different gradients by name | Different cells after SGD | Exit |
|---|---:|---:|---:|---:|
| [Same parameter](examples/ties/tied.json) | 1 → 1 | 0 / 16 | 0 / 8 | `0` |
| [Two parameters, shared storage](examples/ties/split.json) | 1 → 2 | 14 / 16 | **8 / 8** | `1` |

The last command saves a refusal certificate. With `observed: true`, both runs are internally consistent. The report flags `parameter_identity` and counts eight differing cells in `update_differences`. Exit `2` indicates an input, file or verification error.

The [control model](scripts/capture_ties.py) deliberately wraps the same storage in a new parameter. With learning rate 1/8 and weight decay 1/16, SGD visits each cell twice. To restore tying, assign `lm_head.weight = embedding.weight` before constructing the optimizer and confirm that it lists the object once.

[Lean](SafeTensors/Ties.lean) checks the file and recomputes each run’s linear loss, gradients and SGD step separately. When the head offset and sharing relationship agree, both models retain identical views for any number of steps under the same deterministic gradient and pointwise update rules. This two-view model uses exact arithmetic and trusts recorded identities, tensor values and optimizer order.

[Replay five cases or capture your own](docs/ties.md), including a shifted row window that even the recorded gradients and SGD update miss. Recapture requires PyTorch and Safetensors.

## Other ways to check a checkpoint

The three native Lean executables use the standard library. Run `lake build` to build them all.

| Task | Tool | Guide |
|---|---|---|
| Validate headers and plan minimal byte ranges | `safetensors-check` | [CLI](docs/cli.md) · [Verification](docs/validation.md) |
| Trace BF16 weights through original and reordered INT8 graphs | `bf16-check` | [BF16 → INT8](docs/int8.md) |
| Compare AWQ weights with packed ONNX Runtime buffers and check recorded token choices | `awq-check` | [Conversion](docs/awq.md) · [First layer](docs/layer.md) · [Full generation](docs/generation.md) |

[Replay a proof](https://github.com/shencebebetterme/LeanFactory/blob/main/PROJECTS.md#lean-safetensors)

## Check a checkpoint before loading its weights

Give `safetensors-check` a local Safetensors file or a captured header and the full object size. It detects overlapping ranges, gaps, invalid shapes and incomplete downloads. It can plan an HTTP byte range for one tensor or a few rows, and trace a file offset back to the affected elements.

A [field check on Qwen2.5-7B-Instruct](docs/shards.md) matched **339 weights across four shards**. It used **66,616 bytes** of index, prefixes and headers plus the reported lengths of 15.23 GB of files. No model weights, GPU or tensor runtime were needed. The header-only checker verifies layout and ownership. It cannot detect changed weight values.

[Save the metadata once](docs/hub.md#check-once-online-and-replay-offline) with `--save-headers qwen.headers.json`. Use `--from-headers qwen.headers.json` to replay the full layout and plan new ranges without a network connection.

[Generate a Lean certificate for a model release](docs/certificates.md). The local command accepts a Hugging Face sharded export. The Qwen example also proves the minimal request and byte ownership for every one of the 152,064 embedding rows.

[Metadata reads by shard](docs/qwen-shards.svg)

## One rounding bit changed the first token

For [Qwen2.5-0.5B-Instruct](docs/int8.md), we reproduced the exported representations of **all 494,032,768 source parameters**. Using an exact ratio in place of two F32 roundings changes 130 projection bytes. Changing just one selected byte from −63 to −64 changed one of 189,696 intermediate activation codes and the first generated token. Reversing that activation recovered all prefill logit and KV fingerprints.

[Replay the published evidence](docs/int8.md#reproduce) with `lake build` and `python3 -S examples/qwen_int8_excerpt.py --json`. The larger local experiment checks 168 real matrices against both graph layouts, then replays strict choices over 15,193,600 recorded scores. The proof assumes recorded measurements. The [OpenVINO check](docs/qwen-compiler.json) independently locates every reported compiler discrepancy at a half-peak source weight.

[Verify a saved INT8 certificate](docs/int8.md#verify-a-saved-certificate)
against the exact matrix inventory and CPU recording. The
[counting proof](SafeTensors/BF16Policies.lean) derives all three signed-byte
difference counts from the supplied half-peak frequencies and per-policy
precision conditions. A changed input byte invalidates the saved certificate.

[Verify two complete Qwen rows from their bytes](docs/int8.md#prove-counts-from-row-bytes).
Run `python3 -S examples/qwen_int8_block.py --json` for layer 21. The kernel
checks all 896 source words against the ONNX column and proves that the
exact ratio, F64 division and F32 reciprocal multiplication change 3, 0 and
3 bytes. A second row from layer 0 changes 0, 1 and 0 bytes. Each proof
derives its peak, half-peak frequency and precision bounds from the supplied row.

[One deliberately altered capture](examples/qwen-bad-activation.json) changes just the first
down-projection input to zero, leaving its claimed INT8 code untouched. Run
`python3 -S examples/qwen_int8_excerpt.py --json --decode examples/qwen-bad-activation.json`.
Lean refutes the claim. The CLI returns 1 with `activation_mismatch (before)`.

## A conversion error changed a train time

We exported all **28 layers** of [Qwen2.5-7B-Instruct-AWQ](docs/generation.md) and ran greedy decoding on CPU. A control skipped the required channel permutation in the first query projection. On three prompts the original and altered graphs produced the same token sequences, including “The capital of France is Paris.” A translation request exposed the error.

[Compare the two translations](docs/qwen-generation.svg)

The native Lean checker matched **6,525,288,448 coefficients** across all 196 ONNX Runtime `MatMulNBits` projections. It rejected the altered conversion before inference. In a [separate control](docs/generation.md#can-a-single-bit-matter), a single changed bit in the last layer affected one coefficient and changed the first generated word.

[Inspect the one-bit change and the first token](docs/qwen-bits.svg)

ONNX Runtime and an independent Transformers implementation agreed on all **413 choices** across 29 runs. Twenty-one reached an end token and eight stopped at the length cap. Lean and Nanoda checked the winners against all **125,604,864 recorded scores**. The proof takes the recorded values as inputs. Model execution, graph construction and recording remain outside the kernel. These deliberately selected controls test exporter correctness and provide no estimate of ordinary model quality.

**Replay the public evidence without model weights.** With [Elan](https://github.com/leanprover/elan) installed, the following commands use only the Lean toolchain, this repository and the Python standard library.

```sh
lake build
python3 -S examples/qwen_excerpt.py
```

This [offline check](docs/generation.md#replay-the-public-evidence) compares all 22 baseline/control pairs, rechecks 96 published F32 scores for the competing tokens and proves the two single-bit matrix formulas under explicit hypotheses. In both bit controls, [all eight measured score gaps](docs/generation.md#the-score-gap-after-rmsnorm) were within 0.0001 of the exact normalized readout on recorded ORT hidden values. The full vocabulary requires the larger run below.

[Reproduce the full run](docs/generation.md#reproduce-on-cpu) with a pinned 5.58 GB checkpoint, [inspect the measured outputs](docs/qwen-generation.json) or [check your own score traces](docs/cli.md#check-two-greedy-score-traces) locally. The smaller experiments below use a fraction of the model.

## A valid graph can still get the query wrong

On [Qwen2.5-7B-Instruct-AWQ](docs/layer.md), we deliberately skipped a channel permutation in the query projection. Both graphs loaded and ran. On the four tokens of `Lean verifies AI.`, the first token’s query at output 509 changed from **+20.922 to −19.770**. A [one-token test](docs/layer.md#which-regression-test-catches-the-error) changed 2,688 query components and **zero** final hidden values. With two tokens the second hidden vector changed in all 3,584 positions.

[Compare the two attention patterns](docs/qwen-layer.svg)

The [complete first-layer run](docs/layer.md) uses real embeddings, RMSNorm, rotary positions, grouped-query attention and an MLP. The native Lean checker accepted **233,046,016 coefficients** across seven correctly converted projections and rejected the control before inference. Lean and Nanoda separately replayed the sign flip for one measured 3,584-term query including bias. The two recorded CPU values are each within 10⁻⁴ of their own exact result. The rest of this layer is tested numerically against [NumPy](docs/qwen-layer.json) and the [Transformers Qwen2DecoderLayer](docs/qwen-transformers.json).

With [Elan](https://github.com/leanprover/elan) and Python 3.11–3.13, choose a [small group experiment](docs/awq.md) or a [complete layer](docs/layer.md). Both optional runs download real [Apache-licensed Qwen weights](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ/blob/b25037543e9394b818fdfca67ab2a00ecc7dd641/LICENSE). The output folders include original and repacked weight data. The [standard-library demo](#run-the-demo) uses synthetic files.

```sh
lake build
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install --only-binary=:all: -r tests/requirements.txt

# 384,207 response bytes. One complete 128 × 3,584 input group.
python3 examples/awq.py qwen7b --output awq-run
.lake/build/bin/awq-check awq-run/observations.safetensors

# 128,304,428 response bytes. Four real token rows and all 26 layer tensors.
python3 examples/awq_layer.py qwen7b --output awq-layer
.lake/build/bin/awq-check --matrix awq-layer/q_proj.safetensors
```

Already have an exporter? [Check a complete packed projection](docs/layer.md#check-a-complete-exported-projection) or [compare one group](docs/awq.md#check-your-own-export) from a local single-file or sharded checkpoint. These commands inspect supplied ONNX initializers without executing the candidate graph. The layer experiment uses F32 activations on CPU. It establishes no quality or throughput claim for a full language model.


## Run the demo

With [Elan](https://github.com/leanprover/elan) installed, Lake selects Lean 4.35.0. The project has no external Lake dependencies. The adapters, examples and tests use Python.

```sh
lake build
python3 examples/demo.py
```

The demo builds local examples, including a 96-byte header capture for a simulated 64 GiB payload. It reports these results among others.

```text
"weight"  BF16 [2, 3]  payload=[4, 16)  file=[220, 232)  bytes=220-231
misplaced.index.json [wrong_shard] "bias" belongs in "model-00002-of-00002.safetensors" but is in "model-00001-of-00002.safetensors"
truncated.safetensors [truncated] payload requires 16 bytes but only 15 are present
overlap.safetensors [overlap] "weight" starts at 3, before the preceding end 4
```

## Plan one embedding lookup

The [pinned Qwen checkpoint](docs/hub.md) stores `model.embed_tokens.weight` as a **1,089,994,752-byte** BF16 matrix. To locate zero-based row 42, run

```sh
python3 examples/hub.py qwen7b --tensor model.embed_tokens.weight --rows 42 1
```

The [Hub adapter](examples/hub.py) checks the index and all four headers. In shard 1, `selected.rows.http_range` gives **`bytes=310432-317599`**. Those 7,168 bytes cover all 3,584 elements of the row. The command prints the plan and leaves the payload on the server.

Lean proves that **every byte in this range contains a bit from a selected element**. For F4 and F6, a boundary byte can also contain bits of a neighboring row. The [row plan](docs/cli.md#first-axis-row-plans) reports exactly how many bits to skip at each end. A selection with zero bits needs no request.

## Use it in a model registry

```sh
check=.lake/build/bin/safetensors-check
python3 examples/certify.py --index ./incoming/model.safetensors.index.json --output checked-release
"$check" --json -- ./incoming/*.safetensors
"$check" --tensor model.embed_tokens.weight model.safetensors
"$check" --tensor packed --rows 1 1 sample/packed.safetensors
"$check" --byte 81 sample/packed.safetensors
"$check" --index --json --tensor weight sample/model.safetensors.index.json
"$check" --json --list --remote-size 68719476832 sample/remote.header
```

Use `python3 examples/demo.py --output sample` to keep the example inputs, including `sample/remote.header`. A capture contains the eight-byte prefix and exactly the declared JSON region. The remote length must come from the same immutable object version.

If a storage error points at a byte offset, `--byte` reports the owning tensor and the row-major coordinates at both ends of that byte. Byte 81 of the packed example spans the last four bits of element `[0, 1]` and the first four bits of `[1, 0]`.

The JSON mode emits one result per file. A rejected file or a missing tensor makes the process exit with status `1`. Empty tensors have `http_range: null`. [Usage, error codes and output schema](docs/cli.md) cover integration details.

## What Lean proves

The layout executable calls the same `validate` function that occurs in this theorem.

```lean
theorem validate_iff (xs : List Tensor) (dataBytes : Nat) :
    validate xs dataBytes = none ↔ Layout 0 dataBytes xs
```

The checker sorts by both offsets and scans once. The specification quantifies over **all pairs of descriptors and every payload byte**, independently of input order. A successful `Inspection` carries the proof for its descriptors and recorded length.

| Engineering question | Lean result |
|---|---|
| Are shape, dtype and extent consistent, including 4- and 6-bit packing? | [`checkSize_iff` and `validate_iff`](SafeTensors/Check.lean) |
| Does each payload byte belong to exactly one tensor occurrence? | [`unique_owner`](SafeTensors/Access.lean) |
| Can a valid multidimensional index cross the file boundary? | [`Inspection.absolute_element`](SafeTensors/File.lean) covers every bit of a row-major element |
| Does a byte lookup invert the tensor indexing calculation? | [`Inspection.locate_file_bit` and `Tensor.locateBit_inverse`](SafeTensors/Locate.lean) |
| Can I use a range with an inclusive end? | [`Inspection.absolute_range`](SafeTensors/File.lean) and [`no_range_iff_empty`](SafeTensors/Access.lean) |
| Which bytes are necessary and sufficient to load specific rows? | [`Inspection.row_range`, `row_byte_iff` and `Shards.row_owners`](SafeTensors/Rows.lean) |
| Are all weights in the shards named by the index, with no duplicates or extras? | [`Shards.validateIndex_iff`, `declared_iff_present` and `total_size`](SafeTensors/Index.lean) |
| Does a complete AWQ conversion preserve exact dot products? | [`Matrix.projection` and `Matrix.zero_pair`](SafeTensors/AWQMatrix.lean) |
| Which mistakes can tests of selected columns miss? | [`universal_columns`, `harmless_iff` and `errors_bound`](SafeTensors/AWQOrder.lean) |
| How close are two CPU results to their exact query projections? | [Recorded input bits and exact sums](SafeTensors/AWQActivation.lean) and the [concrete certificate](docs/layer.md#which-results-have-proofs) |
| How can one byte change an entire projection? | [Exact difference between the source matrix and a changed initializer](SafeTensors/AWQBitMatrix.lean) |
| Can a single misread digit reverse two candidates? | [Exact projection and readout deltas](SafeTensors/AWQBitChange.lean) |
| Which token choices survive a bounded score perturbation? | [`Trace.robustPath`](SafeTensors/AWQGeneration.lean) and [packed score certificates](SafeTensors/AWQPacked.lean) |
| Can I reconstruct framed bytes and packed tensor slices? | [Framing round trips](SafeTensors/Frame.lean) and [payload round trips](SafeTensors/Payload.lean) |

**Scope.** The layout proof begins with decoded descriptors. JSON decoding, I/O, native compilation and correspondence with upstream Rust are tested assumptions. The checker accepts all 22 dtype tags of the [0.8.0 reference reader](https://github.com/safetensors/safetensors/blob/v0.8.0/safetensors/src/tensor.rs) and enforces a [strict JSON profile](docs/validation.md). This header-only path cannot detect changed tensor values, prove authenticity or validate a model's expected architecture.

## Reproduce the evidence

```sh
scripts/check.sh --lean           # build, Lean examples, axiom audit and kernel replay
scripts/check.sh                  # also run CLI tests and demo with standard Python
python3 -m venv .venv             # Python 3.11+ for the pinned numerical dependency
. .venv/bin/activate
python3 -m pip install -r tests/requirements.txt
scripts/check.sh --all            # Rust comparisons, AWQ probes and a synthetic decoder
python3 scripts/replay.py         # independent Nanoda proof replay
python3 tests/hub.py              # offline range and pinned example tests
python3 scripts/io_probe.py       # optional Linux read-volume measurement with strace
```

The pinned comparison checks **1,783 shared-profile decisions** and **1,175 tensor byte ranges**. It reports six intentional JSON-policy differences separately. The row tests enumerate 30,528 requests on tiny layouts and compare 280 slices directly with Rust and NumPy. Five Hugging Face split plans check 170 tensor ranges in 49 generated shards. The [evidence notes](docs/validation.md) explain the corpora, empty-slice policy, sparse-file measurements and proof boundaries.
