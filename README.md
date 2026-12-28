# lean-safetensors

[中文说明](README.zh-CN.md) · [Public checkpoints](docs/hub.md) · [Sharded models](docs/shards.md) · [Verification and evidence](docs/validation.md) · [CLI contract](docs/cli.md)

**Check a checkpoint before loading its weights.** Give the Lean executable a local Safetensors file or a captured header and the full object size. It detects overlapping ranges, gaps, invalid shapes and incomplete downloads. It can plan an HTTP byte range for one tensor or a few rows, and trace a file offset back to the affected elements.

A [field check on Qwen2.5-7B-Instruct](docs/shards.md) matched **339 weights across four shards**. It used **66,616 bytes** of index, prefixes and headers plus the reported lengths of 15.23 GB of files. No model weights, GPU or tensor runtime were needed. The checker verifies layout and ownership. It cannot detect changed weight values.

[Save the metadata once](docs/hub.md#check-once-online-and-replay-offline) with `--save-headers qwen.headers.json`. Use `--from-headers qwen.headers.json` to replay the full layout and plan new ranges without a network connection.

[Generate a Lean certificate for a model release](docs/certificates.md). The local command accepts a Hugging Face sharded export. The Qwen example also proves the minimal request and byte ownership for every one of the 152,064 embedding rows.

![Four Qwen2.5-7B-Instruct shards total 15.23 GB. The 339 layout entries and index take 66,616 bytes to check.](docs/qwen-shards.svg)

## Run the demo

With [Elan](https://github.com/leanprover/elan) installed, Lake selects Lean 4.35.0. The project has no external Lake dependencies. Only the demo and tests use Python.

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

The executable calls the same `validate` function that occurs in this theorem.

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
| Can I reconstruct framed bytes and packed tensor slices? | [Framing round trips](SafeTensors/Frame.lean) and [payload round trips](SafeTensors/Payload.lean) |

**Scope.** The layout proof begins with decoded descriptors. JSON decoding, I/O, native compilation and correspondence with upstream Rust are tested assumptions. The checker accepts all 22 dtype tags of the [0.8.0 reference reader](https://github.com/safetensors/safetensors/blob/v0.8.0/safetensors/src/tensor.rs) and enforces a [strict JSON profile](docs/validation.md). It cannot detect changed tensor values, prove authenticity or validate a model's expected architecture.

## Reproduce the evidence

```sh
scripts/check.sh --lean           # build, Lean examples, axiom audit and kernel replay
scripts/check.sh                  # also run CLI tests and demo with standard Python
python3 -m venv .venv             # Python 3.11+ for the pinned numerical dependency
. .venv/bin/activate
python3 -m pip install -r tests/requirements.txt
scripts/check.sh --all            # include comparison to the Rust-backed Python package
python3 scripts/replay.py         # independent Nanoda proof replay
python3 tests/hub.py              # offline range and pinned example tests
python3 scripts/io_probe.py       # optional Linux read-volume measurement with strace
```

The pinned comparison checks **1,783 shared-profile decisions** and **1,175 tensor byte ranges**. It reports six intentional JSON-policy differences separately. The row tests enumerate 30,528 requests on tiny layouts and compare 280 slices directly with Rust and NumPy. Five Hugging Face split plans check 170 tensor ranges in 49 generated shards. The [evidence notes](docs/validation.md) explain the corpora, empty-slice policy, sparse-file measurements and proof boundaries.
