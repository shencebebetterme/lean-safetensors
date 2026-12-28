# lean-safetensors

[中文说明](README.zh-CN.md) · [Verification and evidence](docs/validation.md) · [CLI contract](docs/cli.md)

**Check a checkpoint before loading its weights.** Give the Lean executable a local Safetensors file or a captured header and the full object size. It detects overlapping ranges, gaps, invalid shapes and incomplete downloads. It can also produce the HTTP byte range for one tensor.

In the included example, **96 bytes describe a 64 GiB payload**. The checker uses those bytes and the supplied file length to validate the layout. It never needs a GPU, tensor framework or a scan of the payload.

## Run the demo

With [Elan](https://github.com/leanprover/elan) installed, Lake selects Lean 4.35.0. The project has no external Lake dependencies. Only the demo and tests use Python.

```sh
lake build
python3 examples/demo.py
```

The demo generates all its inputs locally. It reports, among other results,

```text
"weight"  BF16 [2, 3]  payload=[4, 16)  file=[220, 232)  bytes=220-231
truncated.safetensors [truncated] payload requires 16 bytes but only 15 are present
overlap.safetensors [overlap] "weight" starts at 3, before the preceding end 4
```

## Use it in a model registry

```sh
check=.lake/build/bin/safetensors-check
"$check" --json -- ./incoming/*.safetensors
"$check" --tensor model.embed_tokens.weight model.safetensors
"$check" --json --list --remote-size 68719476832 sample/remote.header
```

Use `python3 examples/demo.py --output sample` to keep the example inputs, including `sample/remote.header`. A capture contains the eight-byte prefix and exactly the declared JSON region. The remote length must come from the same immutable object version.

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
| Can I use a range with an inclusive end? | [`Inspection.absolute_range`](SafeTensors/File.lean) and [`no_range_iff_empty`](SafeTensors/Access.lean) |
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
python3 scripts/io_probe.py       # optional Linux read-volume measurement with strace
```

The pinned comparison checks **1,783 shared-profile decisions** and **1,175 tensor byte ranges**. It reports six intentional JSON-policy differences separately. The [evidence notes](docs/validation.md) spell out the generated corpus, sparse-file measurements and proof boundaries.
