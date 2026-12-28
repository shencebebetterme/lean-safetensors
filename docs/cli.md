# Command-line contract

[README](../README.md) · [Verification and evidence](validation.md) · [awq-check --trace](#check-two-greedy-score-traces) · [awq-check observations](awq.md#observation-format) · [awq-check --matrix](layer.md#check-a-complete-exported-projection)

```text
safetensors-check [--json] [--list | --tensor NAME [--rows START COUNT] | --byte OFFSET] [--remote-size BYTES | --index [--shard-size FILE BYTES]...] [--] FILE...
```

- `--index` checks Hugging Face shard indices and all referenced files. Pass one `--shard-size FILE BYTES` per shard to use header captures with their reported remote lengths. See the [separate index schema and profile](shards.md). The rest of this page describes single-file and capture modes.
- Local mode reads the prefix and header of each regular file and obtains the complete size from file metadata. The CLI does not open network connections or load a tensor framework.
- `--remote-size BYTES` accepts exactly one local capture and supplies the full length of the remote object. Fetch the first eight bytes, interpret them as an unsigned little-endian length `N`, and reject lengths over 100,000,000 or longer than the available file. Keep the exact first `8 + N` bytes, including padding. Use an immutable version for both range requests and the size. The checker cannot confirm remote availability.
- `--list` adds tensors ordered by their payload intervals. `--tensor NAME` returns only the requested entry after validating the complete layout. Looking up a nonexistent name fails the file.
- `--rows START COUNT` selects consecutive first-axis rows of `--tensor NAME`. Available for files, captures and indices. The checker plans the range without reading its payload.
- `--byte OFFSET` resolves an absolute file byte in local or capture mode. It requires a single-file address space and cannot be combined with `--index`.
- `--json` produces a JSON object per input line of output, including failures. Each row has schema `lean-safetensors/v1`, the input `path`, `source` (`file` or `capture`) and `ok`. With no JSON flag, valid reports go to stdout and errors to stderr.
- `--` ends option processing. Use it before paths beginning with a hyphen. `--help` and `--version` are available as standalone commands.

Exit status `0` means all checks passed. Status `1` means at least one file or lookup failed. Other paths are still processed. Status `2` means invalid CLI arguments.

## Example

```sh
python3 examples/demo.py --output sample
.lake/build/bin/safetensors-check --json --tensor weight sample/valid.safetensors
```

The actual output is compact JSON Lines. Reformatted for readability,

```json
{
  "schema": "lean-safetensors/v1",
  "source": "file",
  "path": "sample/valid.safetensors",
  "ok": true,
  "file_bytes": 232,
  "header_bytes": 208,
  "data_bytes": 16,
  "requested_bytes": 216,
  "tensor_count": 3,
  "scalar_count": 1,
  "empty_count": 1,
  "tensors": [{
    "name": "weight",
    "dtype": "BF16",
    "shape": [2, 3],
    "data_offsets": [4, 16],
    "file_offsets": [220, 232],
    "byte_count": 12,
    "http_range": "bytes=220-231"
  }]
}
```

Summary counts always describe the whole file. `header_bytes` excludes the eight-byte size prefix and includes padding. `requested_bytes` includes both the prefix and header. It excludes any runtime read-ahead. Both offset pairs are half-open. `data_offsets` start at the beginning of tensor data. `file_offsets` start at the beginning of the file. HTTP ranges have an inclusive final byte. An empty tensor has `http_range` equal to JSON `null`.

Retain integer precision when integrating with runtimes that default to binary64 JSON numbers. Dimensions and offsets may exceed 2⁵³.

## First-axis row plans

For tensor shape `[d, ...]`, choose the zero-based, half-open interval `[START, START + COUNT)` on the first axis and take all coordinates along the other axes. For a vector, each row is one element. The strict bound is `START + COUNT ≤ d`. A request longer than the available rows fails. Scalars have no first axis.

Each argument takes 1 to 20 ASCII decimal digits and must fit an unsigned 64-bit integer. The sum is computed exactly. Missing, duplicate or malformed `--rows` arguments and using the option without `--tensor` give status `2`. A valid request syntax with a missing tensor, scalar or out-of-bounds interval gives status `1`.

```sh
.lake/build/bin/safetensors-check --json --tensor packed --rows 1 1 sample/packed.safetensors
```

Use **`tensors[0].rows.http_range`** for the planned request. The outer `tensors[0].http_range` still describes the whole tensor. For the [four-shard Hub example](hub.md#one-embedding-row), use `selected.rows.http_range` and `selected.shard`. Each offset is relative to the associated file or tensor, even when using a global index.

The example above adds this `rows` object to the original tensor record.

```json
{
  "start": 1,
  "count": 1,
  "bit_offsets": [12, 24],
  "bit_count": 12,
  "file_offsets": [81, 83],
  "byte_count": 2,
  "http_range": "bytes=81-82",
  "leading_bits": 4,
  "trailing_bits": 0
}
```

`bit_offsets` is the exact half-open interval in the packed stream, relative to the tensor's first bit. `file_offsets` is the smallest enclosing half-open byte interval measured from the start of the file. `http_range` uses an inclusive last byte. The 4 leading bits of byte 81 in this F6 example belong to row 0. A decoder should skip `leading_bits`, consume `bit_count` and ignore `trailing_bits`. Each skip is between 0 and 7 and

```text
8 × byte_count = leading_bits + bit_count + trailing_bits
```

The plan describes bit positions. Decoding the actual numeric representation remains the caller's responsibility. Packed neighbors can appear at either end. Avoid treating a rounded byte range as an independently encoded row.

If `COUNT = 0` or any dimension is zero, a legal selection has no bits. Both `http_range` and `file_offsets` are null. The two bit offsets coincide, and the bit, byte and skip counts are zero. `START = d` is allowed only with `COUNT = 0`. For example, `--rows 1 0` on the F6 sample retains `bit_offsets: [12,12]` and requests no bytes. The [comparison notes](validation.md#row-planning-tests) cover the upstream slicing policy.

## From storage offset to row-major index

A damaged storage block can be associated with a specific tensor without loading its values. With the demo files above, run

```sh
.lake/build/bin/safetensors-check --json --byte 81 sample/packed.safetensors
```

This file contains four 6-bit elements in three bytes, with data starting at file byte 80. The middle byte straddles two elements. The single matching descriptor appears in `tensors` and `byte_lookup` contains

```json
{
  "file_offset": 81,
  "tensor_byte": 1,
  "first": {"indices": [0, 1], "linear": 1, "bit": 2},
  "last": {"indices": [1, 0], "linear": 2, "bit": 3}
}
```

The offsets count positions in the contiguous packed stream, starting at zero. They describe layout only and assign no numeric significance to bits. The [inverse-index proofs](../SafeTensors/Locate.lean) show that every payload byte has an owner, no header byte has one, and decoding then re-encoding a location reconstructs the original position.

## Error codes

Every failure includes `code` and `message`. Count mismatches include `expected` and `actual`. Layout errors involving a specific weight include `tensor`.

| Codes | Meaning |
|---|---|
| `io`, `not_regular`, `changed` | A regular file could not be read consistently |
| `short_prefix`, `oversized`, `short_header`, `capture_length` | Prefix, header or capture length failed |
| `invalid_utf8`, `header` | UTF-8, JSON, schema, dtype, duplicate-key or numeric syntax error |
| `gap`, `overlap`, `reversed` | Bad interval placement or order |
| `shape_overflow`, `bit_overflow`, `unaligned`, `wrong_size` | Declared shape and dtype cannot describe the span |
| `truncated`, `trailing` | The final tensor boundary differs from the payload size |
| `outside_payload` | The requested absolute byte lies in the prefix or header, or past the payload |
| `missing_tensor` | The selected tensor name was absent |
| `scalar_rows` | A scalar has no first axis, including for a zero-row query |
| `rows_out_of_bounds` | The requested end exceeds `axis_size` on the first axis |

The first failing condition determines the diagnostic. An invalid file can have several defects.

## Check two greedy score traces

`awq-check --trace [--] FILE` takes one regular Safetensors file, at most 64,000,000 bytes including a header of at most 64,000 bytes. Use `--` before a path starting with a hyphen. Supply exactly the following four tensors. Let `s` be the number of generated steps (1–48) and `v` the vocabulary size (2–152,064).

| Name | Dtype and shape | Meaning |
|---|---|---|
| `runtime` | F32 `[s,v]` | Scores at each recorded prefix in the exported runtime |
| `reference` | F32 `[s,v]` | Independently computed scores on those same prefixes |
| `tokens` | U32 `[s,1]` | Zero-based ID of the strict winner in both rows |
| `runners` | U32 `[s,1]` | Zero-based ID of any highest scoring runtime alternative |

Both score rows must be finite. A tie for first place fails. Qwen stop IDs 151,645 and 151,643 may appear in `tokens` only at the final step. The checker reports whether the last step reached either ID. Other stop policies require a separate interpretation of `complete`. The file contains no prompts or model identity. Binding it to a model, a tokenizer, identical prefixes and actual executions is the caller’s responsibility.

Using [the test dependencies](../tests/requirements.txt), create a two-row example.

```sh
python3 - <<'PY'
import numpy as np
from safetensors.numpy import save_file
save_file({
    "runtime": np.array([[2, 1, 1], [4, 2, 0]], dtype="<f4"),
    "reference": np.array([[1.75, 1, 1], [4, 2, 1]], dtype="<f4"),
    "tokens": np.array([[0], [0]], dtype="<u4"),
    "runners": np.array([[1], [1]], dtype="<u4"),
}, "scores.safetensors")
PY
.lake/build/bin/awq-check --trace scores.safetensors
```

JSON success (exit 0) includes `ok`, `shape`, `checked_pairs`, `complete`, `stable_steps` and `records`. Here all six pairs agree on two winning choices and `complete` is false. Only the first choice meets the sufficient bound for stability. Each record includes `token`, `runner` and unsigned F32 bit patterns `runtime_bits`, `runner_bits` and `reference_bits` for the runtime winner, runtime runner-up and reference winner.

`margin_units` is the runtime gap between first and second. `max_error_units` is the largest absolute runtime/reference difference over the entire row. Both are **integers in units of 2⁻¹⁴⁹**. Use a JSON reader with arbitrary precision integers. `stable` is true exactly when the gap exceeds twice the measured error. Equality gives false even if the two observed winners coincide. [The path theorem](../SafeTensors/AWQGeneration.lean) describes the resulting guarantee under a uniform bound at each recorded prefix.

A rejected file returns JSON with `ok: false` and `message`, and exits 1. Usage errors exit 2. See [the full Qwen run](generation.md) for paired traces and independent proof replay.

## Replay the bundled score comparisons

After `lake build`, `python3 -S examples/qwen_excerpt.py --json` writes a single `lean-safetensors/qwen-excerpt-v1` object to stdout. Replay diagnostics go to stderr. `--output DIR` also retains a generated Lean module and the JSON audit in a new directory. The command uses two scalar reports shipped here and runs offline. It reads no checkpoint payload.

In the bundled experiment, `histories` is 29, `complete` is 21 and `steps` is 413. The `comparisons` field counts 22 baseline/control pairs. Of these, `equal` counts ten matching ID lists and `reversals` describes twelve first-token changes. `pairwise_score_words` is 96. `normalized_gap_checks` counts eight RMS-normalized gaps checked from the reported integer aggregates. The [excerpt proof](generation.md#replay-the-public-evidence) concerns two candidates at a time. Use `awq-check --trace` above for complete vocabulary rows.
