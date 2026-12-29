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

## Check a BF16 export and an optional row repair

```sh
.lake/build/bin/bf16-check [--repair] [--] source.safetensors observations.safetensors
```

Use two local files with little-endian contiguous fields. This command reads both files in full and checks their layouts. It opens no network connections. The source must consist of 1–512 nonempty BF16 vectors and matrices. For each source name `X`, put the following tensors in the observations file. Extra tensors are rejected.

| BF16 source | Required observations |
|---|---|
| Vector `[N]` | `X.F32` of type F32 and shape `[N]`, including the exact zero sign |
| Signed projection `[N,K]` | `X.B` of type I8 and shape `[K,N]`, `X.scale` F32 scalar, `X.zero` I8 scalar, `X.peak` U32 `[2]` |
| Unsigned table `[N,K]` | `X.B` of type U8 and shape `[N,K]`, `X.scale` F32 scalar, `X.zero` U8 scalar, `X.peak` U32 `[2]` |
| Each signed projection with `--repair` | Also `X.order` I64 `[K]` and `X.reordered` I8 `[K,N]` |

`X.peak` gives any zero-based `[output,input]` coordinate attaining the maximum absolute source value `P`. The scanner checks that it occurs and no larger magnitude occurs. The profile requires finite values, a positive peak, an even input width on signed matrices and a positive finite scale. It rounds `2P/254` or `2P/255` to binary32 for I8 or U8 respectively, rounds each value divided by that scale to binary32, then rounds to an integer. Every rounding uses nearest with ties to even. I8 uses zero point 0 and requires magnitudes at most 127. U8 adds 128 and clips to [0,255].

`ideal_differences` counts cells whose output byte would change if both intermediate binary32 roundings were removed. In the signed profile the checker additionally requires each such difference to be a half-peak value with magnitude 63 in the graph and 64 under the exact ratio. A different case triggers a failure. The check asserts no universal restriction on other quantizers.

With `--repair` there must be a signed matrix. Every order must be a permutation. Every new row must equal the original row specified by its order. For each column the sum of the signed weights in any adjacent pair of rows starting at an even row must lie in [−128,128]. This last test is equivalent to avoiding signed 16-bit saturation of the raw two-product sum for **every** pair of unsigned activation bytes. It precedes zero-point correction.

The checker caps both files at 1,100,000,000 bytes each and each header at 2,000,000 bytes. `N` is at most 200,000, `K` at most 8,192 and each matrix at most 150,000,000 elements. The output is one JSON object. A valid object includes `rows`, `repair` and `projections`. Scale and peak fields are unsigned bit patterns. Exit codes are 0 for success, 1 for a file or conversion error and 2 for usage errors.

The [reader](../Bf16Check.lean) and [matrix proof](../SafeTensors/BF16Matrix.lean) operate on supplied fields. The caller must bind the observations to the intended graph, including the activation Gather. Use trusted, immutable inputs and keep observations private. They include model weights.

## Check BF16 rounding policies across the entire magnitude range

```sh
.lake/build/bin/bf16-check --policies 16015 990912577
python3 -S examples/qwen_int8_excerpt.py --json --exhaustive
```

The native command takes 1–168 distinct pairs of decimal BF16 peak and F32
scale bit patterns. Each pair must satisfy the signed [summary profile](../SafeTensors/BF16Half.lean).
It checks the precision and rounding conditions of all four policies at every
magnitude from zero through each peak. The example covers 16,016 magnitudes,
including zero. The result includes `pairs`, `magnitudes` and `signed_words`.
A failed precision check, duplicate pair or unsupported scale exits 1.
Malformed arguments exit 2.

The second command deduplicates the 168 observed rows and runs the native
scan alongside the [public certificate](int8.md#verify-a-saved-certificate).
Use `--inventory PATH` and `--decode PATH` to select reports, `--output DIR`
to save a certificate or `--verify-lean FILE` to compare one against both
inputs and replay the regenerated source. The proof checks byte-change
counts under the recorded peak and frequency assumptions. The scan does
not read the model or establish the observed frequencies.
