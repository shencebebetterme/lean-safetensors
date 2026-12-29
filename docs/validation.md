# Validation and scope

[README](../README.md) · [CLI contract](cli.md)

## The model and the implementation

The profile follows the [Safetensors format description](https://github.com/safetensors/safetensors/blob/v0.8.0/README.md#format) and the [Rust 0.8.0 tag](https://github.com/safetensors/safetensors/tree/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6) on a 64-bit host. Lengths and offsets in Lean are unbounded natural numbers. Overflow is an explicit rejection condition.

| Format rule | Lean artifact |
|---|---|
| Eight-byte little-endian length, UTF-8 header, payload | [`Frame.lean`](../SafeTensors/Frame.lean) proves both little-endian round trips, reversibility of frame boundaries and exact length-prefix decoding. The bytes of the JSON region remain opaque in these theorems. |
| [22 dtype tags and widths](https://github.com/safetensors/safetensors/blob/v0.8.0/safetensors/src/tensor.rs#L810-L890) | [`DType`](../SafeTensors/Model.lean) proves tag round trips and positive bit widths. |
| [Layout arithmetic](https://github.com/safetensors/safetensors/blob/v0.8.0/safetensors/src/tensor.rs#L626-L664) | [`product?_iff`](../SafeTensors/Model.lean) relates the short-circuit multiplier to all shape-prefix products. `checkSize_iff` checks bit count, byte alignment and exact extent. |
| Unordered JSON entries | [`validate_iff` and `validate_perm`](../SafeTensors/Check.lean) give acceptance equivalence to `Layout` and invariance under permutation. The first reported error may depend on tie order. |
| Byte ownership and indexing | [`unique_owner`](../SafeTensors/Access.lean) counts descriptor occurrences. `element_access` bounds the containing byte of each bit of each legal row-major element. |
| Reverse indexing | [`coordinates_spec`, `Index.coordinates_rowMajor` and `Inspection.locate_file_bit`](../SafeTensors/Locate.lean) prove row-major coordinate round trips and reconstruct an absolute packed bit address. |
| Inclusive range for a nonempty tensor | [`Inspection.absolute_range`](../SafeTensors/File.lean) proves both endpoints lie in the file and the range spans precisely the declared number of bits. |
| Selecting first-axis rows | [`Tensor.selectRows_iff`, `selectRows_bits` and `selectRows_empty_iff`](../SafeTensors/Rows.lean) prove exact acceptance, bit coverage in both directions and the no-request condition. |
| Minimum byte range for those rows | [`Inspection.row_range`, `row_byte_iff`, `BitSpan.trim_spec` and `Shards.row_owners`](../SafeTensors/Rows.lean) prove minimality, per-byte necessity, both residual bit offsets and shard ownership. |
| Encoding payloads | [`validate_pack`, `unpack_pack` and `pack_unpack`](../SafeTensors/Payload.lean) cover arbitrary lists of tensor slices. The reverse direction assumes an accepted layout and returns descriptors in physical order. |

The list-based payload codec is a specification and reference implementation. It is separate from the header-only CLI. A file-level `Inspection` contains evidence that its length prefix decodes as claimed, its header fits, and its decoded descriptor list passes `validate` for the remaining length. Completeness applies to the layout check on decoded descriptors. It makes no assertion that every possible byte serialization will decode.

### Edge cases that matter

- `[]` has a product of one. A zero dimension makes the tensor empty. Empty intervals may share boundaries, including at the end of the payload. An empty marker strictly inside a nonempty interval fails the Rust-style cursor rule.
- Sorting by `(start,end)` puts empty intervals before nonempty ones at the same start. Sorting by start alone can reject valid inputs.
- Each F4 tensor needs an even element count. Each F6 tensor needs a multiple of four. Padding a fractional last byte is invalid.
- Every successive product of dimensions and the final product with the bit width must fit a 64-bit unsigned integer. The 0.8.0 order matters. For example, `[2^63,2,0]` fails before reaching zero, while `[0,2^63,2]` has zero elements and passes. Both the parser and layout check bound every dimension individually. The parser bounds offsets as well.
- The maximum header length is 100,000,000 bytes. The checker applies it before requesting the JSON region. A header may consume additional memory for decoded strings and descriptors. The cap is a byte limit on the encoded header.

### Trust boundary

The Lean kernel checks the stated theorems. [The audit](../tests/Axioms.lean) prints dependencies for the main results and checks all project-library theorem dependencies against `propext`, `Classical.choice` and `Quot.sound`. [The check script](../scripts/check.sh) also replays the compiled Lean modules with `leanchecker`. [Nanoda replay](../scripts/replay.py) independently checks the exported public theorem roots and their dependencies. The script confirms that every requested theorem has a matching record in the export stream. The mathematics does not verify native code generation, operating system behavior, the JSON grammar implementation or the upstream implementation.

The [schema parser](../SafeTensors/Header.lean) accepts the exact three tensor fields in any order, integer dimensions and offsets, and optional string-to-string `__metadata__`. It checks duplicate keys after unescaping. Reserved metadata is separate from tensor names. Missing fields, unknown fields, lone surrogates and duplicate keys fail. The header begins with `{` and only ASCII spaces can follow its closing brace. Standard JSON whitespace is allowed inside. No field permits arbitrary nested values.

There are **six explicit differences** in the pinned corpus where Rust 0.8.0 accepts an input rejected here. They cover leading whitespace, trailing newline, null metadata, repeated metadata key, repeated tensor name and an extra tensor field. The stricter checks avoid silently losing names and metadata. Future versions can differ in additional ways.

Use immutable inputs. The local reader compares file size and modification time before and after its read. This cannot guarantee a stable snapshot if another process changes the file concurrently. For a remote object, pin the object version paired with its size and header. An accepted layout says nothing about tensor values, NaNs, file provenance or whether the model expects those weights.

## Reproducible comparison

The test uses the official [safetensors 0.8.0](https://pypi.org/project/safetensors/0.8.0/) Python wheel with its Rust `deserialize` function, and NumPy 2.3.5. Run `scripts/check.sh --all` in the environment described in the [README](../README.md). The generator, seed and assertions live together in [`tests/differential.py`](../tests/differential.py). All input data is synthetic. No model download is needed.

| Group | Files |
|---|---:|
| Complete enumeration of two U8/I8 intervals and payload length, each of five inputs in 0…3 | 1,024 |
| Each of the 22 dtypes with element counts 0…8 | 198 |
| Overflow boundaries and malformed or minimal frames | 17 |
| Mixed layouts with shuffled names, each also truncated, extended and mutated | 512 |
| Official NumPy serializer with scalar, empty and dense arrays | 32 |
| **Shared-profile decisions** | **1,783** |
| Intentional strict-profile differences, recorded separately | 6 |

Observed on x86-64 Linux with Python 3.13.2 and random seed 23294. Both readers accepted 364 shared-profile files and rejected 1,419. For every accepted file the test takes the reported absolute offsets, slices the input bytes, and compares them to the Rust outputs by tensor name. All 1,175 slices, shapes and dtypes agreed. Finite differential tests check the adapters and the chosen interpretation of the spec. They do not establish universal Rust equivalence.

The [shard inventory check](shards.md) uses Hugging Face Hub 1.3.5 and the same Safetensors and NumPy versions. Its 170 slices are a separate test from the 1,175 above.

### Row planning tests

For a validated tensor with shape `[d, ...]` and `d > 0`, the planner uses `byteCount × 8 / d` as the row stride in bits. Lean proves this equals the product of the remaining dimensions times the dtype width. If `d = 0`, only `--rows 0 0` can succeed. The implementation avoids computing a suffix product that could be enormous after a zero. Planning takes a fixed number of arithmetic operations after inspection and lookup, regardless of the row count.

For a nonempty bit span `[u,v)` and tensor file offset `B`, the inclusive range is `[B + ⌊u/8⌋, B + ⌊(v−1)/8⌋]`. The proof relates this to all choices of a legal multidimensional index and an in-element bit. Any covering byte interval must contain the plan. Each individual byte in it is necessary. The file reader still depends on the measured size and the decoded descriptors, and the command only reports a range.

[`tests/rows.py`](../tests/rows.py) iterates all 22 dtype tags with first dimensions 0 through 4. Tails include the empty shape, each single dimension 0 through 4, `[2,3]` and `[2,0]`. Whole tensors must be byte-aligned. For each of 848 layouts parsed by Rust, the test enumerates every pair of start and count from 0 through 5. A Python oracle enumerates legal coordinates in [C order](https://github.com/safetensors/safetensors/blob/v0.8.0/README.md#format) and labels every bit position of the returned buffer. It compares the exact set of touched bytes, offsets and residuals with the CLI.

| Result | Requests |
|---|---:|
| Nonempty, byte-aligned rows | 2,414 |
| Nonempty, with packed neighboring bits | 117 |
| Empty selection or zero-width rows | 3,424 |
| Out of bounds | 24,573 |
| **Total** | **30,528** |

The planner has its own contract. Rust's [slice implementation](https://github.com/safetensors/safetensors/blob/v0.8.0/safetensors/src/slice.rs) can reject sub-byte boundaries. The packed tests use Rust's whole-tensor bytes and the independent position oracle. No bit significance or packed scalar decoding is assumed.

The same test writes 25 arrays using the official NumPy serializer. For 280 in-bounds selections, `safe_open(...).get_slice("t")[start:stop]`, NumPy and the planned file bytes agree. There are 25 additional empty slices beginning exactly at the end of the axis. Rust 0.8.0 rejects that start index. The planner accepts the empty interval, matching NumPy, and emits no range. The test checks this difference separately.

## How many bytes are read?

`python3 scripts/io_probe.py` measures the Linux process with `strace` filtered to one generated sparse file at a time. Files have one or 16,384 tensors and a logical payload of 8 or 64 GiB. The probe rejects unexpected memory mappings and checks the total returned by read syscalls. It needs a filesystem supporting large sparse files and permission to trace a child process.

| Payload | Tensors | Prefix + header requested | Bytes returned by read syscalls |
|---:|---:|---:|---:|
| 8 GiB | 1 | 96 | 4,096 |
| 64 GiB | 1 | 96 | 4,096 |
| 8 GiB | 16,384 | 1,524,752 | 1,527,808 |
| 64 GiB | 16,384 | 1,572,848 | 1,572,864 |

This sample used Linux 5.14 on x86-64 and strace 5.18. The standard library buffers reads, so the OS can return part of a final block beyond the requested header. The table measures process reads without estimating physical storage traffic or throughput. Decimal offsets can make the header larger for bigger files. No memory allocation depends on the logical payload length.

## AWQ proof and runtime checks

The [single-group](awq.md) and [decoder-layer](layer.md) experiments are separate from the header-only layout checker. They consume selected numerical data. Quantization conventions are extra inputs to the formal model. Checksums, native execution and the Python adapters bind the measurements to the intended checkpoint outside the Lean kernel.

`scripts/check.sh --all` exercises the following synthetic cases without downloading a model.

- [Group conversion](../tests/awq.py) checks all 256 byte patterns and both endpoints of positive normal F16, mutates each of the 13 fields and flips an otherwise unused padding bit. A full-width, two-shard synthetic projection is written by Rust. The experiment compares the selected source rows with Rust slices, executes two CPU graphs and kernel-checks the generated 128 × 8 certificate, including negative address and scale tests.
- [Exporter comparisons](../tests/awq_group.py) and [complete projections](../tests/awq_matrix.py) cover single-file and three-shard source layouts, inconsistent source and target selections, mutations of all three packed parameters, ambiguous node bindings and external data rejection. The tests also check reported mismatch locations against the actual source file bytes, including low and high nibbles of both codes and zero points.
- [Decoder validation](../tests/qwen_layer.py) runs a small seven-projection graph against a separately implemented binary64 reference. It mutates every source and target field in a matrix witness, including the two halves of the zero-point bytes. A second synthetic fixture certifies a 3,584-term result of +29 vs −27 and proves that changing the first observation to +30 violates the tolerance even though its sign stays positive.
- [Lean examples](../tests/AWQ.lean) check signed I32 boundaries, exact widening, signed zero, subnormals, infinities, NaNs, permutation cycles and inconsistencies between two records of one shared zero-point byte.

The [checked-in layer report](qwen-layer.json) contains scalar measurements and digests from the pinned public release. Running the [full reproduction commands](layer.md#reproduce-the-cpu-run) separately obtains the actual bytes and regenerates the proofs. The accompanying [Transformers report](qwen-transformers.json) was obtained in the separate CPU environment described there.

## Full decoding, rankings and localized faults

The [full Qwen study](generation.md) adds two measured suites with [layer-0 conversion errors](qwen-generation.json) and [one-bit changes in layer 27](qwen-bits.json). The public reports describe selected examples. They omit the score arrays, model weights and generated proof literals. [Follow the reproduction steps](generation.md#reproduce-on-cpu) to rerun both the real model and the concrete proof checks. The native matrix scans are compiled checks. The formal trajectory result uses a premise connecting supplied scores to the corresponding decoder at each recorded prefix.

The regular suite checks the following components locally.

- [Public excerpt replay](../tests/qwen_excerpt.py) uses only the Python standard library and the built Lean project. It verifies the 56 roots from the two checked-in summaries, rejects a changed winner, rejects an inconsistent aggregate even if its displayed value is updated and checks the numeric literal constraints. It does not reconstruct omitted scores or execute the model.
- [Greedy scores](../tests/greedy.py) compare the native results with exact integer arithmetic through the smallest subnormal and largest finite F32 values. A wrong rank, premature stop, nonfinite score or tie for first fails. Equal second-place scores are legal.
- [Cached generation](../tests/qwen_generation.py) compares CPU execution with an uncached binary64 implementation, detects miswired projections with identical shapes, exercises a one-bit change and checks interrupted checkpoint downloads using local fixtures.
- [Answer certificates](../tests/qwen_answers.py) cover all matrix summaries and check whether a losing score changes the packed evidence. Small synthetic trajectories exercise proof generation, independent replay and rejection of a modified claim.
- [Single-bit measurements](../tests/qwen_impact.py) check signed readout arithmetic and reject changes outside the selected coordinate. Two synthetic 18,944-input cases instantiate the [source-to-patched projection result](../SafeTensors/AWQBitMatrix.lean) and reject a one-byte address error. [Lean examples](../tests/AWQ.lean) cover the changed-digit and ranking predicates.
- [RMS normalization](../SafeTensors/AWQRMS.lean) uses squared rational inequalities for a positive epsilon interval. The Lean tests include adjacent binary32 scores on opposite sides of the tolerance. Two further examples pass at exactly one epsilon endpoint each and fail the uniform bound. The Python suite independently checks every reported gap using exact fractions at the endpoints and midpoint.
- [Published results](../tests/qwen_public.py) cross-check counts, strict rankings, token differences and measured byte locations in the two summaries. Both SVG illustrations must regenerate exactly. These consistency tests cannot establish the authenticity of a runtime trace.

## BF16 export checks

[BF16Round](../SafeTensors/BF16Round.lean) proves that two local midpoint tests select the nearest value on a strictly increasing grid. The index of a tied result must be even. Binary32 magnitudes use exact integer units of 2⁻¹⁴⁹. The binary32 candidate and its successor must both be finite. [BF16Quant](../SafeTensors/BF16Quant.lean) checks the scale, quotient, integer rounding and independent rational alternative. No host floating-point operation participates in this Lean validation.

[BF16Matrix](../SafeTensors/BF16Matrix.lean) proves the maximum, per-cell result and exact count of differences for a successful scan. The cached table is derived from the scale and peak once per matrix. [BF16Order](../SafeTensors/BF16Order.lean) proves the correspondence to a permuted row, exact projection with an arbitrary activation zero point, and the adjacent-product saturation criterion. [BF16Impact](../SafeTensors/BF16Impact.lean) proves the two dot-product delta formulas and a concrete half-peak example. No model execution is inferred from those formulas.

[Native tests](../tests/bf16.py) compare each of the 65,280 finite BF16 encodings in three fixed contexts against NumPy, once as a widened F32 value and once under each of the two quantization profiles. Tests also reject a one-bit weight change, a one-ULP scale change, incorrect maxima, invalid orders, unsafe pairings and malformed descriptors. See the [file contract](cli.md#check-a-bf16-export-and-an-optional-row-repair) for exact limits and profile restrictions.

[Policy counting](../SafeTensors/BF16Policies.lean) relates the number of
reported half peaks to changed signed bytes over an arbitrary finite list.
[Offline certificate tests](../tests/int8_excerpt.py) bind both JSON inputs
byte for byte, reject malformed inputs and modified claims, and ensure a
supplied Lean file is never run. [The ORT tests](../tests/int8.py) use the
168 measured peaks and frequencies to construct compact probes with both
signs and neighboring BF16 words. They compare the reported counts with
the runtime's Python quantizer and separately replay both measured inputs
through an ONNX Runtime CPU `QuantizeLinear` node. The
[full experiment](int8.md#full-cpu-reproduction) checks the actual model
bytes and scores separately.

[Two complete gate rows](int8.md#prove-counts-from-row-bytes) include the
source and aligned target bytes. [Block.count](../SafeTensors/BF16Block.lean)
derives three counts against those observations. The
[offline tests](../tests/int8_block.py) check both proof paths and exercise
kernel rejection after bypassing the capture digest. The
[runtime suite](../tests/int8.py) compares all 1,792 recorded I8 codes with
ORT's Python quantizer and an independent CPU `QuantizeLinear` execution.
Re-extraction verifies the hashes and graph binding of the full releases
outside the kernel.
