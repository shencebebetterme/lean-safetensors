# Sharded checkpoints

[CLI contract](cli.md) · [Theorems](../SafeTensors/Index.lean) · [Public model example](hub.md)

A complete set of individually valid shards can still be unusable. A stale index can send a loader to the wrong file. An export can omit a weight or write it into two shards. The `--index` command compares the index against every referenced file before returning any requested range.

## Reproduce a misplaced weight

```sh
lake build
python3 examples/demo.py --output sample
check=.lake/build/bin/safetensors-check
"$check" --index --tensor weight sample/model.safetensors.index.json
"$check" --index --json sample/misplaced.index.json
```

The first index passes. `weight` is in `model-00002-of-00002.safetensors` and its inclusive range is `bytes=72-83`. Both shards remain unchanged in the second example. Only the assignment of `bias` in the index changes. The second command exits with status `1` and emits an error with `code` equal to `wrong_shard`. Its `expected` and `actual` fields identify the files.

## Scope of a successful check

This is a local profile of the [Transformers shard index](https://huggingface.co/docs/transformers/main/en/big_models#shard-metadata). A [Hugging Face split plan](https://huggingface.co/docs/huggingface_hub/main/en/package_reference/serialization#huggingface_hub.split_state_dict_into_shards_factory) gives each weight a filename.

The CLI reads a UTF-8 JSON index of at most 100,000,000 bytes. Its required `weight_map` object maps tensor names to filenames. The optional `metadata` object can contain string or unsigned 64-bit integer entries. If present, `metadata.total_size` must be an unsigned integer. This profile compares it to the sum of the shard payload bytes. Other metadata, including `total_parameters`, is left uninterpreted. Unknown top-level keys and duplicate keys fail. An empty `weight_map` fails because there are no shards to inspect. A nonempty map of zero-byte tensors is supported.

Each shard filename must name a regular flat sibling ending in `.safetensors`. Use ASCII letters, digits, dots, underscores and hyphens. Initial dots, directory separators and symlinks to shards are rejected. Use materialized shard files instead of links into a cache. The index itself may be a symbolic link. The CLI and [certificate generator](certificates.md) use the directory of the supplied index path for all shard lookups. For example, `release/index.json` always selects shards in `release/`, even when the index links to another directory. The directory is assumed to be stable during the read. The tool does not scan unreferenced files or independently determine which weights the architecture requires.

Every referenced filename is opened once. Its complete layout must pass the single-file verifier. The index and the observed tensor names must then agree exactly, including shard placement.

| Failure | Diagnostic code |
|---|---|
| Malformed or unsupported index | `index_json` |
| No weights, duplicate tensor name in index | `empty_index`, `duplicate_key` |
| Invalid sibling name, absent shard, symlink | `invalid_filename`, `missing_shard`, `symlink_shard` |
| Invalid shard contents | The [file-level code](cli.md) plus a `shard` field |
| Weight in multiple shards | `duplicate_tensor` |
| Declared but absent, present but undeclared | `missing_weight`, `unexpected_weight` |
| Weight assigned to another shard | `wrong_shard` |
| Declared payload byte sum is wrong | `total_size` |

With `--json`, each index gets one line with `schema` equal to `lean-safetensors/index-v1` and `source` equal to `index`. Success includes `index_bytes`, `shard_count`, `tensor_count`, `data_bytes`, `declared_size` (or `null`) and `requested_bytes`. The latter counts the index and all length prefixes and headers. `--list` and `--tensor NAME` add the same tensor records as single-file mode plus `shard`. All file offsets and ranges are local to that shard.

With `--list`, the response also includes `bindings` as a list of declared name/filename pairs, and `shards` with per-file summaries and the eight original `length_bytes`. The [certificate generator](certificates.md) checks the decoded index against the physical inventory without reopening a shard.

Add `--rows START COUNT` to select a [range of rows](cli.md#first-axis-row-plans) within the named tensor. For example,

```sh
"$check" --index --json --tensor weight --rows 1 1 sample/model.safetensors.index.json
```

The planned slice is `bytes=78-83` in the second shard. [`Shards.row_owners`](../SafeTensors/Rows.lean) proves that the name and file appear together in the checked index, and that every byte of this plan resolves to the selected tensor. The same checks apply to header captures.

## Remote shard captures

Use a local copy of the original index and the first `8 + N` bytes of each shard, with the filenames from the index. Pass one `--shard-size FILE BYTES` for **every** shard and exactly one index path. Each size is the complete length reported by the server. The reader rejects extra or missing names with `capture_set` before opening any shard. Supplying a complete nonempty shard where a capture is expected triggers `capture_length`. No sparse files are necessary.

The JSON source becomes `index_capture` and `shards` lists per-file counts, lengths and filenames. `requested_bytes` still includes the index. The [Hub example](../examples/hub.py) passes the raw index and all four captures into this single CLI invocation. Python fixes the set of allowed URLs for the example and verifies the HTTP responses. The Lean program parses the index, checks each layout, checks the full inventory against the index, then resolves the selected tensor.

## Proof, tests and field check

[`Shards.checkMap_iff`](../SafeTensors/Index.lean) proves that sorting, duplicate detection and row comparison succeed exactly when the declared map is nonempty, both sides have distinct names and the graphs agree on every name/filename pair. [`Shards.declared_iff_present`](../SafeTensors/Index.lean) links these bindings to actual tensor entries in the decoded shard list. [`Shards.total_size`](../SafeTensors/Index.lean) proves that a supplied total equals the sum of all tensor extents. The [reader](../SafeTensors/IndexReader.lean) packages the result and proof in a `Bundle`. JSON, path resolution and the OS observations remain assumptions.

[`tests/index.py`](../tests/index.py) covers faulty assignments, schema and path restrictions, and 12,000 tensors across four shards. [`tests/shard_writer.py`](../tests/shard_writer.py) uses the actual Hugging Face split helper and Safetensors NumPy writer. Five different split limits generate 49 shards and 170 tensor ranges. The test slices each range and compares its contents with the original NumPy bytes.

The [pinned Qwen2.5-7B-Instruct example](hub.md) passed the 27,752-byte index and 38,864 bytes of prefixes and headers to `--index` with four `--shard-size` arguments. It matched all 339 assignments and the declared 15,231,233,024 payload bytes. The selected BF16 weight `model.layers.0.input_layernorm.weight` was in the first shard at `bytes=1090004128-1090011295`. Payload lengths depend on the HTTP responses. No weight bytes were downloaded or validated.
