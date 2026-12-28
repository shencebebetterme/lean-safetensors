# Check a real model without fetching tensor data

An upload or mirror can be screened before allocating storage for all weights. On the pinned Qwen2.5-7B-Instruct checkpoint, the four Safetensors files describe 339 tensors. Their length prefixes and headers total **38,864 bytes**. The separate JSON index adds 27,752 bytes. The four files total 15,231,271,888 bytes.

From the repository root, with public access to the Hugging Face Hub and its storage endpoints, run

```sh
lake build safetensors-check
python3 examples/hub.py qwen7b --tensor model.layers.0.input_layernorm.weight
```

This prints the layout checks for all four shards and compares the index with the observed tensor ownership and total payload size. The selected tensor is BF16 with shape `[3584]` in shard 1. Its 7,168-byte extent gives the inclusive range `bytes=1090004128-1090011295`. The script reports that range without fetching it.

Use `--list` to build a loading plan for the whole model. Each entry includes the shard filename, data offsets, file offsets and an inclusive HTTP range. Empty tensors have no HTTP range. The adapter requests no payload bytes.

```sh
python3 examples/hub.py qwen7b --list > /tmp/qwen-ranges.json
```

## Check once online and replay offline

For the four-shard preset, save one capture under a new filename. You can repeat the check offline, select another tensor or plan other row ranges. Each replay sends the original index and prefix/header bodies to the compiled Lean checker. It does not reuse a cached verdict.

```sh
python3 examples/hub.py qwen7b --save-headers qwen.headers.json --list > qwen-live.json
python3 examples/hub.py qwen7b --from-headers qwen.headers.json --list > qwen-local.json
python3 examples/hub.py qwen7b --from-headers qwen.headers.json \
  --tensor model.embed_tokens.weight --rows 42 1
sha256sum qwen.headers.json
```

The pinned recording measured 89,462 bytes after Base64 encoding and JSON framing. Its SHA-256 is `cdfc5310172fd41fa100c2003275a3447f322fd3ffd3ded0c383ade4e1caec4e`. The record stores the public model identifier, revision, index, prefixes, headers and reported object sizes. It contains no credentials, redirect URLs or tensor payloads. The writer uses a new file and runs only after a successful check. Keep the recording unchanged, including whitespace.

On replay, `offline` is true. The URLs identify the pinned source, and byte counters describe the recorded metadata. No HTTP request is made. The reader accepts a bounded canonical record for this preset. Compare the digest above to identify this specific recording. A structurally valid alternative may still pass a layout check. Neither the stored size nor the claimed source can be authenticated from the file alone.

Use [the certificate generator](certificates.md) to obtain a Lean proof over these decoded descriptors, including every embedding row and the exact inventory of the four shards.

## One embedding row

The [pinned Qwen2.5-7B-Instruct index](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/a09a35458c702b33eeacc393d103063234e8bc28/model.safetensors.index.json) places `model.embed_tokens.weight` in `model-00001-of-00004.safetensors`. Reproduce a row plan after checking the entire index and all four layouts.

```sh
python3 examples/hub.py qwen7b --tensor model.embed_tokens.weight --rows 42 1
```

In the measured response, the tensor starts at file byte 9,376 and has shape `[152064, 3584]`. Each BF16 row occupies 3,584 × 2 = 7,168 bytes. Row 42 begins at 9,376 + 42 × 7,168 = 310,432. The `selected.rows` record was

```json
{
  "start": 42, "count": 1,
  "bit_offsets": [2408448, 2465792], "bit_count": 57344,
  "file_offsets": [310432, 317600], "byte_count": 7168,
  "leading_bits": 0, "trailing_bits": 0,
  "http_range": "bytes=310432-317599"
}
```

The adapter downloaded 66,616 bytes of metadata and issued no request for the planned 7,168 payload bytes. A downstream loader can pair `selected.rows.http_range` with the URL in `shards` whose `shard` matches `selected.shard`. Keep the revision pinned. A null range means no request is necessary. Single-file presets expose the same plan under `tensors[0].rows`.

## Measured public checkpoints

Each link pins the revision used in the experiment. File bytes include all Safetensors prefixes, headers and payloads. Range bytes count just the bodies of the successful HTTP 206 responses. They exclude the index, protocol overhead and redirects.

| Preset | Model | Files | Tensor count | File bytes | Range bytes |
|---|---|---:|---:|---:|---:|
| `minilm` | [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) | 1 | 104 | 90,868,376 | 11,416 |
| `qwen` | [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987) | 1 | 290 | 988,097,824 | 32,288 |
| `smollm` | [SmolLM2-1.7B](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B/tree/effd688a12921b4cc83e3312b6feb579f70f9c71) | 1 | 218 | 3,422,777,952 | 25,184 |
| `qwen7b` | [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28) | 4 | 339 | 15,231,271,888 | 38,864 |

Other examples, including a custom single file at an immutable revision, work the same way.

```sh
python3 examples/hub.py minilm --tensor embeddings.LayerNorm.weight
python3 examples/hub.py qwen
python3 examples/hub.py smollm
python3 examples/hub.py Qwen/Qwen2.5-7B-Instruct \
  --revision a09a35458c702b33eeacc393d103063234e8bc28 \
  --filename model-00004-of-00004.safetensors --tensor lm_head.weight
```

## Failure modes and scope

The [adapter](../examples/hub.py) follows the Hub's [metadata parsing pattern](https://huggingface.co/docs/safetensors/metadata_parsing). It asks for bytes 0 through 7, bounds the little-endian length, then requests bytes 8 through 7 + length for the same pinned revision. It tries each connection at most three times for transient network or server failures. An invalid response body or range is rejected immediately. It checks the returned ranges, their sizes and the total object size. It rejects a server returning HTTP 200 for a range request before reading that response body.

For each file the Lean CLI checks the extent of every decoded tensor using the size reported in `Content-Range`. The [range theorem](../SafeTensors/File.lean) establishes in-bounds access relative to this size. For the four-shard preset, [the Lean index checker](shards.md) also checks exact ownership and the declared payload total in the same invocation. The network, remote size, parser and Python request adapter remain outside the proofs. Corruption of a weight value or a storage backend misreporting its size may pass this check. No remote access is needed by the default tests. Run `python3 tests/hub.py` to exercise simulated responses and the compiled Lean CLI offline.
