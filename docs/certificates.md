# Issue a layout certificate for a sharded model

A model registry can keep a small, replayable proof for a particular inventory alongside its release records. The proof records tensor names, file names, sizes, shapes and offsets. Treat these as model metadata when deciding who can receive a certificate.

## A local Hugging Face export

Run in the repository root with Elan, Lean 4.35.0, Python 3.10+ and a new output directory. The [flat index profile](shards.md) applies. Keep the files stable while the checker reads them.

```sh
lake build
python3 examples/certify.py --index /models/run/model.safetensors.index.json \
  --output /tmp/checked-model
```

The generator and CLI look for shard files beside the **supplied index path**. If `release/index.json` is a symbolic link to `../shared/index.json`, then the binding `"t": "part.safetensors"` refers to `release/part.safetensors`. That shard must be a regular file. A missing, truncated or symlinked shard there fails the check even when the shared directory contains a complete copy.

The [generator](../examples/certify.py) runs the compiled checker once with `--json --index --list -- INDEX`. It obtains two independent lists from the same inspection. One is the declared weight map. The other contains the actual tensor descriptors in physical file order. The generator encodes proofs as source, compiles them with Lean, reruns `leanchecker` and confirms each exported theorem is present before independent replay with Nanoda. It writes verified source and `audit.json` after those steps pass. No model runtime or weight payload is needed. An invalid index or failed proof returns a nonzero exit status.

Inspect `Checkpoint.lean` in namespace `CertifiedCheckpoint`.

| Declaration | What to check |
|---|---|
| `items1`, `shard1`, `layout1` and their counterparts | Each reported length prefix decodes, the header fits and the descriptors exactly cover the payload. Each extent agrees with its dtype and shape. |
| `checked`, `inventory` | Names are unique on both sides. For every name and filename, membership in the manifest is equivalent to presence in that shard. |
| `statistics` | The binding count, number of shards, complete file sizes, metadata in the shards and payload byte total are computed from those literals. |
| `total` | When the index supplies `metadata.total_size`, the sum of all tensor byte counts equals that value. This theorem is omitted when the field is absent. |

The [replay lemmas](../SafeTensors/Certificate.lean) keep kernel work small. A successful scan forces physical order, including ties at empty tensors. An increasing sequence of character lists proves uniqueness by checking adjacent pairs. A permutation of consecutive groups relates the lexical and physical orders. Lean checks the permutation, the literal strings and both expanded inventories. A mistaken grouping in the generator cannot establish equality for inconsistent lists.

Tensor names retain their exact Unicode spelling, including combining marks. A visually similar name may denote a distinct tensor. The generator encodes each name as a single Lean string literal, escaping quotes, line breaks, backslashes and control characters. Supplementary Unicode characters such as emoji remain single scalars. Lean checks each spelling against a separate character list. [The regression tests](../tests/shard_writer.py) also replay a five-shard Hugging Face export whose Chinese tensor names alternate between shards in lexical order.

## The four-shard Qwen case

Use the [pinned metadata recording](hub.md#check-once-online-and-replay-offline). Only the first command uses the network.

```sh
python3 examples/hub.py qwen7b --save-headers qwen.headers.json
python3 examples/certify.py --from-headers qwen.headers.json --output /tmp/checked-qwen
```

For [Qwen2.5-7B-Instruct at a09a3545](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28), this proves **339** assignments across four shards. The **15,231,271,888** bytes of file sizes include **38,864** bytes of length prefixes and headers. That leaves exactly **15,231,233,024** bytes of tensor payload. The separate 27,752-byte JSON index is excluded from file sizes.

The extra module [QwenRows.lean](../examples/QwenRows.lean) imports that exact checkpoint. For every zero-based row `i < 152064` in `model.embed_tokens.weight`, it proves the following inclusive interval belongs to this tensor in shard 1 and is the smallest interval covering the row.

```text
lo = 9,376 + 7,168 × i
hi = lo + 7,167
```

At row 42 the answer is `bytes=310432-317599`. The proof quantifies over all positions in that interval. It does not require fetching the values of any embedding.

## Replay and scope

To recheck the generated Qwen sources with Lean in a fresh directory, after building this checkout, use

```sh
base="$PWD"
export LEAN_PATH="$base/.lake/build/lib/lean"
toolchain="$(cat lean-toolchain)"
tmp="$(mktemp -d)"
cp /tmp/checked-qwen/Checkpoint.lean /tmp/checked-qwen/QwenRows.lean "$tmp/"
cd "$tmp"
export LEAN_PATH="$PWD:$LEAN_PATH"
elan run "$toolchain" lean -DwarningAsError=true -o Checkpoint.olean Checkpoint.lean
elan run "$toolchain" lean -DwarningAsError=true -o QwenRows.olean QwenRows.lean
elan run "$toolchain" leanchecker Checkpoint QwenRows
```

For a local export, copy just `Checkpoint.lean`, omit compilation of `QwenRows.lean` and pass only `Checkpoint` to `leanchecker`. Running the generator again in a new output directory repeats both kernel checks. Only compile trusted source. A fresh recording can be checked against the published digest before certification.

**Boundary.** These theorems start with the decoded literals. The adapter, JSON parser, snapshot consistency, actual object lengths and association of the literals with a particular download remain external assumptions. For a deployment, keep the original index and a separately authenticated model revision. The proof cannot detect a changed weight value or establish model quality. Kernel work grows with the names, ranks and number of tensors, not the weight payload. Very large or highly interleaved inventories can exhaust compilation resources. A proof failure is never an acceptance.
