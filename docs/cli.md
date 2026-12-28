# Command-line contract

[README](../README.md) · [Verification and evidence](validation.md)

```text
safetensors-check [--json] [--list | --tensor NAME] [--remote-size BYTES | --index] [--] FILE...
```

- `--index` checks local Hugging Face shard indices and all their referenced files. See the [separate index schema and profile](shards.md). The rest of this page describes single-file and capture modes.
- Local mode reads the prefix and header of each regular file and obtains the complete size from file metadata. The CLI does not open network connections or load a tensor framework.
- `--remote-size BYTES` accepts exactly one local capture and supplies the full length of the remote object. Fetch the first eight bytes, interpret them as an unsigned little-endian length `N`, and reject lengths over 100,000,000 or longer than the available file. Keep the exact first `8 + N` bytes, including padding. Use an immutable version for both range requests and the size. The checker cannot confirm remote availability.
- `--list` adds tensors ordered by their payload intervals. `--tensor NAME` returns only the requested entry after validating the complete layout. Looking up a nonexistent name fails the file.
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
| `missing_tensor` | The selected tensor name was absent |

The first failing condition determines the diagnostic. An invalid file can have several defects.
