#!/usr/bin/env python3
"""Execute a real four-token Qwen AWQ decoder layer with one controlled conversion error."""
import argparse
import http.client
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort
from safetensors.numpy import save

import awq_capture as cap
import certify
import qwen_cert as proof
import qwen_data as data
import qwen_ort as runtime
import qwen_reference as reference


def validate_control(good, bad):
    for key in ("input_norm", "k", "v"):
        if not np.array_equal(good[key].view("<u4"), bad[key].view("<u4")):
            raise ValueError(f"unexpected control change in {key}")
    a, b = good["attention"], bad["attention"]
    for weights in (a, b):
        if np.any(np.triu(weights, k=1)) or not np.allclose(weights.sum(-1), 1, atol=1e-6):
            raise ValueError("invalid causal attention probabilities")
        if not np.all(weights[:, 0, 0] == 1):
            raise ValueError("first query must attend only to the first key")


def effects(good, bad):
    validate_control(good, bad)
    a, b = good["attention"], bad["attention"]
    h, t, i = map(int, np.unravel_index(np.argmax(np.abs(a - b)), a.shape))
    focus = {"head": h, "token": t, "key": i, "correct": float(a[h, t, i]),
             "naive": float(b[h, t, i]), "correct_row": a[h, t].tolist(), "naive_row": b[h, t].tolist()}
    x, y = good["hidden"], bad["hidden"]
    diff = x.astype(np.float64) - y
    changed = x.view("<u4") != y.view("<u4")
    if changed[0].any() or not changed[1:].any():
        raise ValueError("expected a shared singleton-attention result and a later difference")
    hidden = {"different_values": int(changed.sum()), "different_per_token": changed.sum(1).tolist(),
              "max_abs": float(np.abs(diff).max()), "l2": float(np.linalg.norm(diff)),
              "relative_l2": float(np.linalg.norm(diff) / np.linalg.norm(x.astype(np.float64)))}
    return focus, hidden


def prefixes(layer, column=proof.COLUMN):
    """Run separately compiled graphs, including the CPU's one-token execution path."""
    cases = []
    for length in range(1, len(layer.embeddings) + 1):
        x = layer.embeddings[:length]
        raw = runtime.graph(layer.tensors, layer.config, length)
        good = runtime.run(raw, x)
        bad = runtime.run(runtime.wrong_query(raw, layer.tensors), x)
        del raw
        validate_control(good, bad)

        def changes(key):
            diff = good[key].view("<u4") != bad[key].view("<u4")
            return diff.sum(1).tolist()

        query, hidden = changes("q"), changes("hidden")
        if query[0] == 0 or hidden[0] != 0 or (length > 1 and not any(hidden[1:])):
            raise ValueError("unexpected causal control result")
        cases.append({"length": length, "query_changes": query, "hidden_changes": hidden,
                      "query_at_first_token": [float(state["q"][0, column]) for state in (good, bad)]})
    return {"model": cap.MODEL, "revision": cap.REVISION, "token_ids": data.IDS,
            "onnxruntime": ort.__version__, "provider": "CPUExecutionProvider",
            "output": column, "prefixes": cases}


def execute(layer, work):
    """All matrix checks use the serialized initializer bytes. The control changes Q alone."""
    raw = runtime.graph(layer.tensors, layer.config, len(data.IDS))
    model = onnx.load_from_string(raw)
    checks = {}
    for name in data.PROJECTIONS:
        fields = runtime.buffers(model, name)
        witness = work / "q_proj.safetensors" if name == data.QUERY else None
        checks[name] = runtime.verify(layer.tensors, name, fields, output=witness)
    q = runtime.buffers(model, data.QUERY)
    bias = next(numpy_helper.to_array(t) for t in model.graph.initializer if t.name == data.QUERY + ".bias")
    wrong = runtime.wrong_query(raw, layer.tensors)
    control = onnx.load_from_string(wrong)
    changed = [x.name for x, y in zip(model.graph.initializer, control.graph.initializer, strict=True)
               if x != y]
    if changed != [data.QUERY + ".B", data.QUERY + ".zeros"]:
        raise ValueError("the control must replace only query weights and zero points")
    bad_q = runtime.buffers(control, data.QUERY)
    del model, control
    try:
        runtime.verify(layer.tensors, data.QUERY, bad_q)
    except ValueError as exc:
        if "B mismatch" not in str(exc):
            raise
        rejection = str(exc)
    else:
        raise ValueError("the matrix checker accepted the incorrect Q conversion")
    good = runtime.run(raw, layer.embeddings)
    bad = runtime.run(wrong, layer.embeddings)
    attention, hidden = effects(good, bad)
    comparisons = {name: reference.compare(layer, state, naive=name == "naive")
                   for name, state in (("correct", good), ("naive", bad))}
    states = {f"{tag}.{key}": v for tag, results in (("correct", good), ("naive", bad))
              for key, v in results.items()}
    states["embedding"] = layer.embeddings
    observations = save(states)
    query_source, query = proof.query(layer, good, bad, q, bad_q, bias)
    (work / "layer.onnx").write_bytes(raw)
    (work / "states.safetensors").write_bytes(observations)
    return query_source, {
        "runtime": {"onnx": onnx.__version__, "onnxruntime": ort.__version__,
                    "provider": "CPUExecutionProvider", "operator": "com.microsoft::MatMulNBits",
                    "activation_dtype": "F32", "block_size": 128, "bits": 4},
        "graph_bytes": len(raw), "graph_sha256": cap.digest(raw), "control_sha256": cap.digest(wrong),
        "states_sha256": cap.digest(observations), "changed_initializers": changed,
        "checked_coefficients": sum(v["checked_coefficients"] for v in checks.values()),
        "projections": checks, "negative_control_rejected": True, "diagnostic": rejection,
        "query": query, "attention": attention, "hidden": hidden, "numpy_reference": comparisons,
    }


def audit(output, *, recording=None):
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    if not runtime.CHECKER.is_file() or not cap.hub.CHECKER.is_file():
        raise ValueError("run lake build first")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        if recording is None:
            recording = work / "capture"
            data.fetch(recording)
        layer = data.load(recording)
        meta = layer.capture.report
        metadata = meta["requested_bytes"] + layer.capture.config_bytes
        payload = sum(data.PIN[k][0] for k in (*data.SPANS, "embedding.bin"))
        tokenizer = data.PIN["tokenizer.json"][0]
        report = {
            "schema": "lean-safetensors/awq-layer-v1", "model": cap.MODEL, "revision": cap.REVISION,
            "text": data.TEXT, "token_ids": data.IDS, "layer": 0, "shape": list(layer.embeddings.shape),
            "shard_count": meta["shard_count"], "tensor_count": meta["tensor_count"],
            "layer_tensors": len(layer.tensors), "embedding_offsets": layer.offsets,
            "metadata_bytes": metadata, "tokenizer_bytes": tokenizer, "payload_bytes": payload,
            "requested_bytes": metadata + tokenizer + payload,
            "capture_sha256": {name: digest for name, (_, digest) in data.PIN.items()},
        }
        query, metrics = execute(layer, work)
        report.update(metrics)
        files, roots = proof.sources(layer, query)
        report["roots"] = roots
        report["declarations"] = certify.verify(files, roots)
        for name, source in files.items():
            (work / f"{name}.lean").write_text(source, encoding="utf-8")
        (work / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        shutil.copytree(work, output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", choices=["qwen7b"], help="capture and run layer 0")
    parser.add_argument("--from-capture", type=Path, help="offline layer capture directory")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path, help="a new results directory")
    action.add_argument("--prefixes", action="store_true", help="offline CPU comparison of prefix lengths 1–4")
    args = parser.parse_args()
    if bool(args.model) == bool(args.from_capture):
        parser.error("choose either qwen7b or --from-capture DIR")
    if args.prefixes and not args.from_capture:
        parser.error("--prefixes requires an offline --from-capture directory")
    try:
        if args.prefixes:
            print(json.dumps(prefixes(data.load(args.from_capture)), indent=2))
            return
        result = audit(args.output, recording=args.from_capture)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, http.client.HTTPException,
            subprocess.TimeoutExpired) as exc:
        raise SystemExit(f"Layer audit failed: {exc}") from None
    print(f'{data.TEXT!r}  {data.IDS}  layer 0 on CPU')
    print(f'{len(result["projections"])} projections, {result["checked_coefficients"]:,} coefficients')
    print(f'Q[0,509]  {result["query"]["correct"]:.7f} vs {result["query"]["naive"]:.7f}')
    print(f'Hidden state differences per token  {result["hidden"]["different_per_token"]}')
    print(f'Wrote {args.output / "audit.json"}')


if __name__ == "__main__":
    main()
