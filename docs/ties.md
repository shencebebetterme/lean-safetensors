# Did loading preserve tied weights?

[中文说明](ties.zh-CN.md) · [README](../README.md) · [Verifier](../scripts/ties.py) · [CPU recorder](../scripts/capture_ties.py)

A file can hold one weight whose two names refer to the same PyTorch
`Parameter`. Two different parameters can also point into the same storage.
The optimizer visits each distinct parameter. This matters even when
`load_model(strict=True)` returns no missing or unexpected keys.

## Replay without PyTorch

With Lean 4.35.0 and Python 3.11+, run from the repository root.

```sh
lake build
out=$(mktemp -d)
python3 -S scripts/ties.py examples/ties/tied.json --write "$out/Good.lean"
python3 -S scripts/ties.py examples/ties/tied.json --verify "$out/Good.lean"
python3 -S scripts/ties.py examples/ties/view.json
status=0
python3 -S scripts/ties.py examples/ties/split.json --write "$out/Split.lean" || status=$?
test "$status" -eq 1
status=0
python3 -S scripts/ties.py examples/ties/split.json --verify "$out/Split.lean" || status=$?
test "$status" -eq 1
```

| CPU recording | Parameter count, source → loaded | Head offset in elements | Both losses | Different named gradients | Different storage cells after SGD | After a unit step per parameter |
|---|---|---|---:|---:|---:|---:|
| [Tied](../examples/ties/tied.json) | 1 → 1 | 0 → 0 | 74 | 0 / 16 | 0 / 8 | 0 / 8 |
| [Row window](../examples/ties/view.json) | 2 → 2 | 2 → 2 | 18 | 0 / 12 | 0 / 8 | 0 / 8 |
| [Split leaf](../examples/ties/split.json) | 1 → 2 | 0 → 0 | 74 | 14 / 16 | **8 / 8** | 8 / 8 |
| [Shifted window](../examples/ties/shifted.json) | 2 → 2 | 2 → 4 | 18 | 0 / 12 | **6 / 8** | 4 / 8 |
| [Shift masked by decay](../examples/ties/silent.json) | 2 → 2 | 2 → 4 | −383 | 0 / 12 | 0 / 8 | **4 / 8** |

All five captures passed strict loading. All initial named values matched.
The first and third use the same 168-byte file, as do the second and fourth.
The last column is a second experiment. Lean predicts it from the recorded
layout. The optional live test independently reloads each file and performs
a CPU SGD step with gradient −1 per parameter, learning rate 1 and no decay.

The main control replaces the Python assignment
`lm_head.weight = embedding.weight` with a fresh
`nn.Parameter(embedding.weight.narrow(0, 0, rows))`. The replacement has
the same data pointer, stride, offset and shape. Its gradient is separate,
and each cell receives weight decay twice.

For the shifted window, rows 1–3 have equal initial values. Moving the
two-row head from rows 1–2 to 2–3 produces the same initial reads. In
the last case every gradient on those rows cancels decay. Only row 0
changes in both runs. The unit-step test exposes the difference between
the writes even there.

## What the certificate establishes

The [library](../SafeTensors/Ties.lean) checks the entire embedded file
against the canonical `save_model` serialization of this profile. That
includes the little-endian prefix, padded UTF-8 JSON, the metadata entry
mapping `lm_head.weight` to `embedding.weight`, dimensions, physical
offsets and every little-endian F32 word. It checks one complete embedding
and one aligned contiguous head view in each model. The view must be
backed by the same storage. For either name, `Record.mapped` recovers every
initial word by decoding the four file bytes at
`8 + header length + 4 × (element offset + flat index)`. This also holds in
the three incompatible captures. The saved metadata alone cannot determine
which row window or which parameter identities a destination uses.

The recorder evaluates a linear loss on a batch of token indices with
integer upstream rows, plus a linear output head with input `x` and
cotangent `dy`. For each embedding row the checker sums the upstream rows
for that token, including repeats. For head row `i` it uses `dy[i] * x`.
The dot product with both named views gives the modeled loss. A shared
leaf accumulates the two contributions. Two leaves keep separate buffers.

- [`Probe.difference`](../SafeTensors/TiedGradient.lean) and
  [`Run.derivative`](../SafeTensors/Ties.lean) identify every recorded
  gradient component with the exact finite-difference coefficient of this
  loss, for any displacement on the integer grid. A leaf perturbation
  affects both occurrences only when they are the same parameter.
- [`Plan.cell`](../SafeTensors/TiedStep.lean) follows optimizer order.
  The owner writes first. A distinct head writes again inside its window.
  The measured step uses SGD with learning rate 1/8, coupled weight decay
  1/16 and no momentum. For weight `w` and gradient `g`, each application
  yields `(127w − 16g) / 128`. The checker requires exact division in units
  of 2⁻¹⁴⁹, including the intermediate write.
- [`sound` and `complete`](../SafeTensors/Ties.lean) characterize agreement
  on every future step under a common deterministic driver, conditional on
  two individually consistent recordings. The driver may compute gradient
  contributions from the step number and both current views. Its scalar
  update depends on the step, optimizer slot, local coordinate, value and
  gradient. An increment of one per visit distinguishes any incompatible
  pair in this profile. The checker never requires equality of the two
  observed SGD outputs as a premise for acceptance.

For a split full-size leaf, the generated `TiedReplay.delta` instantiates
[`Record.split_effect`](../SafeTensors/Ties.lean) at **every cell**. If
`a` is the embedding contribution before adding the head gradient, then

```text
16384 × (split output − tied output) = 16a − 127w
```

At cell 0, `w = a = 1`. The tied result is 0.6171875 and the split
result is 0.61041259765625. Their difference is exactly −111/16384.

## Inputs and exit status

Use any recording in the [same schema](../examples/ties/tied.json).
The outer UTF-8 JSON is limited to 64 KiB. It names the pinned runtimes,
SGD options and strict load outcome. `checkpoint` is the complete file in
lowercase hex, up to 512 bytes. Each run records both parameter names,
their shapes, strides, element offsets, storage capacity in bytes, local
storage and object labels, optimizer slots, loss, and the before, gradient
and after arrays. F32 fields contain unsigned bit patterns. Only identity
relations within each run matter. Counts of initial and gradient differences
include both names. Update counts cover the storage once. Numerical
comparisons identify the two signed zeros. File and view bindings and
duplicate reads of the same gradient buffer require bitwise equality.
The recorder checks that each parameter and storage layout survives the step.

The CLI supports positive matrix shapes with up to 64 cells per matrix,
up to 64 tokens, signed 16-bit probe coefficients, and unsigned 32-bit
indices, word patterns and labels. Larger cases can take longer to replay.
The Python adapter rejects duplicate keys, extra fields, floats and
non-integer labels. The kernel separately checks finite F32 patterns,
layout, probe consistency, both losses, gradients and both updated views.

| Exit | Meaning |
|---|---|
| 0 | `accepted: true`. The kernel checks `TiedReplay.checked` and `TiedReplay.result`. |
| 1 | Verified refusal. `observed: true` gives `parameter_identity` or `view_offset` with a separating driver. `observed: false` identifies inconsistent evidence such as `checkpoint_bytes` or `loaded_gradient`. |
| 2 | Malformed or unsupported input, I/O or kernel failure, or `certificate mismatch`. |

Bare execution, `--write FILE` and `--verify FILE` all recheck freshly
generated Lean using `--trust=0`. The first two statuses print one JSON
object on stdout, including exact loss ratios for consistent observations.
`--write` requires a new path. A refusal produces a certificate too.
Verification compares the regenerated bytes before compilation and never
runs supplied Lean source. Moving a record works. Appending whitespace
preserves its interpretation and invalidates its prior certificate.

## Recapture on CPU

Tested on Linux x86-64 with CPython 3.13.2. Start a fresh environment.

```sh
work=$(mktemp -d)
python3 -m venv "$work/venv"
py="$work/venv/bin/python"
"$py" -m pip install --only-binary=:all: numpy==2.3.5 safetensors==0.8.0
"$py" -m pip install --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu torch==2.10.0+cpu
"$py" scripts/capture_ties.py --out "$work/captured"
diff -r examples/ties "$work/captured"
"$py" tests/ties_live.py
```

The [live test](../tests/ties_live.py) repeats all five observations and
checks 28 additional strict loads, including an empty embedding batch,
full-size separate leaves and partial windows. The [offline tests](../tests/ties.py)
exercise crossed certificates, byte changes, a false acceptance claim and
inconsistent layouts, gradients, arithmetic and file data.

**Scope.** This bounded L5 path trusts accurate recording of file provenance,
PyTorch object identity, storage sharing, optimizer enumeration and tensor
words. The outer JSON adapter, digest binding and framework execution remain
outside the proof. The kernel checks agreement with an exact arithmetic
model. It does not implement general F32 rounding, autograd or the upstream
loader. Other serializers, additional parameters, noncontiguous views,
independent backing stores, optimizer state and concurrent writes are out of
scope. The controls use deliberately different destination constructions.
They establish no defect in Safetensors or PyTorch.
