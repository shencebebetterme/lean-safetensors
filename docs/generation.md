# From an AWQ checkpoint to a changed answer

[中文说明](generation.zh-CN.md) · [Measured runs](qwen-generation.json) · [Single-bit runs](qwen-bits.json) · [Reproduce](#reproduce-on-cpu) · [Verification boundary](#what-is-proved)

We asked Qwen2.5-7B-Instruct-AWQ to translate “The train leaves at 7:30.” into French. A graph with **one mispacked query projection** answered in English and changed the time to **7:31**. Both runs emitted an end token after 11 choices. On three other requests the same conversion mistake left every output token unchanged.

![The first-token score for Le fell from 35.726 to 13.155. The model selected The instead.](qwen-generation.svg)

This is a deliberately introduced conversion error. The original checkpoint stayed immutable. The correct export and each control used the same model revision, prompts and decoding rule. The experiment identifies a regression test for an exporter. It makes no claim about an upstream defect, error frequency or general model quality.

## Replay the public evidence

To check the published examples before downloading any model data, use the [excerpt generator](../examples/qwen_excerpt.py) after installing [Elan](https://github.com/leanprover/elan).

```sh
lake build
python3 -S examples/qwen_excerpt.py --json --output qwen-excerpt
```

The second command is offline. Both flags are optional. With `--output`, use a new directory. Inspect `PublishedExamples.lean` beside `excerpt.json`. The tool generates a fresh module from bounded numeric fields in the two public reports. Lean, `leanchecker` and Nanoda check 56 theorem roots.

- All 29 supplied token histories satisfy the stopping rule. Of 22 baseline/control comparisons, ten have identical ID sequences. The other twelve differ on the first token.
- At each first difference, two candidate IDs have two scores on each path, from each of two frameworks. The checker uses all **96 published F32 values**. Both implementations reverse the pairwise ranking. The two-way choice also survives any perturbation bounded by the maximum difference on that pair.
- Eight of those observed pairwise gaps are [within 0.0001 of the normalized readout](#the-score-gap-after-rmsnorm) given the supplied integer sums.
- `Bit0.delta` and `Bit1.delta` prove the two exact 18,944-input formulas below for arbitrary matrices meeting the printed hypotheses, including the reported digits and original initializer byte.

This small proof takes the public numbers as given. It omits all other vocabulary scores, raw hidden values and weights. It cannot establish global winners, model provenance or an actual CPU execution. The [full run](#reproduce-on-cpu) separately obtains and checks the private numerical witnesses.

## What changed in the graph?

The checkpoint stores eight logical 4-bit output channels per I32 word in [AWQ GEMM order](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/model_executor/layers/quantization/awq_triton.py#L53-L101). Logical columns 0 through 7 read physical slots **0, 4, 1, 5, 2, 6, 3, 7**. The [converter](../examples/qwen_ort.py) moves packing to the input axis, preserves zero points and widens F16 scales to F32. Each [MatMulNBits v1](https://github.com/microsoft/onnxruntime/blob/v1.24.4/docs/ContribOperators.md#com.microsoft.matmulnbits) consumes B, scales and explicit packed zeros. The layer-0 controls use slots 0 through 7 in sequence for one projection’s weight and zero buffers. All other initializers stay fixed.

Each full build checks the release’s **731 named tensors in two shards** and validates **196 packed matrices**. That covers **6,525,288,448 coefficients** and **50,978,816 scale values**. The decoder has 28 layers and seven quantized projections per layer. The embedding, norms, biases and final classifier use the release’s dense tensors. The matrix count excludes these dense tensors. The Lean checker rejects every faulty conversion before the experiment runs it as a negative control.

An edge case appeared only after expanding the [first-layer study](layer.md). Layer 1 contains **14 positive subnormal scales**, two in `gate_proj` and twelve in `up_proj`. The original normal-only checker rejected them. [The extended scale proof](../SafeTensors/AWQScale.lean) and [exhaustive differential test](../tests/qwen_layer.py) cover all 31,743 positive finite F16 bit patterns. Replacing even one positive subnormal by zero fails the matrix check.

### Four requests, five conversions

Each column after the baseline isolates one layer-0 projection. “Same” means the complete ID sequence matched, including EOS. “Limit” marks a prefix of 32 generated tokens without EOS. The [record](qwen-generation.json) includes all prompts, outputs, first changes, control offsets and independent score comparisons.

| Request | Correct | Query | Attention output | Value | MLP down |
|---|---|---|---|---|---|
| Capital of France | The capital of France is Paris. | Same | Limit | 32 zeros, limit | Same |
| One-word capital | Paris | Same | Limit | 32 zeros, limit | Same |
| 37 × 19 in Chinese | 703 | Same | Limit | 32 zeros, limit | Same |
| Translate to French | Le train part à 7h30. | The train leaves at 7:31. | Limit | 32 zeros, limit | Der Zug fährt um 7:30. |

The translation prompt contained 49 input tokens including the official chat template. On the shared prefix, token 2304 (`Le`) outranked 785 (`The`) by 14.661 ORT logit units. After the query packing error, `The` outranked `Le` by 11.592. The [earlier layer study](layer.md) explains why a single-token hidden-state check can miss this packing bug.

## Can a single bit matter?

Yes. The second [experiment](qwen-bits.json) changes **one selected nibble lookup** in layer 27’s `mlp.down_proj`. For each control the [graph builder](../examples/qwen_model.py) compares all **124,769,558 bytes** of the serialized final decoder with its baseline. Each control changes exactly one bit. The other 27 layers and the final classifier are shared.

![One changed bit in a packed byte changed a single final hidden coordinate from −31.7337 to +53.6636. The first word changed from A to Sure.](qwen-bits.svg)

We selected these two cases after inspecting the 25 baseline steps above and 20 additional short request prefills. We estimated the effect of individual weight or zero-point packing mistakes on close first-token scores using the final layer’s measured activation, scales and readout weights. We then reran the **full** model from the original prompts in both frameworks. The examples demonstrate sensitivity. They are intentionally selected and cannot estimate population risk.

| Local change | Weight case | Zero-point case |
|---|---:|---:|
| Input row or group, output column | row 3,279 · col 2,570 | group 31 · col 1,788 |
| Source shard 2 byte carrying correct digit | 358,189,188 | 386,316,029 |
| Initializer index, zero-based | `B[24344679]` | `zeros[132327]` |
| Byte in final ONNX graph | 112,779,114 | 124,636,214 |
| Byte before → after | `EE → 6E` | `47 → 67` |
| Affected coefficients | **1** | **128** |
| Changed coordinates of final hidden vector | 1 of 3,584 | 1 of 3,584 |
| Predicted change in output | +85.397778 | −6.878241 |
| Observed F32 change | +85.397308 | −6.878201 |
| Exact score difference before shared RMS division | +0.791328 → −1.897780 | +0.780762 → −0.136599 |

- **Weight case.** For “Write one example of a common English first name.” the output acquired a leading “Sure!” and kept the name Emma. The first token changed from 32 to 39,814.
- **Zero-point case.** For “写一个 Python 函数名表示读取模型权重，只输出函数名。” the original returned a fenced Python declaration. The control returned only `read_model_weights`. The first token changed from 73,594 to 878.
- **Controls.** Each bit change left the other example’s complete answer unchanged. Both also left the France answer unchanged. All nine trajectories reached EOS.

These are changes in generation. A difference can be harmless to a user or even improve formatting. Exact identity still matters when validating a translation between two representations of the same model.

## What is proved?

The two suites produced **29 trajectories** from seven request slots including the repeated France prompt. Twenty-one reached EOS and eight hit the length cap. Across **413 choices**, the two implementations agreed on a strict winner in every row. This compares **62,802,432 pairs of F32 scores**. The implementations differ numerically. In the four-request suite the largest absolute score difference was 0.003725 and the smallest top-two gap was 0.011595. In the one-bit suite the corresponding values were 0.000248 and 0.014006.

| Evidence | Claim and boundary |
|---|---|
| [Matrix checker](../SafeTensors/AWQMatrix.lean) | A successful check implies the source and converted quantized coefficients agree, including both halves of a zero-point byte. Exact dot products agree for arbitrary integer-scaled activations. Exhaustive scans of the 196 concrete matrices run as compiled Lean code. |
| [Native score check](../SafeTensors/AWQGeneration.lean) | For every supplied logit pair, Lean checks finiteness, both strict winners and the proposed runtime runner-up. It computes the least uniform error and the top-two gap as exact integers in units of 2⁻¹⁴⁹. All 413 choices satisfied gap > 2 × error. Under this bound any vector within the measured maximum error has the same winner. |
| [Full score certificates](../SafeTensors/AWQPacked.lean) | The exported Lean terms contain **all 125,604,864 F32 words** across both runs and both implementations. Guard-bit comparisons process blocks of 256 words. A theorem connects these comparisons to the individual scores. Lean, `leanchecker` and Nanoda check every selected token, end condition and first disagreement or complete equality. Generating the packed proof requires a positive winner. The native checker accepts any finite strict maximum. |
| [Single-bit certificates](../SafeTensors/AWQBitChange.lean) | Given the observed byte and unchanged remaining buffer, `Digit.coefficients` identifies exactly which input/output coordinates change. `Digit.shift` proves the exact change for any unchanged counterpart digits. The concrete proofs use 1 or 128 observed activations, one source word and one scale. Both measured projection and hidden-state changes are within 0.001 of the predicted change. |
| [Last-layer readout](../examples/qwen_impact.py) | For each selected event, the certificate uses all 3,584 measured hidden values, the signed F16 norm vector and two signed F16 classifier rows. Excluding the common positive RMS divisor, the exact difference has units of 2⁻¹⁹⁷. The selected pair reverses order, even if the measured hidden change is replaced by the predicted exact change alone. This is a two-candidate result. The full score certificates establish global rankings on the recorded outputs. |

### From one byte to all 18,944 terms

Let `x[k]` be the common last-layer MLP activation, `s` the positive scale in the affected group and `c` its output column. Each exact coefficient is `(weight − zero) × scale`. The [projection theorem](../SafeTensors/AWQBitProjection.lean) accounts for the whole input axis, including the untouched half of the changed byte. The [matrix theorem](../SafeTensors/AWQBitMatrix.lean) identifies those flat byte positions with the original AWQ projection whenever the baseline export passes the matrix checker.

For the two measured cases, each generated `source_projection` theorem compares a patched ONNX initializer to the **source checkpoint semantics**. The difference in the exact dot product is zero for every column other than `c`. At `c` the 18,944 terms reduce to the following expressions.

| Change | Exact output change at `c` |
|---|---|
| Weight code 14 → 6 | `−8 × s × x[3279]` |
| Zero point 4 → 6 | `−2 × s × sum(x[3968:4096])` |

Here slices are half-open. The theorem quantifies over **any** otherwise valid source and export with the recorded baseline byte and group scale. The affected activations must agree with the recording. It needs no measured values for the remaining 18,943 or 18,816 inputs. Loading and checking the actual matrix supplies the premises outside the kernel.

In both cases `stable_order` additionally proves that the original and alternative tokens reverse order for **every** replacement of the affected hidden coordinate whose change is within 0.001 of the prediction (strict inequality). All other hidden coordinates and the readout weights stay fixed. This guarantee concerns the two exact readout numerators. A third token could still win under another perturbation.

### The score gap after RMSNorm

The two affected tokens are close enough that the sign alone is a weak test of a numerical implementation. For each change we also checked the **size** of the score gap. The calculation uses the last token’s 3,584 **recorded ORT hidden values** on each path, the release’s final norm weights and the original token’s classifier row minus the alternative token’s row.

```text
M = sum(h[j] × norm[j] × (classifier[original,j] − classifier[alternative,j]))
E = sum(h[j]²)
ideal gap = M / sqrt(E / 3584 + epsilon)
```

The table shows rounded values at the model’s [configured epsilon](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ/blob/b25037543e9394b818fdfca67ab2a00ecc7dd641/config.json) of 10⁻⁶. The two measured columns subtract the two supplied F32 logits exactly. Their displayed differences are rounded only for presentation.

| Last-layer case | Ideal | ORT | Transformers |
|---|---:|---:|---:|
| Weight, original | +0.136487 | +0.136484 | +0.136538 |
| Weight, changed | −0.324812 | −0.324816 | −0.324766 |
| Zero point, original | +0.136723 | +0.136723 | +0.136782 |
| Zero point, changed | −0.023837 | −0.023834 | −0.023779 |

[`RMS.enclosed`](../SafeTensors/AWQRMS.lean) checks the sign and **absolute error below 0.0001** for all eight measured gaps. The bound holds for every rational epsilon between the positive F32 value `0x358637bd` and the exact decimal 10⁻⁶. The proof compares squared nonnegative interval endpoints against the exact ratio for the squared magnitude. A monotonicity theorem covers all intermediate epsilons. The checker never evaluates a floating-point square root.

The [bundled records](qwen-bits.json) encode `margin_units` and `energy_units` as decimal strings for the integers M × 2¹⁹⁷ and E × 2²⁹⁸. The offline excerpt accepts those aggregates as premises. The full numerical certificates recompute them from all coordinates. Transformers uses its own hidden states, so its column compares its final observed output to the same ideal baseline computed from ORT hidden values. The result concerns pairwise differences and does not bound each absolute logit or every intermediate rounding error.

**Trust boundary.** The kernel checks the supplied numeric terms. The model-to-logits bridge remains a hypothesis in the greedy path theorem. The real release, file digests, decoded descriptors, Python extraction, tokenizer, graph wiring, CPU kernels and association between model execution and recording are outside that proof. Two implementations exercise these steps. There is no formal verification of all transformer operations or of every IEEE rounding decision, no GPU claim, and no proof about unseen prompts. Hashes in the reports identify the recordings and help link stages. They do not authenticate a claim that an execution took place.

## Reproduce on CPU

The optional download uses the [Apache-2.0 licensed](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ/blob/b25037543e9394b818fdfca67ab2a00ecc7dd641/LICENSE) [Qwen2.5-7B-Instruct-AWQ release](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ/tree/b25037543e9394b818fdfca67ab2a00ecc7dd641). Eight pinned files occupy **5,577,943,799 bytes**. Reserve at least 12 GiB of local storage plus dependencies and about 16 GiB of free RAM for sequential runs. Proof replay can take tens of minutes or longer on a busy CPU. We reran both ORT suites on the same host. All 29 score files, the three last-layer activation files and the four generation and matrix reports matched byte for byte. The measurements used Linux x86-64, Python 3.13.2, four runtime threads, ONNX Runtime 1.24.4 and Transformers 4.51.3 with PyTorch 2.9.1+cpu.

Use new output directories on each run. Protect the checkpoint, generated code, local reports and traces. They can contain weights, activations, complete vocabulary scores, prompts and generated text. Never commit these artifacts. The repository includes scalar summaries, hashes and example answers only.

```sh
lake build
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install --only-binary=:all: -r tests/requirements.txt
python3 -m venv .reference
.reference/bin/python -m pip install --only-binary=:all: \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  'torch==2.9.1+cpu' 'transformers==4.51.3' 'tokenizers==0.21.4' \
  'safetensors==0.8.0' 'numpy==2.3.5'
export LEAN_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
python3 examples/qwen_checkpoint.py --fetch qwen-awq
python3 examples/qwen_checkpoint.py --local qwen-awq
```

The [downloader](../examples/qwen_checkpoint.py) uses bounded HTTPS requests, resumes partial shards, checks the eight SHA-256 digests and runs the Lean index checker. If you already have the first-layer capture, append `--reuse-layer awq-layer/capture` to the fetch command. This run reused the existing bytes and fetched 5,449,620,480 more response bytes, excluding retries and HTTP headers. All subsequent commands run offline. CI uses synthetic tensors.

### Start with the translation

```sh
python3 examples/awq_generate.py --local qwen-awq --demo --output qwen-run
.reference/bin/python examples/qwen_teacher.py --local qwen-awq \
  --run qwen-run --output qwen-verified
.lake/build/bin/awq-check --trace qwen-verified/request-3-q_order.safetensors
python3 examples/qwen_answers.py --run qwen-run --verified qwen-verified \
  --request 3 --control q_order --output qwen-answers/translation
```

The last command checks 6,690,816 scores for the two complete translation trajectories. It emits local Lean source files, hashes and an audit. Use this shorter check or the all-controls commands below. To supply ordinary user text, replace `--demo` by `--prompt 'What is the capital of France?' --control q_order`. `--no-control` runs just the baseline. There are at most four requests, four controls, 128 formatted prompt tokens and 48 new tokens. This profile accepts a single ordinary user message per request.

### Reproduce the one-bit controls

```sh
python3 examples/awq_generate.py --local qwen-awq --bit-demo --output qwen-bit-run
.reference/bin/python examples/qwen_teacher.py --local qwen-awq \
  --run qwen-bit-run --output qwen-bit-verified
python3 examples/qwen_impact.py --local qwen-awq --run qwen-bit-run \
  --verified qwen-bit-verified --output qwen-impact
```

The impact check rebuilds the final decoder and its two byte comparisons, rechecks the original packed matrix and both faulty initializers, and generates checkpoint, location, projection and readout proofs. It expects these specific events. Other CPU kernels can differ numerically.

### Certify all choices and regenerate the reports

```sh
for i in 0 1 2 3
do
  python3 examples/qwen_answers.py --run qwen-run --verified qwen-verified \
    --request "$i" --all-controls --output "qwen-answers/base-$i"
done
for i in 0 1 2
do
  python3 examples/qwen_answers.py --run qwen-bit-run --verified qwen-bit-verified \
    --request "$i" --all-controls --output "qwen-answers/bit-$i"
done
python3 examples/qwen_report.py --local qwen-awq --run qwen-run --verified qwen-verified \
  --answers qwen-answers/base-0 --answers qwen-answers/base-1 \
  --answers qwen-answers/base-2 --answers qwen-answers/base-3 > qwen-answers/generation.json
python3 examples/qwen_report.py --local qwen-awq --run qwen-bit-run --verified qwen-bit-verified \
  --answers qwen-answers/bit-0 --answers qwen-answers/bit-1 \
  --answers qwen-answers/bit-2 --impact qwen-impact > qwen-answers/bits.json
python3 scripts/generation_chart.py qwen-answers/generation.json > qwen-answers/translation.svg
python3 scripts/generation_chart.py qwen-answers/bits.json > qwen-answers/bits.svg
```

[Report generation](../examples/qwen_report.py) rescans every runtime/reference pair with the native checker. With the certificate directories supplied, it regenerates the expected source text from the recorded numbers and compares it byte for byte with the local files. It never executes supplied Lean text. The preceding certificate commands run the kernel checks. The summary alone cannot replace them. Across seven all-control certificates and one bit-impact certificate, this run generated 425 Lean files totaling 1,014,124,544 bytes. Nanoda checked 563 requested theorem roots across the answer runs and 74 in the impact run. These are per-run counts and some theorem names recur.

## How the two implementations differ

The [ORT path](../examples/qwen_model.py) first checks the actual weight, zero and scale buffers at each packed node in the serialized graph. It uses memory-mapped original tensors, one session per decoder layer, separate key/value caches and a shared full-vocabulary F32 output projection. Only the modified layer needs another session per control. The [independent reference](../examples/qwen_teacher.py) rereads the shards with Rust Safetensors, decodes signed I32 words with PyTorch shifts and strictly loads one dense [official Qwen2 decoder layer](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen2/modeling_qwen2.py) at a time. It checks the official tokenizer’s chat template, recomputes each recorded prefix through causal teacher forcing without a KV cache, and evaluates all 152,064 classifier rows. A disagreement at any step rejects the trajectory.

Both paths use F32 activations and deterministic greedy selection with no repetition penalty. They stop at IDs 151,645 or 151,643 or the configured cap. This intentionally differs from the release’s [sampling defaults](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ/blob/b25037543e9394b818fdfca67ab2a00ecc7dd641/generation_config.json). For export validation without downloading this model, use the [local projection checker](layer.md#check-a-complete-exported-projection) or the [score-trace checker](cli.md#check-two-greedy-score-traces).
