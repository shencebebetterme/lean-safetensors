# lean-safetensors

Check whether a decoded Safetensors header exactly describes a file's payload. A model registry can detect overlapping weights, uncovered bytes, misaligned packed tensors and short downloads before asking a runtime to load a model.

The Lean 4.35.0 project has no external Lake dependencies. Run `scripts/check.sh` to build it, run regression examples, inspect transitive theorem axioms and replay the compiled modules in the Lean kernel.

- [Model](SafeTensors/Model.lean) gives an order-independent layout specification and covers all 22 dtypes of [safetensors 0.8.0](https://github.com/safetensors/safetensors/blob/v0.8.0/safetensors/src/tensor.rs).
- [Validator](SafeTensors/Check.lean) proves `validate xs n = none ↔ Layout 0 n xs` for every list of decoded tensors and payload length.
- [Access](SafeTensors/Access.lean) proves unique byte ownership, row-major access bounds and inclusive HTTP ranges for nonempty tensors.
- [Frame](SafeTensors/Frame.lean) and [payload](SafeTensors/Payload.lean) prove round trips for the little-endian size prefix, opaque header and payload split, and descriptor-driven payload slices.

The specification assumes decoded names, tags, dimensions and offsets. It does not verify a JSON parser, filesystem I/O, tensor values or an upstream implementation.
