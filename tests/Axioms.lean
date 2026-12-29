import SafeTensors
import Lean

open Lean SafeTensors

#print axioms validate_iff
#print axioms unique_owner
#print axioms element_access
#print axioms range_safe
#print axioms Inspection.absolute_range
#print axioms Inspection.absolute_element
#print axioms readLength_sound
#print axioms split_frame
#print axioms frame_split
#print axioms validate_pack
#print axioms unpack_pack
#print axioms pack_unpack
#print axioms sum_bytes
#print axioms coordinates_spec
#print axioms Index.coordinates_rowMajor
#print axioms rowMajor_injective
#print axioms Tensor.locateBit_inverse
#print axioms Inspection.owner_exists_iff
#print axioms Inspection.locate_file_bit
#print axioms BitSpan.trim_spec
#print axioms BitSpan.minimal
#print axioms Tensor.selectRows_iff
#print axioms Tensor.selectRows_bounds
#print axioms Tensor.selectRows_index_iff
#print axioms Tensor.selectRows_bits
#print axioms Tensor.selectRows_empty_iff
#print axioms Inspection.row_range
#print axioms Inspection.row_byte_iff
#print axioms Shards.row_owners
#print axioms Shards.checkMap_iff
#print axioms Shards.validateIndex_iff
#print axioms Shards.declared_iff_present
#print axioms Shards.total_size
#print axioms Certificate.validate_of_scan
#print axioms Certificate.validateIndex
#print axioms AWQ.Word.signed_shift
#print axioms AWQ.Word.read_pack
#print axioms AWQ.Word.pack_read
#print axioms AWQ.Half.widen_exact
#print axioms AWQ.repack_digits
#print axioms AWQ.repack_dot
#print axioms AWQ.basis_complete
#print axioms AWQ.wrong_column
#print axioms AWQ.Projection.weight_cell
#print axioms AWQ.Projection.zero_cell
#print axioms AWQ.Projection.scale_cell
#print axioms AWQ.represents_unique
#print axioms AWQ.Witness.initializers
#print axioms AWQ.Witness.exact_output
#print axioms AWQ.Witness.same_bits_iff
#print axioms AWQ.Witness.differences_eq
#print axioms AWQ.Witness.basis_output
#print axioms AWQ.Projection.placed_layout
#print axioms AWQ.Group.covers
#print axioms AWQ.Group.accepted
#print axioms AWQ.Group.initializers
#print axioms AWQ.Group.preserves
#print axioms AWQ.Group.identity
#print axioms AWQ.Group.all_ones
#print axioms AWQ.Group.naive_output
#print axioms AWQ.Group.same_bits_iff
#print axioms AWQ.Group.errorCount_eq
#print axioms AWQ.universal_columns
#print axioms AWQ.harmless_iff
#print axioms AWQ.errors_bound
#print axioms AWQ.Group.error_limit
#print axioms AWQ.dense_fixed
#print axioms AWQ.dense_limit
#print axioms AWQ.Field.digit_spec
#print axioms AWQ.Half.subnormal_exact
#print axioms AWQ.Half.scale_exact
#print axioms AWQ.repackMatrix_normal
#print axioms AWQ.repackMatrix_exact
#print axioms AWQ.repackMatrix_dot
#print axioms AWQ.Matrix.conversion
#print axioms AWQ.Matrix.zero_pair
#print axioms AWQ.Matrix.projection
#print axioms AWQ.Matrix.flat_index
#print axioms AWQ.Activation.Batch.preserved
#print axioms AWQ.Activation.Probe.shared_zeros
#print axioms AWQ.Activation.Probe.preserved

#print axioms AWQ.Greedy.Winner.unique
#print axioms AWQ.Greedy.Row.maximum
#print axioms AWQ.Greedy.Row.valid
#print axioms AWQ.Greedy.Row.winners
#print axioms AWQ.Greedy.Row.robust
#print axioms AWQ.Greedy.Trace.length
#print axioms AWQ.Greedy.Trace.accepted
#print axioms AWQ.Greedy.Trace.generation
#print axioms AWQ.Greedy.Trace.path_unique
#print axioms AWQ.Greedy.Trace.recorded
#print axioms AWQ.Greedy.Trace.robustPath
#print axioms AWQ.Greedy.Trace.token_wins
#print axioms AWQ.Greedy.Trace.reversal
#print axioms AWQ.Greedy.Packed.Within.word_lt
#print axioms AWQ.Greedy.Packed.Scores.checked
#print axioms AWQ.Greedy.Packed.Step.strict
#print axioms AWQ.Greedy.Packed.Step.reversed
#print axioms AWQ.Greedy.Packed.Run.checked
#print axioms AWQ.Greedy.Packed.Run.path
#print axioms AWQ.Half.signed_exact
#print axioms AWQ.Single.Digit.locality
#print axioms AWQ.Single.Digit.coefficients
#print axioms AWQ.Single.Digit.selected
#print axioms AWQ.Single.Digit.full_delta
#print axioms AWQ.Single.Readout.stable_order
#print axioms AWQ.Matrix.flat_coefficient
#print axioms AWQ.Matrix.flat_source
#print axioms AWQ.Matrix.patch_delta
#print axioms AWQ.Single.Digit.shift
#print axioms AWQ.Single.Digit.source_change
#print axioms AWQ.Single.Probe.exact
#print axioms AWQ.Single.Readout.unchanged
#print axioms AWQ.Single.Readout.shifted
#print axioms AWQ.Single.Readout.difference
#print axioms AWQ.Single.Readout.order
#print axioms AWQ.Single.Readout.margin_bound
#print axioms AWQ.Single.Readout.rms_terms
#print axioms AWQ.Single.RMS.endpoints
#print axioms AWQ.Single.RMS.enclosed

-- Audit all theorems in every imported project module, including private
-- lemmas. Fail on a project axiom or a transitive dependency outside Lean's
-- standard logical axioms, even when the build itself would only warn.
run_cmd do
  let env ← getEnv
  let mut count := 0
  for (decl, info) in env.constants.toList do
    unless info.isTheorem || info.isAxiom do continue
    let some idx := env.getModuleIdxFor? decl | continue
    unless (`SafeTensors).isPrefixOf env.header.moduleNames[idx.toNat]! do continue
    if info.isAxiom then throwError "unexpected axiom {decl}"
    for ax in ← collectAxioms decl do
      unless #[`propext, `Classical.choice, `Quot.sound].contains ax do
        throwError "{decl} depends on unexpected axiom {ax}"
    count := count + 1
  if count == 0 then throwError "no project theorems audited"
  logInfo "SafeTensors theorem dependencies checked"

#print axioms BF16.nearest_of_inside
#print axioms BF16.Nearest.unique
#print axioms BF16.grid32_exact
#print axioms BF16.rn32
#print axioms BF16.rnInt
#print axioms BF16.widen
#print axioms BF16.i8_exact
#print axioms BF16.u8_exact
#print axioms BF16.Params.scale_spec
#print axioms BF16.Params.correct
#print axioms BF16.bitsAt_le
#print axioms BF16.Matrix.maximum
#print axioms BF16.Matrix.cell
#print axioms BF16.Matrix.count
#print axioms BF16.Matrix.changed
#print axioms BF16.dense_spec
#print axioms BF16.Order.permutation
#print axioms BF16.Repair.origin
#print axioms BF16.Repair.source_dot
#print axioms BF16.fits_iff
#print axioms BF16.pairSafe_spec
#print axioms BF16.change_weight
#print axioms BF16.change_activation
#print axioms BF16.Train.rounding
#print axioms BF16.Train.positions
#print axioms BF16.Train.repaired
#print axioms BF16.Train.up_delta
#print axioms BF16.Train.down_delta
#print axioms BF16.Matrix.half_count
#print axioms BF16.Boundary.exact
#print axioms BF16.Boundary.different
#print axioms BF16.Boundary.invariant
#print axioms BF16.Summary.correct
#print axioms BF16.Summary.outside
#print axioms BF16.Compiler.Change.correct
#print axioms BF16.Train.Observation.first
#print axioms BF16.Train.Observation.second
#print axioms BF16.Train.Activation.correct
#print axioms BF16.Policy.changed_iff
#print axioms BF16.Policy.count
#print axioms BF16.Summary.changes
#print axioms BF16.Summary.covered
#print axioms BF16.Summary.changes_of_coverage
#print axioms BF16.Block.valid
#print axioms BF16.Block.cell
#print axioms BF16.Block.precise
#print axioms BF16.Block.observed
#print axioms BF16.Block.count

#print axioms Ties.frame_word
#print axioms Ties.Record.mapped
#print axioms Ties.Plan.equivalent_iff
#print axioms Ties.Plan.counter_complete
#print axioms Ties.Probe.difference
#print axioms Ties.Run.derivative
#print axioms Ties.split_agrees_iff
#print axioms Ties.Record.split_effect
#print axioms Ties.Record.refusal
#print axioms Ties.Record.distinguish
#print axioms Ties.Record.divergence
#print axioms Ties.sound
#print axioms Ties.complete
