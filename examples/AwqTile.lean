import AwqInputs

/-!
Physical Qwen coordinates and CPU observations from AwqInputs.lean.
The request covers a whole input group. This proof specializes it to the
eight-column pack containing output 509.
-/

open SafeTensors SafeTensors.AWQ CertifiedCheckpoint
namespace CertifiedAwq

theorem locations (k : K) (j : J) :
    Cell shard1.file proj.weight (128 + k.val) 63 4 (tile.fileOffset k) ∧
    Cell shard1.file proj.zero 1 63 4 tile.params.zeroAt ∧
    Cell shard1.file proj.scale 1 (504 + j.val) 2 (tile.params.scaleAt + 2 * j.val) ∧
    rowMajor [504 + j.val, 0, (packet k).val] [3584,1,64] =
      (tile.block (packet k)).packedAt + 64 * j.val := by
  have h := proj.placed_layout 1 63 tile addresses k j
  rw [group_input] at h
  exact h

theorem bytes (bad : Bool) :
    tile.recorded bad = repackWith (order bad) tile.source :=
  tile.initializers bad

theorem exact (x : K → Int) (j : J) :
    dot x (tile.recorded false).coeff j = dot x tile.source.coeff j :=
  tile.exact_dot x j

theorem runtime (k : K) (j : J) :
    represents (tile.observed false k j) (dot (basis k) tile.source.coeff j) = true ∧
    represents (tile.observed true k j)
      (tile.source.code k (channel j) * (tile.source.scales j).units) = true := by
  rw [dot_basis]
  exact ⟨tile.exact_output k j, tile.naive_output k j⟩

theorem bitwise (k : K) (j : J) (bits : Nat)
    (expected : represents bits (dot (basis k) tile.source.coeff j) = true) :
    tile.observed false k j = bits :=
  represents_unique (runtime k j).1 expected

theorem error_iff (k : K) (j : J) :
    tile.observed false k j ≠ tile.observed true k j ↔
      tile.source.code k j ≠ tile.source.code k (channel j) :=
  not_congr (tile.same_bits_iff k j)

theorem error_count :
    ((List.finRange 64).map fun p =>
      ((List.finRange 8).map fun j =>
        (if tile.source.code (even p) j = tile.source.code (even p) (channel j) then 0 else 1) +
        (if tile.source.code (odd p) j = tile.source.code (odd p) (channel j) then 0 else 1)).sum).sum =
      failures := tile.differences_eq.symm.trans observed_count

#print axioms locations
#print axioms bytes
#print axioms bitwise
#print axioms error_count
#print axioms counterexample
end CertifiedAwq
