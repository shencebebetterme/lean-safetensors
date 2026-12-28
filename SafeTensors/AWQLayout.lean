import SafeTensors.AWQ
import SafeTensors.Locate

/-!
From the logical input and output of a projection to a group, an I32 word
and a lane. A cell is specified by the *inverse* lookup of every byte.
-/

namespace SafeTensors.AWQ

def Cell (r : Inspection) (t : Tensor) (row col width addr : Nat) : Prop :=
  Index [row,col] t.shape ∧ ∀ b < width,
    r.owner? (addr + b) = some t ∧ addr + b < r.fileBytes ∧
    t.locateBit ((addr + b - (t.fileOffsets r.headerBytes).1) * 8) =
      ⟨rowMajor [row,col] t.shape, [row,col], 8 * b⟩

theorem matrix_cell {r : Inspection} {t : Tensor} {rows cols width i j : Nat}
    (mem : t ∈ r.tensors) (shape : t.shape = [rows,cols]) (bits : t.dtype.bits = width * 8)
    (hi : i < rows) (hj : j < cols) :
    Cell r t i j width ((t.fileOffsets r.headerBytes).1 + (i * cols + j) * width) := by
  have ix : Index [i,j] t.shape := by
    rw [shape]
    exact .axis hi (.axis hj .scalar)
  have row : rowMajor [i,j] t.shape = i * cols + j := by simp [shape, rowMajor]
  refine ⟨ix, ?_⟩
  intro b hb
  have bit : 8 * b < t.dtype.bits := by omega
  have offset : (rowMajor [i,j] t.shape * t.dtype.bits + 8 * b) / 8 =
      (i * cols + j) * width + b := by rw [row, bits, ←Nat.mul_assoc]; omega
  have h := element_access r.checked mem ix bit r.headerBytes
  rw [offset, Nat.add_sub_of_le r.framed, ←Nat.add_assoc] at h
  refine ⟨Inspection.owner_iff.mpr ⟨mem, by omega, h.2.1⟩, h.2.2, ?_⟩
  rw [Nat.add_assoc, Nat.add_sub_cancel_left, Nat.add_mul, Nat.mul_comm b,
    Nat.mul_assoc, ←bits, ←row]
  exact Tensor.locateBit_inverse ix bit

def input (group : Nat) (k : K) : Nat := 128 * group + k.val
def output (pack : Nat) (j : J) : Nat := 8 * pack + j.val

@[simp] theorem group_input (group : Nat) (k : K) : input group k / 128 = group := by
  unfold input
  omega

theorem pack_output (pack : Nat) (j : J) :
    output pack j / 8 = pack ∧ output pack j % 8 = j.val := by
  unfold output
  omega

/-- In the single-group MatMulNBits initializer B[N, 1, 64], the
physical output column is first and the row parity chooses the nibble. -/
theorem target_index {packs : Nat} (p : Fin packs) (k : K) (j : J) :
    Index [output p.val j, 0, (packet k).val] [8 * packs, 1, 64] ∧
    rowMajor [output p.val j, 0, (packet k).val] [8 * packs, 1, 64] =
      output p.val j * 64 + k.val / 2 ∧
    2 * (packet k).val + k.val % 2 = k.val := by
  exact ⟨.axis (by unfold output; omega) (.axis (by decide) (.axis (packet k).isLt .scalar)),
    by simp [rowMajor, packet], Nat.div_add_mod _ _⟩

/-- A projection with complete groups and complete packs, in one shard. -/
structure Projection (r : Inspection) (groups packs : Nat) where
  weight : Tensor
  zero : Tensor
  scale : Tensor
  weight_mem : weight ∈ r.tensors
  zero_mem : zero ∈ r.tensors
  scale_mem : scale ∈ r.tensors
  weight_dtype : weight.dtype = .I32
  zero_dtype : zero.dtype = .I32
  scale_dtype : scale.dtype = .F16
  weight_shape : weight.shape = [128 * groups,packs]
  zero_shape : zero.shape = [groups,packs]
  scale_shape : scale.shape = [groups,8 * packs]

namespace Projection
variable {r : Inspection} {groups packs : Nat} (m : Projection r groups packs)

/-- Each selected weight word is at a stride of 4 * packs bytes. -/
theorem weight_cell (g : Fin groups) (p : Fin packs) (k : K) :
    Cell r m.weight (input g.val k) p.val 4
      ((m.weight.fileOffsets r.headerBytes).1 +
        (input g.val k * packs + p.val) * 4) :=
  matrix_cell m.weight_mem m.weight_shape (by rw [m.weight_dtype]; rfl)
    (by unfold input; omega) p.isLt

theorem zero_cell (g : Fin groups) (p : Fin packs) (k : K) :
    Cell r m.zero (input g.val k / 128) p.val 4
      ((m.zero.fileOffsets r.headerBytes).1 + (g.val * packs + p.val) * 4) := by
  rw [group_input]
  exact matrix_cell m.zero_mem m.zero_shape (by rw [m.zero_dtype]; rfl) g.isLt p.isLt

/-- Scale columns stay in logical order, with no nibble permutation. -/
theorem scale_cell (g : Fin groups) (p : Fin packs) (k : K) (j : J) :
    Cell r m.scale (input g.val k / 128) (output p.val j) 2
      ((m.scale.fileOffsets r.headerBytes).1 + (g.val * (8 * packs) + output p.val j) * 2) := by
  rw [group_input]
  exact matrix_cell m.scale_mem m.scale_shape (by rw [m.scale_dtype]; rfl) g.isLt
    (by unfold output; omega)

end Projection
end SafeTensors.AWQ
