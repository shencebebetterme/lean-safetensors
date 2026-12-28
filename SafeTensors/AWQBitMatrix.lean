import SafeTensors.AWQMatrix
import SafeTensors.AWQBitProjection

/-!
The physical initializer used in a one-bit comparison is the initializer of
a Matrix. Flattening a reduction over its packed bytes equals grouping the
original AWQ words. This lets the fault theorem refer to the source model.
-/

namespace SafeTensors.AWQ

/-- Total extension used by the patch operation. All reads in the matrix theorem are in bounds. -/
def Field.buffer {n m : Nat} (f : Field n m 1) (i : Nat) : UInt8 :=
  if h : i < f.data.size then f.data[i] else 0

theorem Field.read_buffer {n m : Nat} (f : Field n m 1) (i : Fin n) (j : Fin m) :
    f.buffer (i.val * m + j.val) = f.byte i j 0 := by
  have lim : i.val * m + j.val < f.data.size := by
    have h := Nat.mul_le_mul_right m i.isLt
    rw [Nat.succ_mul] at h
    rw [f.extent, Nat.mul_one]
    omega
  simp [buffer, lim, byte]

namespace Matrix
open Single
variable {h n : Nat} (a : Matrix h n) (g : Fin (2 * h)) (p : Fin n) (j : J)

def field (zero : Bool) :=
  if zero then a.zeros.buffer else a.packed.buffer

def stride (pairs : Nat) (zero : Bool) : Nat :=
  if zero then pairs else 64 * (2 * pairs)

def counterpart (zero : Bool) (col : Fin (8 * n)) (k : Nat) : U4 :=
  if zero then flat a.packed.buffer (64 * (2 * h)) col.val k
  else flat a.zeros.buffer h col.val (k/128)

def scalesAt (col : Fin (8 * n)) (i : Nat) : Int :=
  if b : i < 2 * h then units32 (a.widened.word col ⟨i,b⟩).bits else 0

theorem read_weight (k : K) :
    flat a.packed.buffer (64 * (2*h)) (Group.col p j).val (input g.val k) =
      atRow ((a.target g p).weights j (packet k)) k := by
  have off : input g.val k / 2 = (byteIndex g (packet k)).val := by
    simp only [input, byteIndex, packet]
    omega
  have parity : input g.val k % 2 = 1 ↔ ¬ k.val % 2 = 0 := by unfold input; omega
  simp only [flat, off, Field.read_buffer, target, atRow, parity, ite_not]

theorem read_zero :
    flat a.zeros.buffer h (Group.col p j).val g.val = lower ((a.target g p).zeros j) := by
  let b : Fin h := ⟨g.val / 2, by omega⟩
  have parity : g.val % 2 = 1 ↔ ¬ g.val % 2 = 0 := by omega
  have same := a.zeros.read_buffer (Group.col p j) b
  simp only [flat, show g.val / 2 = b.val from rfl, same, target, lower_pair, zeroCode,
             parity, ite_not]

theorem flat_coefficient (zero : Bool) (k : K) :
    coefficient zero (a.field zero) (stride h zero) (Group.col p j).val (input g.val k)
      (a.counterpart zero (Group.col p j) (input g.val k)) (a.scalesAt (Group.col p j) g.val) =
      (a.target g p).coeff k j := by
  have idx : input g.val k / 128 = g.val := by unfold input; omega
  have scale : a.scalesAt (Group.col p j) g.val = units32 ((a.target g p).scales j) := by
    simp [scalesAt, g.isLt, target]
  cases zero <;> simp only [field, stride, counterpart, coefficient, ite_true,
    Bool.false_eq_true, ite_false, idx, read_weight, read_zero, scale, Target.coeff, Target.code]

private theorem range_eq (len : Nat) :
    List.range len = (List.finRange len).map Fin.val := by
  induction len with
  | zero => rfl
  | succ n ih =>
    rw [List.range_succ, List.finRange_succ_last, List.map_append, List.map_map, ih]
    rfl

/-- Decompose the complete input axis into consecutive 128-row blocks. -/
private theorem grouped (len : Nat) (f : Nat → Int) :
    ((List.range (128 * len)).map f).sum =
      ((List.finRange len).map fun i =>
        ((List.finRange 128).map fun k => f (input i.val k)).sum).sum := by
  induction len with
  | zero => rfl
  | succ n ih =>
    rw [Nat.mul_succ, List.range_add, List.map_append, List.sum_append, ih,
        List.finRange_succ_last (n := n), List.map_append, List.sum_append, List.map_map,
        List.map_map, range_eq 128, List.map_map]
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Int.add_zero]
    rfl

/-- A successful native matrix check identifies the unmodified full dot
product with the AWQ source projection, for either kind of fault. -/
theorem flat_source (d : Digit) (ok : a.check = true) (x : Nat → Int) :
    d.dot (a.field d.zero) (stride h d.zero) (Group.col p j).val x
        (a.counterpart d.zero (Group.col p j)) (a.scalesAt (Group.col p j))
        (List.range (128 * (2*h))) =
      ((List.finRange (2 * h)).map fun i =>
        dot (fun k => x (input i.val k)) (a.source i p).matrixCoeff j).sum := by
  rw [← a.projection p ok (fun i k => x (input i.val k)) j, Digit.dot, grouped]
  apply congrArg List.sum
  apply List.map_congr_left
  intro i _
  unfold dot
  apply congrArg List.sum
  apply List.map_congr_left
  intro k _
  have idx : input i.val k / 128 = i.val := by unfold input; omega
  rw [idx, a.flat_coefficient i p j]

theorem checked_scale (ok : a.check = true) :
    a.scalesAt (Group.col p j) g.val = ((a.source g p).scales j).scaleUnits := by
  have eq : a.scalesAt (Group.col p j) g.val = units32 ((a.target g p).scales j) := by
    simp [scalesAt, g.isLt, target]
  rw [eq, (a.column g p ok j).2.1, (Half.scale_exact (a.column g p ok j).1).2.2]

def original (x : Nat → Int) : Int :=
  ((List.finRange (2*h)).map fun i =>
    dot (fun k => x (input i.val k)) (a.source i p).matrixCoeff j).sum

def patched (d : Digit) (offset : Nat) (x : Nat → Int) : Int :=
  d.dot (patch (a.field d.zero) offset d.after) (stride h d.zero) (Group.col p j).val x
    (a.counterpart d.zero (Group.col p j)) (a.scalesAt (Group.col p j))
    (List.range (128 * (2*h)))

/-- Compare the exact source AWQ projection against the packed initializer
with one changed bit. The activation list on the right is either the one
affected input or the ordered 128 inputs sharing one zero point. -/
theorem patch_delta (d : Digit) (ok : a.check = true) (valid : d.check = true)
    (c r : Nat) (hr : r < 2 * stride h d.zero)
    (before : a.field d.zero (c * stride h d.zero + r / 2) = d.before)
    (side : d.upperSlot = decide (r % 2 = 1)) (x : Nat → Int)
    (scale : (Group.col p j).val = c →
      a.scalesAt (Group.col p j) (if d.zero then r else r / 128) = d.scale.scaleUnits) :
    a.patched p j d (c * stride h d.zero + r / 2) x - a.original p j x =
      if (Group.col p j).val = c then
        d.adjustment ((List.range' (d.first r) d.width).map x) else 0 := by
  have size : 128 * (2*h) = d.inputs (stride h d.zero) := by
    cases hz : d.zero <;>
      simp only [Digit.inputs, stride, hz, ite_true, Bool.false_eq_true, ite_false] <;> omega
  rw [patched, original, ← a.flat_source p j d ok x, size]
  exact d.full_delta valid (a.field d.zero) _ _ _ hr before side _ _ _ _ scale

end Matrix
end SafeTensors.AWQ
