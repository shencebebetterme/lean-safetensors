import SafeTensors.AWQGroup
import SafeTensors.AWQScale

/-!
Translation validation of an entire AWQ projection, including the packed
two-group zero-point bytes of MatMulNBits. Group size is 128. This profile
requires an even, positive number of groups and complete 8-output words.
-/

namespace SafeTensors.AWQ

/-- Read just the byte containing the requested nibble. This avoids
constructing an I32 in the inner loop of the full-matrix validator. -/
def Field.digit {r c : Nat} (a : Field r c 4) (i : Fin r) (p : Fin c) (j : J) : U4 :=
  let slot := slot j
  let b := a.byte i p ⟨slot.val / 2, by omega⟩
  if slot.val % 2 = 0 then lower b else upper b

theorem Field.digit_spec {r c : Nat} (a : Field r c 4) (i : Fin r) (p : Fin c) (j : J) :
    a.digit i p j = (a.word i p).read j := by
  obtain ⟨u,v,w,x,y,z,s,t⟩ := (a.word i p).nibbles
  revert j
  simp only [Fin.forall_fin_succ, Fin.forall_fin_zero, and_true]
  exact ⟨u.symm, y.symm, v.symm, z.symm, w.symm, s.symm, x.symm, t.symm⟩

structure Matrix (pairs packs : Nat) where
  qweight : Field (128 * (2 * pairs)) packs 4
  qzeros : Field (2 * pairs) packs 4
  scales : Field (2 * pairs) (8 * packs) 2
  packed : Field (8 * packs) (64 * (2 * pairs)) 1
  zeros : Field (8 * packs) pairs 1
  widened : Field (8 * packs) (2 * pairs) 4

namespace Matrix
variable {h n : Nat} (a : Matrix h n) (g : Fin (2 * h)) (p : Fin n)

def row (k : K) : Fin (128 * (2 * h)) := ⟨input g.val k, by unfold input; omega⟩

def byteIndex (i : P) : Fin (64 * (2 * h)) := ⟨64 * g.val + i.val, by omega⟩

def zeroCode (j : J) : U4 :=
  let z := a.zeros.byte (Group.col p j) ⟨g.val / 2, by omega⟩ 0
  if g.val % 2 = 0 then lower z else upper z

def source : Source where
  qweight k := a.qweight.word (row g k) p
  qzeros := a.qzeros.word g p
  scales j := a.scales.half g (Group.col p j)

def target : Target where
  weights j i := a.packed.byte (Group.col p j) (byteIndex g i) 0
  zeros j := pair (a.zeroCode g p j) 0
  scales j := (a.widened.word (Group.col p j) g).bits

def checkByte (j : J) (i : P) : Bool :=
  decide (a.packed.byte (Group.col p j) (byteIndex g i) 0 =
    pair (a.qweight.digit (row g (even i)) p j) (a.qweight.digit (row g (odd i)) p j))

def checkColumn (j : J) : Bool :=
  let scale := a.scales.half g (Group.col p j)
  scale.positive &&
    decide ((a.widened.word (Group.col p j) g).bits = scale.scaleBits) &&
    decide (a.zeroCode g p j = a.qzeros.digit g p j) &&
    (List.finRange 64).all (a.checkByte g p j)

def check : Bool :=
  (List.finRange (2 * h)).all fun i =>
    (List.finRange n).all fun q => (List.finRange 8).all (a.checkColumn i q)

theorem column (ok : a.check = true) (j : J) :
    ((a.source g p).scales j).positive = true ∧
    (a.target g p).scales j = ((a.source g p).scales j).scaleBits ∧
    a.zeroCode g p j = (a.source g p).qzeros.read j ∧
    ∀ i, (a.target g p).weights j i = (repackMatrix (a.source g p)).weights j i := by
  have groups := List.all_eq_true.mp ok g (List.mem_finRange _)
  have packs := List.all_eq_true.mp groups p (List.mem_finRange _)
  have checked := List.all_eq_true.mp packs j (List.mem_finRange _)
  simp only [checkColumn, Bool.and_eq_true, decide_eq_true_eq, Field.digit_spec] at checked
  refine ⟨checked.1.1.1, checked.1.1.2, checked.1.2, ?_⟩
  intro i
  have byte := List.all_eq_true.mp checked.2 i (List.mem_finRange _)
  simp only [checkByte, decide_eq_true_eq, Field.digit_spec] at byte
  exact byte

/-- Every byte, scale bit pattern and zero digit of the serialized
initializer agrees with AWQ repacking for this group. -/
theorem conversion (ok : a.check = true) :
    a.target g p = repackMatrix (a.source g p) := by
  have weights : (a.target g p).weights = (repackMatrix (a.source g p)).weights :=
    funext fun j => funext (a.column g p ok j).2.2.2
  have zeros : (a.target g p).zeros = (repackMatrix (a.source g p)).zeros := by
    funext j
    exact congrArg (pair · 0) (a.column g p ok j).2.2.1
  have scales : (a.target g p).scales = (repackMatrix (a.source g p)).scales :=
    funext fun j => (a.column g p ok j).2.1
  change Target.mk (a.target g p).weights (a.target g p).zeros (a.target g p).scales = _
  rw [weights, zeros, scales]

/-- Both nibbles in each zero-point byte are meaningful. -/
theorem zero_pair (ok : a.check = true) (b : Fin h) (j : J) :
    a.zeros.byte (Group.col p j) b 0 =
      pair ((a.qzeros.word ⟨2 * b.val, by omega⟩ p).read j)
        ((a.qzeros.word ⟨2 * b.val + 1, by omega⟩ p).read j) := by
  let u : Fin (2 * h) := ⟨2 * b.val, by omega⟩
  let v : Fin (2 * h) := ⟨2 * b.val + 1, by omega⟩
  have eqU : (⟨u.val / 2, by omega⟩ : Fin h) = b := by apply Fin.ext; simp [u]
  have eqV : (⟨v.val / 2, by omega⟩ : Fin h) = b := by apply Fin.ext; simp only [v]; omega
  change _ = pair ((a.source u p).qzeros.read j) ((a.source v p).qzeros.read j)
  rw [←(a.column u p ok j).2.2.1, ←(a.column v p ok j).2.2.1]
  simp only [zeroCode, eqU, eqV,
    ite_eq_left (show u.val % 2 = 0 by simp [u]),
    ite_eq_right (show ¬ v.val % 2 = 0 by simp only [v]; omega), pair_split]

/-- Every group contributes the same exact numbers for any integer-scaled
input. A shared dyadic unit can encode any vector of finite binary32 values. -/
theorem group_dot (ok : a.check = true) (x : K → Int) (j : J) :
    dot x (a.target g p).coeff j = dot x (a.source g p).matrixCoeff j := by
  rw [a.conversion g p ok]
  exact repackMatrix_dot _ _ _ (a.column g p ok j).1

theorem projection (ok : a.check = true) (x : Fin (2 * h) → K → Int) (j : J) :
    ((List.finRange (2 * h)).map fun i => dot (x i) (a.target i p).coeff j).sum =
    ((List.finRange (2 * h)).map fun i => dot (x i) (a.source i p).matrixCoeff j).sum := by
  simp only [a.group_dot _ p ok]

/-- The physical [N,G,64] layout used by the reader is the row-major
flattening of that exact three-dimensional initializer. -/
theorem flat_index (j : J) (i : P) :
    rowMajor [(Group.col p j).val, g.val, i.val] [8*n,2*h,64] =
      (Group.col p j).val * (64 * (2*h)) + (byteIndex g i).val := by
  simp [rowMajor, byteIndex, Nat.mul_comm 64]

end Matrix
end SafeTensors.AWQ
