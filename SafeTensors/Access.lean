import SafeTensors.Check

/-!
Safety at the consumer interface, including row-major indices for packed
4- and 6-bit dtypes. Only locations are modelled, never numeric tensor values.
-/

namespace SafeTensors

private theorem sum_perm {xs ys : List Nat} (h : xs.Perm ys) : xs.sum = ys.sum := by
  induction h with
  | nil => rfl
  | cons x _ ih => simp [ih]
  | swap x y xs => simp [Nat.add_left_comm]
  | trans _ _ h1 h2 => exact h1.trans h2

private theorem scan_sum {base limit : Nat} {xs : List Tensor}
    (h : scan base limit xs = none) :
    base + (xs.map Tensor.byteCount).sum = limit := by
  induction xs generalizing base with
  | nil =>
    rw [scan] at h
    (repeat' split at h) <;> first | contradiction | (simp; omega)
  | cons t ts ih =>
    obtain ⟨lo, ex, tail⟩ := (scan_cons ..).mp h
    have := ih tail
    have := ex.ordered
    rw [List.map_cons, List.sum_cons, Tensor.byteCount]
    omega

/-- The sum of all payload extents accounts for exactly the payload size. -/
theorem sum_bytes {xs : List Tensor} {n : Nat} (h : validate xs n = none) :
    (xs.map Tensor.byteCount).sum = n := by
  rw [← sum_perm ((byOffset_perm xs).map Tensor.byteCount)]
  simpa using scan_sum h

/-- Exactly one descriptor occurrence owns each payload byte. Counting
positions also rules out duplicated identical, nonempty descriptors. -/
theorem unique_owner {xs : List Tensor} {n i : Nat}
    (h : validate xs n = none) (hi : i < n) :
    (xs.filter (fun t => decide (t.owns i))).length = 1 := by
  have good := (validate_iff ..).mp h
  obtain ⟨t, ht, own⟩ := good.covers i (Nat.zero_le _) hi
  have mem : t ∈ xs.filter (fun u => decide (u.owns i)) :=
    List.mem_filter.mpr ⟨ht, decide_eq_true own⟩
  have sep := good.disjoint.filter (fun u => decide (u.owns i))
  have all : ∀ u ∈ xs.filter (fun u => decide (u.owns i)), u.owns i :=
    fun _ hu => of_decide_eq_true (List.mem_filter.mp hu).2
  generalize xs.filter (fun u => decide (u.owns i)) = ys at *
  cases ys with
  | nil => simp at mem
  | cons a ys =>
    cases ys with
    | nil => rfl
    | cons b ys =>
      have hab := (List.pairwise_cons.mp sep).1 b (by simp)
      have ha := all a (by simp)
      have hb := all b (by simp)
      unfold Tensor.separated at hab
      unfold Tensor.owns at ha hb
      omega

/-- A proper index has the right rank and is in bounds along every axis. -/
inductive Index : List Nat → List Nat → Prop
  | scalar : Index [] []
  | axis {i d : Nat} {is ds : List Nat}
      (lt : i < d) (tail : Index is ds) : Index (i :: is) (d :: ds)

/-- C-order linear element number. Mismatched ranks are excluded by `Index`. -/
def rowMajor : List Nat → List Nat → Nat
  | i :: is, _ :: ds => i * ds.prod + rowMajor is ds
  | _, _ => 0

theorem Index.lt_elements {is ds : List Nat} (h : Index is ds) :
    rowMajor is ds < ds.prod := by
  induction h with
  | scalar => decide
  | @axis i d is ds lt _ ih =>
    have hm := Nat.mul_le_mul_right ds.prod lt
    rw [Nat.succ_mul] at hm
    rw [rowMajor, List.prod_cons]
    omega

theorem no_index_of_empty {is ds : List Nat} (h : 0 ∈ ds) : ¬ Index is ds := by
  intro ix
  have := ix.lt_elements
  rw [(Tensor.prod_zero_iff _).mpr h] at this
  omega

/-- The half-open absolute byte interval of a tensor in its file. -/
def Tensor.fileOffsets (t : Tensor) (headerBytes : Nat) : Nat × Nat :=
  (8 + headerBytes + t.lo, 8 + headerBytes + t.hi)

/-- HTTP byte ranges have inclusive ends. Empty tensors issue no range. -/
def Tensor.httpRange? (t : Tensor) (headerBytes : Nat) : Option (Nat × Nat) :=
  if t.lo < t.hi then some (8 + headerBytes + t.lo, 8 + headerBytes + t.hi - 1)
  else none

theorem no_range_iff_empty {xs : List Tensor} {t : Tensor} {n : Nat}
    (h : validate xs n = none) (ht : t ∈ xs) (headerBytes : Nat) :
    t.httpRange? headerBytes = none ↔ 0 ∈ t.shape := by
  have ex := ((validate_iff ..).mp h).sized t ht
  have := ex.ordered
  rw [← ex.empty_iff, Tensor.httpRange?]
  split <;> simp <;> omega

theorem range_safe {xs : List Tensor} {t : Tensor} {n headerBytes lo hi : Nat}
    (h : validate xs n = none) (ht : t ∈ xs)
    (range : t.httpRange? headerBytes = some (lo, hi)) :
    8 + headerBytes ≤ lo ∧ lo ≤ hi ∧ hi < 8 + headerBytes + n ∧
      (hi + 1 - lo) * 8 = t.bitCount := by
  have good := (validate_iff ..).mp h
  have hbound := (good.bounds t ht).2
  have hsize := (good.sized t ht).size
  unfold Tensor.byteCount at hsize
  unfold Tensor.httpRange? at range
  split at range
  · simp at range
    omega
  · contradiction

/-- A byte displacement within any accepted tensor remains in that file. -/
theorem byte_access {xs : List Tensor} {t : Tensor} {n off : Nat}
    (h : validate xs n = none) (ht : t ∈ xs) (inside : off < t.byteCount)
    (headerBytes : Nat) :
    let pos := (t.fileOffsets headerBytes).1 + off
    8 + headerBytes ≤ pos ∧ pos < (t.fileOffsets headerBytes).2 ∧
      pos < 8 + headerBytes + n := by
  have := (((validate_iff ..).mp h).bounds t ht).2
  unfold Tensor.byteCount at inside
  simp only [Tensor.fileOffsets]
  omega

/-- Map any bit of any legal element to its containing file byte.
In particular this covers elements that straddle byte boundaries. -/
theorem element_access {xs : List Tensor} {t : Tensor} {n bit : Nat}
    {indices : List Nat} (h : validate xs n = none) (ht : t ∈ xs)
    (ix : Index indices t.shape) (hb : bit < t.dtype.bits) (headerBytes : Nat) :
    let pos := (t.fileOffsets headerBytes).1 +
      (rowMajor indices t.shape * t.dtype.bits + bit) / 8
    8 + headerBytes ≤ pos ∧ pos < (t.fileOffsets headerBytes).2 ∧
      pos < 8 + headerBytes + n := by
  apply byte_access h ht _ headerBytes
  rw [Nat.div_lt_iff_lt_mul (by decide), (((validate_iff ..).mp h).sized t ht).size]
  have hm := Nat.mul_le_mul_right t.dtype.bits ix.lt_elements
  rw [Nat.succ_mul] at hm
  unfold Tensor.bitCount
  omega

end SafeTensors
