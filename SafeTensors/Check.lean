import SafeTensors.Model

/-!
The same total functions used by the CLI are checked here. The executable
sorts by both endpoints, then compares adjacent offsets in one pass. The
specification mentions arbitrary pairs and all payload bytes.
-/

namespace SafeTensors

/-- The offending tensor name and relevant byte counts survive into diagnostics. -/
inductive Issue where
  | gap (name : String) (expected actual : Nat)
  | overlap (name : String) (expected actual : Nat)
  | reversed (name : String) (lo hi : Nat)
  | shapeOverflow (name : String)
  | bitOverflow (name : String)
  | unaligned (name : String) (bits : Nat)
  | wrongSize (name : String) (expected actual : Nat)
  | truncated (expected actual : Nat)
  | trailing (expected actual : Nat)
  deriving Repr, DecidableEq

def checkSize (t : Tensor) : Option Issue :=
  if t.hi < t.lo then some (.reversed t.name t.lo t.hi)
  else
    match product? 1 t.shape with
    | none => some (.shapeOverflow t.name)
    | some n =>
      let bits := n * t.dtype.bits
      if bits ≥ u64Limit then some (.bitOverflow t.name)
      else if bits % 8 ≠ 0 then some (.unaligned t.name bits)
      else if t.byteCount ≠ bits / 8 then some (.wrongSize t.name (bits / 8) t.byteCount)
      else none

theorem checkSize_iff (t : Tensor) : checkSize t = none ↔ t.Exact := by
  have exact_iff : t.Exact ↔ t.lo ≤ t.hi ∧ PrefixesFit 1 t.shape ∧
      t.bitCount < u64Limit ∧ t.byteCount * 8 = t.bitCount :=
    ⟨fun h => ⟨h.ordered, h.checked, h.fits, h.size⟩, fun ⟨a,b,c,d⟩ => ⟨a,b,c,d⟩⟩
  rw [exact_iff, checkSize]
  cases hp : product? 1 t.shape with
  | none =>
    have hf : ¬ PrefixesFit 1 t.shape := by
      intro h
      have := (product?_iff 1 _ t.shape).mpr ⟨h, rfl⟩
      rw [hp] at this
      contradiction
    split <;> simp [hf]
  | some n =>
    obtain ⟨checked, rfl⟩ := (product?_iff ..).mp hp
    simp only [checked, true_and, Tensor.bitCount, Nat.one_mul]
    (repeat' split) <;> simp <;> omega

/-- Compare the cursor to the next lower bound. Empty intervals leave it unchanged. -/
def scan (cursor limit : Nat) : List Tensor → Option Issue
  | [] =>
    if cursor > limit then some (.truncated cursor limit)
    else if cursor < limit then some (.trailing cursor limit)
    else none
  | t :: ts =>
    if cursor < t.lo then some (.gap t.name cursor t.lo)
    else if t.lo < cursor then some (.overlap t.name cursor t.lo)
    else
      match checkSize t with
      | some e => some e
      | none => scan t.hi limit ts

/-- A tie on the first offset puts empty tensors before a tensor starting there. -/
def before (t u : Tensor) : Bool :=
  decide (t.lo < u.lo ∨ (t.lo = u.lo ∧ t.hi ≤ u.hi))

def byOffset (xs : List Tensor) : List Tensor := xs.mergeSort before

def validate (xs : List Tensor) (dataBytes : Nat) : Option Issue :=
  scan 0 dataBytes (byOffset xs)

theorem byOffset_perm (xs : List Tensor) : (byOffset xs).Perm xs :=
  List.mergeSort_perm _ _

theorem byOffset_sorted (xs : List Tensor) :
    (byOffset xs).Pairwise (fun t u => before t u = true) := by
  apply List.pairwise_mergeSort
  · intro x y z
    simp only [before, decide_eq_true_eq]
    omega
  · intro x y
    simp only [before, Bool.or_eq_true, decide_eq_true_eq]
    omega

private theorem layout_nil (a b : Nat) : Layout a b [] ↔ a = b := by
  constructor
  · intro h
    have := h.ordered
    have hle : ¬ a < b := by
      intro lt
      simpa using h.covers a (Nat.le_refl a) lt
    omega
  · rintro rfl
    exact ⟨Nat.le_refl _, by simp, by simp, .nil, by intro; omega⟩

/-- No adjacent-offset hypothesis occurs in `Layout`. It is derived from
global coverage and separation once the descriptors are in physical order. -/
private theorem layout_cons {a b : Nat} {t : Tensor} {ts : List Tensor}
    (hs : ∀ u ∈ ts, before t u = true) :
    Layout a b (t :: ts) ↔ t.lo = a ∧ t.Exact ∧ Layout t.hi b ts := by
  constructor
  · intro h
    have bound := h.bounds t (by simp)
    have ex := h.sized t (by simp)
    have ord := ex.ordered
    obtain ⟨sep, disjoint⟩ := List.pairwise_cons.mp h.disjoint
    have later : ∀ u ∈ ts, t.hi ≤ u.lo := by
      intro u hu
      have hu' := (h.sized u (by simp [hu])).ordered
      have hs' := hs u hu
      have hd := sep u hu
      simp only [before, decide_eq_true_eq] at hs'
      unfold Tensor.separated at hd
      omega
    have first : t.lo = a := by
      by_cases eq : t.lo = a
      · exact eq
      obtain ⟨u, hu, lo, _⟩ := h.covers a (Nat.le_refl a) (by omega)
      rcases List.mem_cons.mp hu with rfl | hu
      · omega
      · have := later u hu
        omega
    refine ⟨first, ex, bound.2, ?_, ?_, disjoint, ?_⟩
    · intro u hu
      exact ⟨later u hu, (h.bounds u (by simp [hu])).2⟩
    · exact fun u hu => h.sized u (by simp [hu])
    · intro i lo hi
      obtain ⟨u, hu, in_u⟩ := h.covers i (by omega) hi
      rcases List.mem_cons.mp hu with rfl | hu
      · exact False.elim (Nat.not_lt_of_ge lo in_u.2)
      · exact ⟨u, hu, in_u⟩
  · rintro ⟨rfl, ex, tail⟩
    have := ex.ordered
    have := tail.ordered
    refine ⟨by omega, ?_, ?_, ?_, ?_⟩
    · intro u hu
      rcases List.mem_cons.mp hu with rfl | hu
      · exact ⟨Nat.le_refl _, tail.ordered⟩
      · have := tail.bounds u hu
        omega
    · exact List.forall_mem_cons.mpr ⟨ex, tail.sized⟩
    · exact List.pairwise_cons.mpr ⟨fun u hu => .inl (tail.bounds u hu).1, tail.disjoint⟩
    · intro i lo hi
      by_cases first : i < t.hi
      · exact ⟨t, by simp, lo, first⟩
      · obtain ⟨u, hu, in_u⟩ := tail.covers i (by omega) hi
        exact ⟨u, by simp [hu], in_u⟩

theorem scan_cons (a b : Nat) (t : Tensor) (ts : List Tensor) :
    scan a b (t :: ts) = none ↔
      t.lo = a ∧ t.Exact ∧ scan t.hi b ts = none := by
  rw [scan, ← checkSize_iff]
  cases checkSize t <;> (repeat' split) <;> simp <;> first | contradiction | omega

theorem scan_iff (a b : Nat) (xs : List Tensor)
    (hs : xs.Pairwise (fun t u => before t u = true)) :
    scan a b xs = none ↔ Layout a b xs := by
  induction xs generalizing a with
  | nil =>
    rw [scan, layout_nil]
    (repeat' split) <;> simp <;> omega
  | cons t ts ih =>
    obtain ⟨head, tail⟩ := List.pairwise_cons.mp hs
    rw [layout_cons head, scan_cons, ih _ tail]

/-- Soundness and completeness on decoded descriptors, in any input order. -/
theorem validate_iff (xs : List Tensor) (dataBytes : Nat) :
    validate xs dataBytes = none ↔ Layout 0 dataBytes xs := by
  rw [validate, scan_iff _ _ _ (byOffset_sorted xs)]
  exact ⟨fun h => h.perm (byOffset_perm xs), fun h => h.perm (byOffset_perm xs).symm⟩

theorem validate_perm {xs ys : List Tensor} (p : xs.Perm ys) (n : Nat) :
    validate xs n = none ↔ validate ys n = none := by
  rw [validate_iff, validate_iff]
  exact ⟨fun h => h.perm p, fun h => h.perm p.symm⟩

end SafeTensors
