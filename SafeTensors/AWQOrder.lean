import SafeTensors.AWQGroup

/-!
Classify the error from reading the serialized nibble order as logical
column order. The permutation consists of two fixed points and two
3-cycles. Even when all bytes and shapes are valid, equality of a whole
word depends on the centered codes, including the zero points.
-/

namespace SafeTensors.AWQ

/-- Exactly the two endpoint columns are correct for *every* weight and
zero point. A single nonzero code witnesses necessity at every other lane. -/
theorem universal_columns (j : J) :
    (∀ (s : Source) (k : K), (repackWith id s).code k j = s.code k j) ↔
    j.val = 0 ∨ j.val = 7 := by
  simp only [wrong_column]
  constructor
  · intro safe
    let select : J → U4 := fun i => if i = j then 1 else 0
    let s : Source := ⟨fun _ => Word.pack select, Word.pack (fun _ => 0), fun _ => ⟨0,60⟩⟩
    have one := safe s 0
    by_cases eq : channel j = j
    · have h := congrArg Fin.val eq
      simp only [channel] at h
      omega
    · simp [s, Source.code, select, eq] at one
  · intro fixed s k
    have eq : channel j = j := by
      apply Fin.ext
      simp only [channel]
      omega
    rw [eq]

/-- A concrete input row survives omission of the permutation precisely
when its centered codes are constant on each orbit. -/
theorem harmless_iff (s : Source) (k : K) :
    (∀ j, (repackWith id s).code k j = s.code k j) ↔
    s.code k 1 = s.code k 2 ∧ s.code k 2 = s.code k 4 ∧
    s.code k 3 = s.code k 6 ∧ s.code k 6 = s.code k 5 := by
  simp only [wrong_column]
  constructor
  · intro h
    exact ⟨(h 1).symm, (h 2).symm, (h 3).symm, (h 6).symm⟩
  · rintro ⟨a,b,c,d⟩
    simp only [Fin.forall_fin_succ, Fin.forall_fin_zero, and_true]
    exact ⟨rfl, a.symm, b.symm, c.symm, a.trans b, c.trans d, d.symm, rfl⟩

def disagreement (a b : Int) : Nat := if a = b then 0 else 1

def errors (s : Source) (k : K) : Nat :=
  ((List.finRange 8).map fun j =>
    disagreement (s.code k j) (s.code k (channel j))).sum

private def cycle (x y z : Int) := disagreement x y + disagreement y z + disagreement z x

private theorem cycle_cases (x y z : Int) :
    cycle x y z = 0 ∨ cycle x y z = 2 ∨ cycle x y z = 3 := by
  unfold cycle disagreement
  split <;> split <;> split <;> omega

/-- One isolated mismatch in a word cannot arise from this error alone. -/
theorem errors_bound (s : Source) (k : K) :
    errors s k = 0 ∨ 2 ≤ errors s k ∧ errors s k ≤ 6 := by
  let c := s.code k
  have eq : errors s k = cycle (c 1) (c 2) (c 4) + cycle (c 3) (c 6) (c 5) := by
    change ([disagreement (c 0) (c 0), disagreement (c 1) (c 2),
      disagreement (c 2) (c 4), disagreement (c 3) (c 6), disagreement (c 4) (c 1),
      disagreement (c 5) (c 3), disagreement (c 6) (c 5), disagreement (c 7) (c 7)]).sum = _
    have same (i : J) : disagreement (c i) (c i) = 0 := by simp [disagreement]
    simp only [List.sum_cons, List.sum_nil, same, cycle]
    omega
  have a := cycle_cases (c 1) (c 2) (c 4)
  have b := cycle_cases (c 3) (c 6) (c 5)
  omega

private theorem sum_add {α : Type} (xs : List α) (f h : α → Nat) :
    (xs.map fun x => f x + h x).sum = (xs.map f).sum + (xs.map h).sum := by
  induction xs with
  | nil => rfl
  | cons a xs ih => simp only [List.map_cons, List.sum_cons, ih]; omega

private theorem sum_limit {α : Type} (xs : List α) (f : α → Nat) (bound : Nat)
    (h : ∀ x, f x ≤ bound) : (xs.map f).sum ≤ xs.length * bound := by
  induction xs with
  | nil => simp
  | cons a xs ih =>
    rw [List.map_cons, List.sum_cons, List.length_cons, Nat.succ_mul]
    have := h a
    omega

/-- Even the worst checkpoint can have at most six changed coefficients
per eight output channels in a validated group. -/
theorem Group.error_limit {n : Nat} (g : Group n) (ok : g.failure = none) :
    g.errorCount ≤ n * (128 * 6) := by
  rw [g.errorCount_eq ok]
  apply Nat.le_trans (sum_limit _ _ (128 * 6) ?_) (by simp)
  intro p
  apply Nat.le_trans (sum_limit _ _ 12 ?_) (by simp)
  intro b
  let code (k : K) (j : J) := disagreement
    ((g.source p).code k j) ((g.source p).code k (channel j))
  change ((List.finRange 8).map fun j => code (even b) j + code (odd b) j).sum ≤ 12
  rw [sum_add]
  change errors (g.source p) (even b) + errors (g.source p) (odd b) ≤ 12
  have := errors_bound (g.source p) (even b)
  have := errors_bound (g.source p) (odd b)
  omega

/-- Exact output of one pack, after adding all input groups and a shared
bias. Each row of the activation may be any integer-scaled vector. -/
def dense {groups : Nat} (s : Fin groups → Source) (x : Fin groups → K → Int)
    (bias : J → Int) (bad : Bool) (j : J) : Int :=
  bias j + ((List.finRange groups).map fun i =>
    dot (x i) (repackWith (order bad) (s i)).coeff j).sum

theorem dense_fixed {groups : Nat} (s : Fin groups → Source) (x : Fin groups → K → Int)
    (bias : J → Int) (j : J) (endpoint : j.val = 0 ∨ j.val = 7) :
    dense s x bias false j = dense s x bias true j := by
  have eq : slot j = j := by
    apply Fin.ext
    simp only [slot]
    omega
  simp [dense, order, dot, Target.coeff, Target.code, repackWith, eq]

def dense_errors {groups packs : Nat} (s : Fin packs → Fin groups → Source)
    (x : Fin groups → K → Int) (bias : Fin packs → J → Int) : Nat :=
  ((List.finRange packs).map fun p =>
    ((List.finRange 8).map fun j =>
      disagreement (dense (s p) x (bias p) false j) (dense (s p) x (bias p) true j)).sum).sum

/-- At most six of eight output channels per pack can differ, even after
summing many groups, for every choice of activation and unchanged bias. -/
theorem dense_limit {groups packs : Nat} (s : Fin packs → Fin groups → Source)
    (x : Fin groups → K → Int) (bias : Fin packs → J → Int) :
    dense_errors s x bias ≤ packs * 6 := by
  apply Nat.le_trans (sum_limit _ _ 6 ?_) (by simp)
  intro p
  let d := fun j => disagreement (dense (s p) x (bias p) false j)
    (dense (s p) x (bias p) true j)
  change (List.map d [0,1,2,3,4,5,6,7]).sum ≤ 6
  have fixed (j : J) (h : j.val = 0 ∨ j.val = 7) : d j = 0 := by
    simp [d, disagreement, dense_fixed (s p) x (bias p) j h]
  have bound (j : J) : d j ≤ 1 := by
    unfold d disagreement
    split <;> omega
  simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    fixed 0 (by decide), fixed 7 (by decide)]
  have := bound 1
  have := bound 2
  have := bound 3
  have := bound 4
  have := bound 5
  have := bound 6
  omega

end SafeTensors.AWQ
