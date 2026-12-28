import SafeTensors.AWQGroup

/-!
Strict greedy decoding on two supplied sequences of binary32 scores. The
row scan compares every vocabulary element, including the end tokens.
All margins and differences use exact integer units of 2^-149.
-/

namespace SafeTensors.AWQ.Greedy

structure Row (n : Nat) where
  runtime : Fin n → Nat
  reference : Fin n → Nat
  chosen : Fin n
  runner : Fin n

structure Acc where
  ok : Bool
  error : Nat

structure Record where
  token : Nat
  second : Nat
  winnerBits : Nat
  secondBits : Nat
  referenceBits : Nat
  error : Nat

def stop (token : Nat) : Bool := decide (token = 151645 ∨ token = 151643)

def Record.margin (r : Record) : Int := units32 r.winnerBits - units32 r.secondBits

def Record.stable (r : Record) : Bool := decide (2 * (r.error : Int) < r.margin)

def Winner {n : Nat} (values : Fin n → Int) (w : Fin n) : Prop :=
  ∀ i, i ≠ w → values i < values w

theorem Winner.unique {n : Nat} {values : Fin n → Int} {i j : Fin n}
    (a : Winner values i) (b : Winner values j) : i = j := by
  apply Classical.byContradiction
  intro diff
  have := b i diff
  have := a j (Ne.symm diff)
  omega

namespace Row
variable {n : Nat} (r : Row n)

def x (i : Fin n) := units32 (r.runtime i)
def y (i : Fin n) := units32 (r.reference i)
def delta (i : Fin n) := (r.x i - r.y i).natAbs

def accepts (i : Fin n) : Bool :=
  finite32 (r.runtime i) && finite32 (r.reference i) &&
  decide (i = r.chosen ∨ (r.x i ≤ r.x r.runner ∧ r.y i < r.y r.chosen))

def update (a : Acc) (i : Fin n) : Acc :=
  ⟨a.ok && r.accepts i, max a.error (r.delta i)⟩

def scan (xs : List (Fin n)) (a : Acc) := xs.foldl r.update a

def result := r.scan (List.finRange n) ⟨decide (r.x r.runner < r.x r.chosen), 0⟩

def record (error : Nat) : Record :=
  ⟨r.chosen.val, r.runner.val, r.runtime r.chosen, r.runtime r.runner,
    r.reference r.chosen, error⟩

theorem scan_ok (xs : List (Fin n)) (a : Acc) (ok : (r.scan xs a).ok = true) :
    a.ok = true ∧ ∀ i ∈ xs, r.accepts i = true := by
  induction xs generalizing a with
  | nil => exact ⟨ok, by simp⟩
  | cons b bs ih =>
    obtain ⟨head, tail⟩ := ih (r.update a b) ok
    simp only [update, Bool.and_eq_true] at head
    exact ⟨head.1, fun _ mem => (List.mem_cons.mp mem).elim (by rintro rfl; exact head.2) (tail _)⟩

/-- The reported maximum is the least upper bound, with no conversion to a host float. -/
theorem scan_error (xs : List (Fin n)) (a : Acc) (b : Nat) :
    (r.scan xs a).error ≤ b ↔ a.error ≤ b ∧ ∀ i ∈ xs, r.delta i ≤ b := by
  induction xs generalizing a with
  | nil => simp [scan]
  | cons i is ih =>
    change (r.scan is (r.update a i)).error ≤ b ↔ _
    rw [ih]
    simp [update, Nat.max_le, and_assoc]

theorem maximum (b : Nat) :
    r.result.error ≤ b ↔ ∀ i, r.delta i ≤ b := by
  rw [result, scan_error]
  simp [List.mem_finRange]

theorem valid (ok : r.result.ok = true) :
    r.x r.runner < r.x r.chosen ∧
    ∀ i, finite32 (r.runtime i) = true ∧ finite32 (r.reference i) = true ∧
      (i ≠ r.chosen → r.x i ≤ r.x r.runner ∧ r.y i < r.y r.chosen) := by
  have h := r.scan_ok (List.finRange n) _ ok
  refine ⟨of_decide_eq_true h.1, ?_⟩
  intro i
  have test := h.2 i (List.mem_finRange _)
  simp only [accepts, Bool.and_eq_true, decide_eq_true_eq] at test
  exact ⟨test.1.1, test.1.2, test.2.resolve_left⟩

theorem winners (ok : r.result.ok = true) :
    Winner r.x r.chosen ∧ Winner r.y r.chosen := by
  obtain ⟨gap, all⟩ := r.valid ok
  exact ⟨fun i h => Int.lt_of_le_of_lt ((all i).2.2 h).1 gap,
    fun i h => ((all i).2.2 h).2⟩

/-- Every candidate within the measured uniform error of the runtime
scores chooses the same token if twice that error is below the margin. -/
theorem robust (ok : r.result.ok = true)
    (stable : (r.record r.result.error).stable = true) (scores : Fin n → Int)
    (close : ∀ i, (r.x i - scores i).natAbs ≤ r.result.error) :
    Winner scores r.chosen := by
  intro i ne
  have runner := ((r.valid ok).2 i).2.2 ne |>.1
  change decide (2 * (r.result.error : Int) < r.x r.chosen - r.x r.runner) = true at stable
  have margin := of_decide_eq_true stable
  have := close i
  have := close r.chosen
  omega

end Row

/-- A compact trace is still exhaustive in vocabulary. No top-k truncation
is permitted. The two ID fields contain little-endian U32 values. -/
structure Trace (steps vocab : Nat) where
  runtime : Field steps vocab 4
  reference : Field steps vocab 4
  tokens : Field steps 1 4
  runners : Field steps 1 4

private def collect {m : Nat} (f : Fin m → Option Record) : List (Fin m) → Option (List Record)
  | [] => some []
  | i :: is => do
    let r ← f i
    let rest ← collect f is
    pure (r :: rest)

private theorem collect_get {m : Nat} (f : Fin m → Option Record) (xs : List (Fin m))
    {ys : List Record} (ok : collect f xs = some ys) :
    ys.length = xs.length ∧ ∀ j (hj : j < xs.length), f xs[j] = ys[j]? := by
  induction xs generalizing ys with
  | nil =>
    simp only [collect, Option.some.injEq] at ok
    subst ys
    simp
  | cons i is ih =>
    cases first : f i with
    | none => simp [collect, first] at ok
    | some r =>
      cases rest : collect f is with
      | none => simp [collect, first, rest] at ok
      | some rs =>
        simp [collect, first, rest] at ok
        subst ys
        have h := ih rest
        refine ⟨by simp [h.1], ?_⟩
        intro j hj
        cases j with
        | zero => exact first
        | succ j => exact h.2 j (by simpa using hj)

namespace Trace
variable {s n : Nat} (t : Trace s n)

def token (i : Fin s) := (t.tokens.word i 0).bits
def runner (i : Fin s) := (t.runners.word i 0).bits
def row (i : Fin s) (w b : Fin n) : Row n where
  runtime j := (t.runtime.word i j).bits
  reference j := (t.reference.word i j).bits
  chosen := w
  runner := b

def checkRow (i : Fin s) : Option Record :=
  if hw : t.token i < n then
    if hb : t.runner i < n then
      let r := t.row i ⟨_,hw⟩ ⟨_,hb⟩
      let a := r.result
      if a.ok && decide (stop (t.token i) = true → i.val + 1 = s) then some (r.record a.error)
      else none
    else none
  else none

def check := collect t.checkRow (List.finRange s)

theorem length {out : List Record} (ok : t.check = some out) : out.length = s := by
  simpa using (collect_get _ _ ok).1

theorem accepted {out : List Record} (ok : t.check = some out) (i : Fin s) :
    ∃ w b : Fin n, t.token i = w.val ∧ t.runner i = b.val ∧
      (stop (t.token i) = true → i.val + 1 = s) ∧
      let r := t.row i w b
      r.result.ok = true ∧ out[i.val]? = some (r.record r.result.error) ∧
      Winner r.x w ∧ Winner r.y w := by
  have h := (collect_get _ _ ok).2 i.val (by simp)
  have get : t.checkRow i = out[i.val]? := by
    simpa [List.getElem_finRange] using h
  have hi : i.val < out.length := by rw [t.length ok]; exact i.isLt
  rw [List.getElem?_eq_getElem hi] at get
  unfold checkRow at get
  split at get
  · next hw =>
    split at get
    · next hb =>
      let w : Fin n := ⟨_,hw⟩
      let b : Fin n := ⟨_,hb⟩
      let r := t.row i w b
      change (if r.result.ok && decide (stop (t.token i) = true → i.val + 1 = s)
          then some (r.record r.result.error) else none) = some out[i.val] at get
      split at get
      · next good =>
        simp only [Bool.and_eq_true, decide_eq_true_eq] at good
        refine ⟨w, b, rfl, rfl, good.2, good.1, ?_, r.winners good.1⟩
        rw [List.getElem?_eq_getElem hi]
        exact get.symm
      · contradiction
    · contradiction
  · contradiction

/-- The model-to-logit bridge is a hypothesis, not a statement that a
particular transformer implementation was executed. Teacher forcing
and incremental decoding use the same already-selected token prefix. -/
def Matches (f : Field s n 4) (prompt : List Nat) (model : List Nat → Fin n → Int) : Prop :=
  ∀ i : Fin s, ∀ j : Fin n,
    model (prompt ++ (List.ofFn t.token).take i.val) j = units32 (f.word i j).bits

def Path (prompt : List Nat) (model : List Nat → Fin n → Int) : Prop :=
  ∀ i : Fin s, ∃ w : Fin n, t.token i = w.val ∧
    Winner (model (prompt ++ (List.ofFn t.token).take i.val)) w

theorem generation {out : List Record} (ok : t.check = some out)
    {prompt : List Nat} {decode replay : List Nat → Fin n → Int}
    (a : t.Matches t.runtime prompt decode) (b : t.Matches t.reference prompt replay) :
    t.Path prompt decode ∧ t.Path prompt replay := by
  constructor
  · intro i
    obtain ⟨w, _, hw, _, _, _, _, winner, _⟩ := t.accepted ok i
    refine ⟨w, hw, ?_⟩
    intro j ne
    rw [a, a]
    exact winner j ne
  · intro i
    obtain ⟨w, _, hw, _, _, _, _, _, winner⟩ := t.accepted ok i
    refine ⟨w, hw, ?_⟩
    intro j ne
    rw [b, b]
    exact winner j ne

/-- A strict greedy trajectory of a given length is unique. -/
theorem path_unique (u : Trace s n) {prompt : List Nat} {model : List Nat → Fin n → Int}
    (a : t.Path prompt model) (b : u.Path prompt model) : t.token = u.token := by
  funext i
  obtain ⟨i, hi⟩ := i
  induction i using Nat.strongRecOn with
  | ind i ih =>
    have same : (List.ofFn t.token).take i = (List.ofFn u.token).take i := by
      apply List.ext_getElem (by simp)
      intro j h h'
      rw [List.getElem_take, List.getElem_take, List.getElem_ofFn, List.getElem_ofFn]
      have hj : j < i := by simp at h; omega
      exact ih j hj (by omega)
    obtain ⟨w, hw, wa⟩ := a ⟨i, hi⟩
    obtain ⟨v, hv, wb⟩ := b ⟨i, hi⟩
    change Winner (model (prompt ++ (List.ofFn t.token).take i)) w at wa
    rw [same] at wa
    rw [hw, hv, wa.unique wb]

end Trace
end SafeTensors.AWQ.Greedy
