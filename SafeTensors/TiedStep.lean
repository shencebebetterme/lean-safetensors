import SafeTensors.AWQ

/-!
The two uses of a weight see the full embedding and a contiguous row window.
The window can be the same Parameter or a second leaf on the same storage.
The latter consumes another optimizer slot, even for a full-size window.
-/
namespace SafeTensors.Ties

abbrev Memory := List Int
abbrev Named := Memory × Memory

/-- Arguments in order are optimizer slot, index within that parameter,
old scalar and accumulated gradient. -/
abbrev Update := Nat → Nat → Int → Int → Int

/-- The driver may compute new gradients from both current views at every step. -/
structure Driver where
  backward : Nat → Named → Named
  update : Nat → Update

structure Plan where
  start : Nat
  count : Nat
  tied : Bool
  deriving DecidableEq

namespace Plan
variable (p : Plan)

def Valid (size : Nat) : Prop :=
  0 < p.count ∧ p.start + p.count ≤ size ∧
  (p.tied = true → p.start = 0 ∧ p.count = size)

instance (size : Nat) : Decidable (p.Valid size) := by unfold Valid; infer_instance

def read (w : List α) : List α × List α := (w, (w.drop p.start).take p.count)

/-- The gradient of a single Parameter receives both contributions.
Two distinct leaves keep their separate gradients. -/
def accumulate (g : Named) : Named :=
  if p.tied then
    let total := (List.range p.count).map fun i => g.1[i]?.getD 0 + g.2[i]?.getD 0
    (total, total)
  else g

/-- Whether a physical cell gets a *second* optimizer application. -/
def twice (i : Nat) : Bool :=
  decide (p.tied = false ∧ p.start ≤ i ∧ i < p.start + p.count)

/-- This operation is total. Recorded data have an independently checked
extent for each gradient. Unprovided coordinates in an arbitrary driver are zero. -/
def cell (f : Update) (g : Named) (i : Nat) (w : Int) : Int :=
  let gradients := p.accumulate g
  let first := f 0 i w (gradients.1[i]?.getD 0)
  if p.twice i then
    f 1 (i - p.start) first (gradients.2[i - p.start]?.getD 0)
  else first

def advance (f : Update) (g : Named) (w : Memory) : Memory :=
  (List.range w.length).map fun i => p.cell f g i (w[i]?.getD 0)

def run (p : Plan) (d : Driver) (initial : Memory) : Nat → Memory
  | 0 => initial
  | n + 1 =>
    let w := p.run d initial n
    p.advance (d.update n) (d.backward n (p.read w)) w

@[simp] theorem run_length (d : Driver) (w : Memory) (n : Nat) :
    (p.run d w n).length = w.length := by
  induction n with
  | zero => rfl
  | succ n ih => simp [run, advance, ih]

/-- Compare the effect of *all* pointwise updates on each physical cell. -/
def Equivalent (q : Plan) (size : Nat) : Prop :=
  ∀ (f : Update) (g : Named) (i : Nat), i < size →
    ∀ w, p.cell f g i w = q.cell f g i w

/-- The optimizer can distinguish a hidden second write without looking
at values, addresses or gradients. -/
theorem writes {q : Plan} {size : Nat} (eq : p.Equivalent q size)
    {i : Nat} (hi : i < size) : p.twice i = q.twice i := by
  have h := eq (fun _ _ w _ => w + 1) ([], []) i hi 0
  simp only [cell] at h
  cases a : p.twice i <;> cases b : q.twice i <;> simp_all

/-- In the two-leaf case the first twice-written cell identifies the
window. A single leaf can only be the whole matrix. -/
theorem eq_of_writes {q : Plan} {size : Nat} (hp : p.Valid size) (hq : q.Valid size)
    (counts : p.count = q.count) (eq : ∀ i, i < size → p.twice i = q.twice i) : p = q := by
  obtain ⟨pp, bp, fp⟩ := hp
  obtain ⟨pq, bq, fq⟩ := hq
  have atP := eq p.start (by omega)
  have atQ := eq q.start (by omega)
  simp only [twice, decide_eq_decide] at atP atQ
  have ts : p.tied = q.tied := by
    cases a : p.tied <;> cases b : q.tied <;> simp [a, b] at atP atQ ⊢ <;> omega
  have os : p.start = q.start := by
    cases h : p.tied with
    | false =>
      have k := ts.symm.trans h
      simp [h, k] at atP atQ
      omega
    | true => exact (fp h).1.trans (fq (ts.symm.trans h)).1.symm
  cases p; cases q; simp_all

theorem equivalent_iff {q : Plan} {size : Nat} (hp : p.Valid size) (hq : q.Valid size)
    (counts : p.count = q.count) : p.Equivalent q size ↔ p = q := by
  constructor
  · intro eq
    exact p.eq_of_writes hp hq counts fun _ => p.writes eq
  · rintro rfl _ _ _ _ _
    rfl

/-- A diagnostic driver. Add one whole unit on each optimizer visit. -/
def counter : Driver := ⟨fun _ _ => ([], []), fun _ _ _ w _ => w + 2^149⟩

theorem counter_complete {q : Plan} {w : Memory} (hp : p.Valid w.length)
    (hq : q.Valid w.length) (counts : p.count = q.count)
    (same : p.run counter w 1 = q.run counter w 1) : p = q := by
  apply p.eq_of_writes hp hq counts
  intro i hi
  simp only [run, advance, List.map_inj_left, counter, cell] at same
  have h := same i (List.mem_range.mpr hi)
  cases a : p.twice i <;> cases b : q.twice i <;> simp [a,b] at h ⊢ <;> omega

end Plan

/-- CPU SGD with lr = 1/8, coupled decay = 1/16 and no momentum.
Values and gradients are in units of 2^-149. Division must be exact
at every visited slot, including the first write of a pair. -/
def sgd (w g : Int) : Int := (127 * w - 16 * g) / 128

def Exact (w g : Int) : Prop := 128 * sgd w g = 127 * w - 16 * g

instance (w g : Int) : Decidable (Exact w g) := by unfold Exact; infer_instance

/-- One full view split into two leaves. The second use's gradient cancels
out of the difference, but its extra decay does not. -/
theorem split_delta {w a b : Int} (single : Exact w (a + b)) (first : Exact w a)
    (second : Exact (sgd w a) b) :
    16384 * (sgd (sgd w a) b - sgd w (a + b)) = 16 * a - 127 * w := by
  unfold Exact at *
  omega

theorem split_agrees_iff {w a b : Int} (single : Exact w (a + b)) (first : Exact w a)
    (second : Exact (sgd w a) b) :
    sgd (sgd w a) b = sgd w (a + b) ↔ sgd w a = 0 := by
  have := split_delta single first second
  unfold Exact at first
  omega

def Plan.exactAt (p : Plan) (g : Named) (w : Memory) (i : Nat) : Prop :=
  let x := w[i]?.getD 0
  let a := (p.accumulate g).1[i]?.getD 0
  let b := (p.accumulate g).2[i - p.start]?.getD 0
  Exact x a ∧ (p.twice i = true → Exact (sgd x a) b)

instance (p : Plan) (g : Named) (w : Memory) (i : Nat) :
    Decidable (p.exactAt g w i) := by unfold Plan.exactAt; dsimp only; infer_instance

/-- Measured gradients are derived from an integer linear loss. The embedding
can receive repeated tokens, or no contribution at a given row. -/
structure Probe where
  tokens : List Nat
  upstream : List (List Int)
  x : List Int
  dy : List Int

namespace Probe
variable (b : Probe)

def valid (rows cols headRows : Nat) : Bool :=
  decide (b.tokens.length = b.upstream.length ∧ b.x.length = cols ∧ b.dy.length = headRows) &&
  b.tokens.all (· < rows) && b.upstream.all (·.length == cols)

/-- Coefficients of the embedding lookup term and linear projection term,
before Parameter identity is taken into account. -/
def coefficients (rows cols : Nat) : Named :=
  let lookup := (List.range rows).flatMap fun i =>
    (b.tokens.zip b.upstream).foldl (fun row token =>
      if token.1 = i then List.zipWith (· + ·) row token.2 else row) (List.replicate cols 0)
  let linear := b.dy.flatMap fun y => b.x.map fun x => y * x
  (lookup, linear)

def loss (rows cols : Nat) (w : Named) : Int :=
  let c := b.coefficients rows cols
  (List.zipWith (· * ·) c.1 w.1).sum + (List.zipWith (· * ·) c.2 w.2).sum

def gradients (rows cols : Nat) : Named :=
  let c := b.coefficients rows cols
  (c.1.map (· * 2^149), c.2.map (· * 2^149))

def driver (rows cols : Nat) : Driver :=
  ⟨fun _ _ => b.gradients rows cols, fun _ _ _ => sgd⟩

end Probe
end SafeTensors.Ties
