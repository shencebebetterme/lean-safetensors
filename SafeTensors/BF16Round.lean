import SafeTensors.AWQ

/-!
Nearest-even on two grids. A local midpoint check implies comparison
against *every* candidate. The positive binary32 grid is extended
past its finite range for the order argument only. Actual candidates
and their successors are checked to be finite.
-/

namespace SafeTensors.BF16

open AWQ

def distance (a b : Nat) := ((a : Int) - b).natAbs

/-- Minimize the distance to a / b. Distance ties select the even index. -/
def Nearest (grid : Nat → Nat) (a b i : Nat) : Prop :=
  0 < b ∧ ∀ j, j ≠ i →
    distance a (grid i * b) < distance a (grid j * b) ∨
    (distance a (grid i * b) = distance a (grid j * b) ∧ i % 2 = 0 ∧ j % 2 = 1)

def inside (grid : Nat → Nat) (a b i : Nat) : Bool :=
  decide (0 < b ∧
    (i = 0 ∨ grid (i - 1) * b + grid i * b < 2 * a ∨
     (grid (i - 1) * b + grid i * b = 2 * a ∧ i % 2 = 0)) ∧
    (2 * a < grid i * b + grid (i + 1) * b ∨
     (2 * a = grid i * b + grid (i + 1) * b ∧ i % 2 = 0)))

theorem nearest_of_inside {grid : Nat → Nat} {a b i : Nat}
    (mono : ∀ x y, x < y → grid x < grid y)
    (ok : inside grid a b i = true) : Nearest grid a b i := by
  simp only [inside, decide_eq_true_eq] at ok
  obtain ⟨pos,left,right⟩ := ok
  refine ⟨pos, fun j distinct => ?_⟩
  have inc (x y : Nat) (lt : x < y) : grid x * b < grid y * b :=
    Nat.mul_lt_mul_of_pos_right (mono _ _ lt) pos
  unfold distance
  rcases Nat.lt_or_gt_of_ne distinct with h | h
  · have prev := inc (i-1) i (by omega)
    by_cases step : j = i - 1
    · subst j; omega
    · have := inc j (i-1) (by omega); omega
  · have next := inc i (i+1) (by omega)
    by_cases step : j = i + 1
    · subst j; omega
    · have := inc (i+1) j (by omega); omega

theorem Nearest.unique {grid : Nat → Nat} {a b i j : Nat}
    (x : Nearest grid a b i) (y : Nearest grid a b j) : i = j := by
  by_cases h : i = j
  · exact h
  · have := x.2 j (Ne.symm h)
    have := y.2 i h
    omega

/-- Unsigned binary32 magnitudes in units of 2^-149. -/
def grid32 (w : Nat) :=
  if w < 8388608 then w else (8388608 + w % 8388608) * 2^(w / 8388608 - 1)

def limit : Nat := 255 * 8388608

theorem grid32_exact {w : Nat} (ok : w < limit) :
    finite32 w = true ∧ units32 w = (grid32 w : Int) := by
  unfold limit at ok
  have small : w < 2^31 := by omega
  simp only [units32, magnitude32, finite32, Nat.mod_eq_of_lt small, ite_eq_left small, grid32,
    decide_eq_true_eq]
  exact ⟨⟨by omega, ok⟩, trivial⟩

theorem grid32_step (w : Nat) : grid32 w < grid32 (w + 1) := by
  by_cases low : w < 8388608
  · by_cases low' : w + 1 < 8388608
    · simp [grid32, low, low']
    · rw [show w = 8388607 by omega]; decide +kernel
  have high' : ¬w + 1 < 8388608 := by omega
  simp only [grid32, ite_eq_right low, ite_eq_right high']
  by_cases carry : (w+1) / 8388608 = w / 8388608
  · rw [carry]
    exact Nat.mul_lt_mul_of_pos_right (by omega) (Nat.pow_pos (by decide))
  · have ep : (w+1) / 8388608 - 1 = (w / 8388608 - 1) + 1 := by omega
    rw [ep, Nat.pow_succ, ← Nat.mul_assoc, Nat.mul_right_comm _ (2^_) 2]
    exact Nat.mul_lt_mul_of_pos_right (by omega) (Nat.pow_pos (by decide))

theorem grid32_lt (x y : Nat) (lt : x < y) : grid32 x < grid32 y := by
  induction y with
  | zero => omega
  | succ n ih =>
    by_cases h : x = n
    · subst x; exact grid32_step n
    · exact Nat.lt_trans (ih (by omega)) (grid32_step n)

/-- Round a nonnegative rational to an integer. Each use in the validator
is independently checked against both adjacent midpoints. -/
def rne (a b : Nat) :=
  let q := a / b
  let r := 2 * (a % b)
  if b < r ∨ (b = r ∧ q % 2 = 1) then q + 1 else q

/-- A candidate on the binary32 grid. The argument a / b is already in
units of 2^-149. The addition also encodes carries to a new exponent. -/
def binary32 (a b : Nat) :=
  let shift := (a / b).log2 - 23
  shift * 8388608 + rne a (b * 2^shift)

def valid32 (a b i : Nat) :=
  decide (i + 1 < limit) && inside grid32 a b i

theorem rn32 {a b i : Nat} (ok : valid32 a b i = true) :
    finite32 i = true ∧ units32 i = (grid32 i : Int) ∧ Nearest grid32 a b i := by
  simp only [valid32, Bool.and_eq_true, decide_eq_true_eq] at ok
  obtain ⟨f,u⟩ := grid32_exact (w := i) (by omega)
  exact ⟨f,u,nearest_of_inside grid32_lt ok.2⟩

theorem rnInt {a b i : Nat} (ok : inside id a b i = true) :
    Nearest id a b i :=
  nearest_of_inside (fun _ _ h => h) ok

end SafeTensors.BF16
