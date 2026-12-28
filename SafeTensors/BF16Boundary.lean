import SafeTensors.BF16Quant

/-!
When can two high-accuracy approximations change a signed BF16 code?

If the errors relative to 127·|w|/P are at most 2^-16 and the peak
magnitude P in 2^-149 units is coprime to 127, disagreement requires
|w| = P/2. No assumption on how the approximation is computed is used.
-/

namespace SafeTensors.BF16

namespace Boundary

def significand (w : Nat) :=
  let u := absolute w
  if u < 128 then u else 128 + u % 128

def exponent (w : Nat) := absolute w / 128 - 1 + 16

theorem significant (w : Nat) :
    magnitude w = significand w * 2^exponent w ∧ significand w ≤ 255 := by
  simp only [magnitude, significand, exponent]
  split
  · rw [show absolute w / 128 - 1 + 16 = 16 by omega]
    exact ⟨rfl, by omega⟩
  · rw [show absolute w / 128 - 1 + 16 = absolute w / 128 + 15 by omega]
    exact ⟨rfl, by omega⟩

/-- Factor out the grid spacing of the smaller BF16 word. Any nonzero
gap to an integer multiple of P is at least one such unit, but
254 times the smaller significand is strictly less than 65536. -/
theorem exact {w p n : Nat} (order : absolute w ≤ absolute p)
    (lo : 254 * magnitude w * 65535 ≤ n * magnitude p * 65536)
    (hi : n * magnitude p * 65536 ≤ 254 * magnitude w * 65537) :
    n * magnitude p = 254 * magnitude w := by
  obtain ⟨hw,small⟩ := significant w
  let m := significand p * 2^(exponent p - exponent w)
  have hp : magnitude p = m * 2^exponent w := by
    have e : exponent w ≤ exponent p := by unfold exponent; omega
    unfold m
    rw [(significant p).1, Nat.mul_assoc, ← Nat.pow_add, Nat.sub_add_cancel e]
  rw [hw, hp, ← Nat.mul_assoc n, ← Nat.mul_assoc 254] at lo hi ⊢
  rw [Nat.mul_right_comm _ (2^_) 65535, Nat.mul_right_comm _ (2^_) 65536] at lo
  rw [Nat.mul_right_comm _ (2^_) 65536, Nat.mul_right_comm _ (2^_) 65537] at hi
  have pos : 0 < 2^exponent w := Nat.pow_pos (by decide)
  have lower := Nat.le_of_mul_le_mul_right lo pos
  have upper := Nat.le_of_mul_le_mul_right hi pos
  rw [show n * m = 254 * significand w by omega]

/-- The nonnegative rational a/b has relative error at most 1/65536
with respect to 127·v/p. At v = 0 require a = 0. -/
def Close (v p a b : Nat) : Prop :=
  254 * v * b * 65535 ≤ 2 * a * p * 65536 ∧
  2 * a * p * 65536 ≤ 254 * v * b * 65537

instance (v p a b : Nat) : Decidable (Close v p a b) := by unfold Close; infer_instance

private theorem above {v p a b n : Nat} (near : Close v p a b)
    (pos : 0 < b) (h : n * b ≤ 2 * a) : n * p * 65536 ≤ 254 * v * 65537 := by
  have le := Nat.le_trans (Nat.mul_le_mul_right 65536 (Nat.mul_le_mul_right p h)) near.2
  rw [Nat.mul_right_comm n b p, Nat.mul_right_comm (n*p) b, Nat.mul_right_comm (254*v) b] at le
  exact Nat.le_of_mul_le_mul_right le pos

private theorem below {v p a b n : Nat} (near : Close v p a b)
    (pos : 0 < b) (h : 2 * a ≤ n * b) : 254 * v * 65535 ≤ n * p * 65536 := by
  have le := Nat.le_trans near.1 (Nat.mul_le_mul_right 65536 (Nat.mul_le_mul_right p h))
  rw [Nat.mul_right_comm n b p, Nat.mul_right_comm (n*p) b, Nat.mul_right_comm (254*v) b] at le
  exact Nat.le_of_mul_le_mul_right le pos

private theorem lower {a b i j : Nat} (round : inside id a b i = true) (less : j < i) :
    (2 * j + 1) * b ≤ 2 * a := by
  simp only [inside, decide_eq_true_eq, id] at round
  have left := Nat.mul_le_mul_right b (show j ≤ i - 1 by omega)
  have right := Nat.mul_le_mul_right b less
  rw [Nat.succ_mul] at right
  rw [Nat.succ_mul, Nat.mul_assoc]
  omega

private theorem upper {a b i : Nat} (round : inside id a b i = true) :
    2 * a ≤ (2 * i + 1) * b := by
  simp only [inside, decide_eq_true_eq, id, Nat.succ_mul i b] at round
  rw [Nat.succ_mul (2*i) b, Nat.mul_assoc 2 i b]
  omega

theorem different {w p a b c d i j : Nat} (order : absolute w ≤ absolute p)
    (pos : 0 < magnitude p) (coprime : Nat.Coprime 127 (magnitude p))
    (x : Close (magnitude w) (magnitude p) a b) (y : Close (magnitude w) (magnitude p) c d)
    (left : inside id a b i = true) (right : inside id c d j = true)
    (small : i ≤ 127) (lt : i < j) :
    2 * magnitude w = magnitude p ∧ i = 63 ∧ j = 64 := by
  have lo := below x (rnInt left).1 (upper left)
  have hi := above y (rnInt right).1 (lower right lt)
  have tie := exact order lo hi
  have div : 127 ∣ (2 * i + 1) * magnitude p := by rw [tie]; omega
  have key := coprime.dvd_of_dvd_mul_right div
  have half : i = 63 := by omega
  subst i
  have value : 2 * magnitude w = magnitude p := by omega
  have small' : j ≤ 64 := by
    by_cases large : 64 < j
    · have := above y (rnInt right).1 (lower right large); omega
    · omega
  exact ⟨value, rfl, by omega⟩

theorem invariant {w p a b c d i j : Nat} (order : absolute w ≤ absolute p)
    (pos : 0 < magnitude p) (coprime : Nat.Coprime 127 (magnitude p))
    (x : Close (magnitude w) (magnitude p) a b) (y : Close (magnitude w) (magnitude p) c d)
    (left : inside id a b i = true) (right : inside id c d j = true)
    (low : i ≤ 127) (high : j ≤ 127) (away : 2 * magnitude w ≠ magnitude p) : i = j := by
  rcases Nat.lt_trichotomy i j with lt|eq|lt
  · exact False.elim (away (different order pos coprime x y left right low lt).1)
  · exact eq
  · exact False.elim (away (different order pos coprime y x right left high lt).1)

end Boundary
end SafeTensors.BF16
