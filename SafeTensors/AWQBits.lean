import SafeTensors.AWQ

/-!
A bit comparison for a CPU observation. Use a single representation for
zero (+0) and rule out infinities and NaNs. All finite nonzero binary32
numbers are distinct when expressed in units of 2^-149.
-/

namespace SafeTensors.AWQ

def represents (bits : Nat) (value : Int) : Bool :=
  finite32 bits && decide (bits ≠ 2^31 ∧ units32 bits = value)

private theorem magnitude_lt {a b : Nat} (h : a % 2^31 < b % 2^31) :
    magnitude32 a < magnitude32 b := by
  unfold magnitude32
  dsimp only
  split <;> split
  · exact h
  · exact Nat.lt_of_lt_of_le (by omega) (Nat.le_mul_of_pos_right _ (Nat.pow_pos (by decide)))
  · omega
  · generalize a % 2^31 = x at *
    generalize b % 2^31 = y at *
    by_cases same : x / 8388608 = y / 8388608
    · rw [same]
      exact Nat.mul_lt_mul_of_pos_right (by omega) (Nat.pow_pos (by decide))
    have rise := Nat.pow_le_pow_right (n := 2) (by decide)
      (show x / 8388608 - 1 + 1 ≤ y / 8388608 - 1 by omega)
    calc
      _ < (8388608 * 2) * 2 ^ (x / 8388608 - 1) :=
        Nat.mul_lt_mul_of_pos_right (by omega) (Nat.pow_pos (by decide))
      _ = 8388608 * 2 ^ (x / 8388608 - 1 + 1) := by
        rw [Nat.mul_assoc, Nat.pow_succ, Nat.mul_comm 2]
      _ ≤ 8388608 * 2 ^ (y / 8388608 - 1) := Nat.mul_le_mul_left _ rise
      _ ≤ _ := Nat.mul_le_mul_right _ (by omega)

private theorem magnitude_nonzero {b : Nat} (h : 2^31 < b) (hi : b < 2^32) :
    0 < magnitude32 b :=
  magnitude_lt (a := 0) (b := b) (by omega)

/-- Exact equality of the represented value determines every bit, including
the sign bit. The prohibition of negative zero matters here. -/
theorem represents_unique {a b : Nat} {x : Int}
    (ha : represents a x = true) (hb : represents b x = true) : a = b := by
  simp only [represents, finite32, Bool.and_eq_true, decide_eq_true_eq] at ha hb
  have units := ha.2.2.trans hb.2.2.symm
  have mags : magnitude32 a = magnitude32 b := by
    unfold units32 at units
    split at units <;> split at units <;> omega
  have same : a % 2^31 = b % 2^31 := by
    rcases Nat.lt_trichotomy (a % 2^31) (b % 2^31) with h|h|h
    · have := magnitude_lt h; omega
    · exact h
    · have := magnitude_lt h; omega
  unfold units32 at units
  split at units <;> split at units
  · omega
  · have := magnitude_nonzero (b := b) (by omega) hb.1.1; omega
  · have := magnitude_nonzero (b := a) (by omega) ha.1.1; omega
  · omega

/-- Equality of two recorded bit patterns is equivalent to equality of
their exact centered codes whenever both use the same positive scale. -/
theorem bits_eq_iff {a b : Nat} {x y : Int} {h : Half}
    (ha : represents a (x * h.units) = true) (hb : represents b (y * h.units) = true) :
    a = b ↔ x = y := by
  constructor
  · rintro rfl
    simp only [represents, Bool.and_eq_true, decide_eq_true_eq] at ha hb
    have nonzero : 0 < h.units := Nat.mul_pos (by omega) (Nat.pow_pos (by decide))
    have z : (x-y) * h.units = 0 := by rw [Int.sub_mul, ←ha.2.2, ←hb.2.2, Int.sub_self]
    rcases Int.mul_eq_zero.mp z with eq|eq <;> omega
  · rintro rfl
    exact represents_unique ha hb

end SafeTensors.AWQ
