import SafeTensors.AWQ

/-!
Positive finite binary16 scale factors. The original single-group witness
checks normal scales. Full projections also encounter positive subnormals.
All exact values below are integer multiples of 2^-149.
-/

namespace SafeTensors.AWQ
namespace Half

def positive (h : Half) : Bool := decide (0 < h.bits ∧ h.bits < 31744)

/-- A raw subnormal scale with fraction f has value f · 2^-24.
Its leading one at index d becomes implicit in binary32. -/
def subnormalBits (f : Nat) : Nat :=
  let d := f.log2
  (d + 103) * 8388608 + (f - 2^d) * 2^(23-d)

def scaleBits (h : Half) := if h.bits < 1024 then subnormalBits h.bits else h.widen

def scaleUnits (h : Half) := if h.bits < 1024 then h.bits * 2^125 else h.units

theorem scale_normal {h : Half} (ok : h.normal = true) :
    h.scaleBits = h.widen ∧ h.scaleUnits = h.units := by
  have lo := (of_decide_eq_true ok).1
  simp [scaleBits, scaleUnits, Nat.not_lt.mpr lo]

theorem subnormal_exact {f : Nat} (pos : 0 < f) (lt : f < 1024) :
    finite32 (subnormalBits f) = true ∧ subnormalBits f < 2^31 ∧
    units32 (subnormalBits f) = ((f * 2^125 : Nat) : Int) := by
  let d := f.log2
  have bound : d < 10 := (Nat.log2_lt (by omega : f ≠ 0)).mpr lt
  have low : 2^d ≤ f := Nat.log2_self_le (by omega : f ≠ 0)
  have high : f < 2^(d+1) := Nat.lt_log2_self
  rw [Nat.pow_succ] at high
  have shift : 2^d * 2^(23-d) = 8388608 := by
    rw [← Nat.pow_add, show d + (23-d) = 23 by omega]
  have small := Nat.mul_lt_mul_of_pos_right
    (show f - 2^d < 2^d by omega) (show 0 < 2^(23-d) by exact Nat.pow_pos (by decide))
  rw [shift] at small
  have expr : subnormalBits f = (d+103) * 8388608 + (f - 2^d) * 2^(23-d) := rfl
  have sign : subnormalBits f < 2^31 := by omega
  have exp : subnormalBits f / 8388608 = d + 103 := by omega
  have frac : 8388608 + subnormalBits f % 8388608 = f * 2^(23-d) := by
    have eq := congrArg (· * 2^(23-d)) (Nat.sub_add_cancel low)
    rw [Nat.add_mul, shift] at eq
    omega
  have normal : ¬subnormalBits f < 8388608 := by omega
  refine ⟨decide_eq_true (by omega), sign, ?_⟩
  simp only [units32, ite_eq_left sign, magnitude32, Nat.mod_eq_of_lt sign,
    ite_eq_right normal, exp, frac]
  rw [Nat.mul_assoc, ←Nat.pow_add, show 23 - d + (d + 103 - 1) = 125 by omega]

theorem scale_exact {h : Half} (ok : h.positive = true) :
    finite32 h.scaleBits = true ∧ h.scaleBits < 2^31 ∧
    units32 h.scaleBits = (h.scaleUnits : Int) := by
  obtain ⟨lo,hi⟩ := of_decide_eq_true ok
  by_cases sub : h.bits < 1024
  · simp only [scaleBits, scaleUnits, ite_eq_left sub]
    exact subnormal_exact lo sub
  · have normal : h.normal = true := decide_eq_true (by omega)
    rw [(scale_normal normal).1, (scale_normal normal).2]
    exact ⟨(widen_finite normal).1, (widen_finite normal).2, widen_exact normal⟩

end Half

/-- Matrix repacking extends the normal-scale profile with exact subnormal handling. -/
def repackMatrix (s : Source) : Target :=
  { repackWith slot s with scales := fun j => (s.scales j).scaleBits }

def Source.matrixCoeff (s : Source) (k : K) (j : J) : Int :=
  s.code k j * (s.scales j).scaleUnits

theorem repackMatrix_normal (s : Source) (ok : ∀ j, (s.scales j).normal = true) :
    repackMatrix s = repackWith slot s ∧ s.matrixCoeff = s.coeff := by
  have eq : (fun j => (s.scales j).scaleBits) = (repackWith slot s).scales :=
    funext fun j => (Half.scale_normal (ok j)).1
  constructor
  · unfold repackMatrix
    rw [eq]
  · funext k j
    rw [Source.matrixCoeff, Source.coeff, (Half.scale_normal (ok j)).2]

theorem repackMatrix_exact (s : Source) (k : K) (j : J) (ok : (s.scales j).positive = true) :
    (repackMatrix s).coeff k j = s.matrixCoeff k j := by
  obtain ⟨a,b,_⟩ := repack_digits s k j
  change (repackWith slot s).code k j * units32 (s.scales j).scaleBits = _
  rw [Target.code, a, b, (Half.scale_exact ok).2.2]
  rfl

theorem repackMatrix_dot (s : Source) (x : K → Int) (j : J) (ok : (s.scales j).positive = true) :
    dot x (repackMatrix s).coeff j = dot x s.matrixCoeff j := by
  simp only [dot, repackMatrix_exact s _ j ok]

end SafeTensors.AWQ
