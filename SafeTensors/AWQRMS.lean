import SafeTensors.AWQBitChange

/-!
A square-root-free enclosure for the final RMSNorm and a pair of classifier scores.
The inputs are recorded binary32 hidden coordinates, binary16 factors and two
recorded binary32 logits. All tests below are exact integer comparisons.
-/

namespace SafeTensors.AWQ.Single

def Feature.square (v : Feature) : Nat := (units32 v.hidden).natAbs ^ 2

/-- The hidden sum of squares uses units of 2^-298. The signed classifier
difference before division by RMS uses units of 2^-197. -/
structure RMS where
  width : Nat
  energy : Nat
  margin : Int

namespace Readout
variable (r : Readout)

def energy (control : Bool) :=
  (r.preceding.map fun block => (block.map Feature.square).sum).sum +
    (r.atFocus control).square +
    (r.following.map fun block => (block.map Feature.square).sum).sum

def rms (control : Bool) : RMS := ⟨r.size, r.energy control, r.margin control⟩

private theorem squares (bs : List (List Feature)) :
    (bs.map fun block => (block.map Feature.square).sum).sum =
      (bs.flatten.map Feature.square).sum := by
  induction bs with
  | nil => rfl
  | cons b bs ih => simp [ih, List.sum_append]

theorem rms_terms (control : Bool) :
    (r.rms control).width = (r.data control).length ∧
    (r.rms control).energy = ((r.data control).map Feature.square).sum ∧
    (r.rms control).margin =
      ((r.data control).map Feature.lhs).sum - ((r.data control).map Feature.rhs).sum := by
  refine ⟨?_, ?_, r.difference control⟩
  · simp [rms, size, position, data, Nat.add_comm, Nat.add_left_comm]
  · simp only [rms, energy, squares, data, List.map_append, List.sum_append,
      List.map_cons, List.sum_cons, Nat.add_assoc]

end Readout
namespace RMS

/-- Use a common denominator for the model's decimal epsilon and its F32 encoding.
The actual epsilon is a / (b * epsUnit). Arbitrary positive b allows any rational
value between the endpoints, including the two endpoints themselves. -/
def epsUnit : Nat := 1000000 * 2^149
def epsLo : Nat := (units32 0x358637bd).natAbs * 1000000
def epsHi : Nat := 2^149
def Epsilon (a b : Nat) := 0 < b ∧ epsLo * b ≤ a ∧ a ≤ epsHi * b

theorem endpoints :
    finite32 0x358637bd = true ∧ 0 < units32 0x358637bd ∧
    epsLo * 2^149 = (units32 0x358637bd).natAbs * epsUnit ∧
    epsHi * 1000000 = epsUnit ∧ 0 < epsLo ∧ epsLo < epsHi ∧
    Epsilon epsLo 1 ∧ Epsilon epsHi 1 := by
  unfold Epsilon
  decide +kernel

/-- An observed difference of two logits. They are compared as exact F32
inputs without first subtracting in the runtime's floating-point format. -/
structure Pair where
  left : Nat
  right : Nat

def Pair.gap (p : Pair) : Int := units32 p.left - units32 p.right

/-- Absolute error strictly less than 1/10,000. Scale both interval endpoints
to a common denominator. The lower endpoint truncates at zero. -/
def unit : Nat := 10000 * 2^149
def Pair.low (p : Pair) := p.gap.natAbs * 10000 - 2^149
def Pair.high (p : Pair) := p.gap.natAbs * 10000 + 2^149

variable (m : RMS)

/-- The exact squared RMS divisor is
  (energy * b * epsUnit + width * a * 2^298) / (width * b * epsUnit * 2^298).
The normalized margin squared is numerator / denominator. -/
def numerator (b : Nat) := (m.margin.natAbs ^ 2 * m.width * epsUnit * 2^298) * b
def denominator (a b : Nat) :=
  (m.energy * epsUnit * b + m.width * a * 2^298) * (2^197)^2

def sameOrder (p : Pair) : Prop :=
  (0 < m.margin ∧ 0 < p.gap) ∨ (m.margin < 0 ∧ p.gap < 0)

instance (p : Pair) : Decidable (m.sameOrder p) := by unfold sameOrder; infer_instance

/-- Squaring is order preserving on nonnegative magnitudes. The exact
normalized magnitude lies strictly between low/unit and high/unit.
The signs also agree, so this bounds the signed difference as well. -/
def Enclosed (p : Pair) (a b : Nat) : Prop :=
  finite32 p.left = true ∧ finite32 p.right = true ∧
  m.sameOrder p ∧ 0 < m.width ∧ 0 < m.denominator a b ∧
  p.low^2 * m.denominator a b < unit^2 * m.numerator b ∧
  unit^2 * m.numerator b < p.high^2 * m.denominator a b

/-- Only the worst endpoint is needed on each side. -/
def check (p : Pair) : Bool :=
  finite32 p.left && finite32 p.right && decide
    (m.sameOrder p ∧ 0 < m.width ∧
    p.low^2 * m.denominator epsHi 1 < unit^2 * m.numerator 1 ∧
    unit^2 * m.numerator 1 < p.high^2 * m.denominator epsLo 1)

theorem denominator_mono {u v : Nat} (b : Nat) (le : u ≤ v) :
    m.denominator u b ≤ m.denominator v b := by
  exact Nat.mul_le_mul_right _ (Nat.add_le_add_left
    (Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _ le)) _)

theorem denominator_scale (e b : Nat) :
    m.denominator (e * b) b = m.denominator e 1 * b := by
  have distribute (x y z : Nat) : x * (y * b) * z = x * y * z * b := by
    rw [Nat.mul_right_comm (x * y) z b, Nat.mul_assoc x y b]
  rw [denominator, denominator, Nat.mul_one, Nat.mul_right_comm _ ((2^197)^2) b,
      Nat.add_mul (m.energy * epsUnit) _ b, distribute m.width e]

theorem enclosed (p : Pair) (ok : m.check p = true) {a b : Nat} (eps : Epsilon a b) :
    m.Enclosed p a b := by
  simp only [check, Bool.and_eq_true, decide_eq_true_eq] at ok
  obtain ⟨⟨l,r⟩,ord,w,lo,hi⟩ := ok
  obtain ⟨pos,left,right⟩ := eps
  have low := m.denominator_mono b left
  have high := m.denominator_mono b right
  rw [denominator_scale] at low high
  have nz : 0 < m.denominator a b := by
    have e : 0 < epsLo := by decide +kernel
    have h := Nat.mul_pos (Nat.mul_pos w (Nat.lt_of_lt_of_le (Nat.mul_pos e pos) left))
      (Nat.pow_pos (n := 298) (by decide : 0 < 2))
    exact Nat.mul_pos (Nat.lt_of_lt_of_le h (Nat.le_add_left _ _))
      (Nat.pow_pos (Nat.pow_pos (by decide : 0 < 2)))
  refine ⟨l,r,ord,w,nz,?_,?_⟩
  · apply Nat.lt_of_le_of_lt (Nat.mul_le_mul_left _ high)
    have scaled := Nat.mul_lt_mul_of_pos_right lo pos
    rw [Nat.mul_assoc, Nat.mul_assoc (unit^2), numerator, Nat.mul_one] at scaled
    exact scaled
  · apply Nat.lt_of_lt_of_le _ (Nat.mul_le_mul_left _ low)
    have scaled := Nat.mul_lt_mul_of_pos_right hi pos
    rw [Nat.mul_assoc, Nat.mul_assoc (p.high^2), numerator, Nat.mul_one] at scaled
    exact scaled

end RMS
end SafeTensors.AWQ.Single
