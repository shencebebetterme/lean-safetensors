import SafeTensors.BF16Impact

/-!
Numerical evidence for the two adjacent projections. The graph execution
that produced the measured inputs and outputs is an external premise.
-/

namespace SafeTensors.BF16.Train

structure Observation where
  value : Int
  before : Int
  after : Int

namespace Observation
variable (r : Observation)

def up : Bool :=
  decide (0 ≤ r.value ∧ r.value ≤ 255 ∧ r.after - r.before = 154 - r.value)

def down : Bool :=
  decide (-127 ≤ r.value ∧ r.value ≤ 127 ∧ r.after - r.before = -r.value)

theorem first (ok : r.up = true)
    (x base alternate : Fin 896 → Int) (seen : x 485 = r.value)
    (old : base 485 = decode (p.byte w))
    (new : alternate 485 = decode (p.idealByte w))
    (same : ∀ j, j ≠ 485 → alternate j = base j) :
    dot x alternate 154 - dot x base 154 = r.after - r.before := by
  simp only [up, decide_eq_true_eq] at ok
  rw [up_delta x base alternate old new same, seen, ok.2.2]

theorem second (ok : r.down = true)
    (x alternate col : Fin 4864 → Int) (z : Int) (seen : col 4679 = r.value)
    (old : x 4679 = 110) (new : alternate 4679 = 109)
    (same : ∀ j, j ≠ 4679 → alternate j = x j) :
    dot alternate col z - dot x col z = r.after - r.before := by
  simp only [down, decide_eq_true_eq] at ok
  rw [down_delta x alternate col z old new same, seen, ok.2.2]

end Observation

/-- A binary32 dynamic activation with the measured binary32 scale and U8
zero point. The policy for deriving that scale from the whole tensor is
outside this local statement. -/
structure Activation where
  bits : Nat
  scale : Nat
  zero : Nat
  byte : Nat

namespace Activation
open AWQ
variable (a : Activation)

def q := binary32 (magnitude32 a.bits * unit) (grid32 a.scale)

def rounded := rne (grid32 a.q) unit

def shifted : Int :=
  if a.bits < 2^31 then (a.zero : Int) + a.rounded else (a.zero : Int) - a.rounded

def check : Bool :=
  finite32 a.bits && decide (0 < a.scale ∧ a.scale < limit ∧ a.zero < 256 ∧ a.byte < 256) &&
  valid32 (magnitude32 a.bits * unit) (grid32 a.scale) a.q &&
  inside id (grid32 a.q) unit a.rounded &&
  decide (min 255 (max 0 a.shifted) = (a.byte : Int))

def Correct : Prop :=
  finite32 a.bits = true ∧ 0 < a.scale ∧ a.scale < limit ∧
  a.zero < 256 ∧ a.byte < 256 ∧ finite32 a.q = true ∧
  Nearest grid32 (magnitude32 a.bits * unit) (grid32 a.scale) a.q ∧
  Nearest id (grid32 a.q) unit a.rounded ∧
  min 255 (max 0 a.shifted) = (a.byte : Int)

theorem correct (ok : a.check = true) : a.Correct := by
  simp only [check, Bool.and_eq_true, decide_eq_true_eq] at ok
  obtain ⟨⟨⟨⟨finite,lo,hi,z,byte⟩,q⟩,r⟩,value⟩ := ok
  exact ⟨finite,lo,hi,z,byte,(rn32 q).1,(rn32 q).2.2,rnInt r,value⟩

end Activation
end SafeTensors.BF16.Train
