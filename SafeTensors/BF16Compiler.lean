import SafeTensors.BF16Half

/-!
A compiler record supplies sparse differences from the exported matrix.
The adapter validates the complete streams. This certificate checks the
reported scalar cases, including their source byte coordinates.
-/

namespace SafeTensors.BF16.Compiler

structure Change where
  peak : Nat
  scale : Nat
  bits : Nat
  base : Nat
  inputs : Nat
  outputs : Nat
  row : Nat
  col : Nat
  address : Nat
  old : Int
  new : Int

namespace Change
variable (r : Change)

def p : Params := ⟨.i8, r.peak, r.scale, 0⟩

def layout : Prop :=
  r.row < r.inputs ∧ r.col < r.outputs ∧
  r.address = r.base + 2 * (r.col * r.inputs + r.row) ∧
  r.base ≤ r.address ∧ r.address + 2 ≤ r.base + 2 * (r.outputs * r.inputs)

def crossing : Prop :=
  (r.old = signed r.bits 63 ∧ r.new = signed r.bits 64) ∨
  (r.old = signed r.bits 64 ∧ r.new = signed r.bits 63)

instance : Decidable r.layout := by unfold layout; infer_instance
instance : Decidable r.crossing := by unfold crossing; infer_instance

def check : Bool :=
  r.p.valid && r.p.accepts r.bits &&
  decide (r.layout ∧ r.crossing ∧ 2 * magnitude r.bits = r.p.peakUnits ∧
    r.old = signed r.bits (r.p.deployed r.bits) ∧ Nat.Coprime 127 r.p.peakUnits)

def Correct : Prop :=
  r.p.Scale ∧ r.p.Correct r.bits ∧ r.layout ∧
  2 * magnitude r.bits = r.p.peakUnits ∧
  r.old = signed r.bits (r.p.deployed r.bits) ∧
  r.crossing ∧ (r.new - r.old).natAbs = 1 ∧ Nat.Coprime 127 r.p.peakUnits

theorem correct (ok : r.check = true) : r.Correct := by
  simp only [check, Bool.and_eq_true, decide_eq_true_eq] at ok
  obtain ⟨⟨valid,pass⟩,layout,cross,atHalf,orig,gcd⟩ := ok
  have scale := r.p.scale_spec valid
  refine ⟨scale,r.p.correct _ scale.2.1 pass,layout,atHalf,orig,cross,?_,gcd⟩
  simp only [crossing, signed] at cross
  split at cross <;> omega

end Change
end SafeTensors.BF16.Compiler
