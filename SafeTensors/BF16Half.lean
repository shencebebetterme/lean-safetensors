import SafeTensors.BF16Boundary

/-!
A short independent certificate for half-peak behavior under four
quantization policies. Each row supplies a measured frequency. The
native matrix scan verifies those frequencies against the checkpoint.
-/

namespace SafeTensors.BF16

/-- The F64 division on these particular inputs is in the interior of
[32,64), where consecutive significands are spaced by 2^-47. -/
def unit64 : Nat := 2^47

structure Summary where
  peak : Nat
  scale : Nat
  frequency : Nat
  ties : Nat
  ideal : Nat
  division64 : Nat
  reciprocal : Nat

namespace Summary
variable (s : Summary)

def p : Params := ⟨.i8,s.peak,s.scale,0⟩
def half := s.peak - 128
def v := magnitude s.half
def deployed := s.p.deployed s.half
def q64 := rne (s.v * unit64) (grid32 s.scale)
def via64 := rne s.q64 unit64
def inv := binary32 (unit * unit) (grid32 s.scale)
def product := binary32 (s.v * grid32 s.inv) unit
def viaInv := rne (grid32 s.product) unit

def counts : Prop :=
  s.ties = (if 2 * grid32 (s.p.quotient s.half) = 127 * unit then s.frequency else 0) ∧
  s.ideal = (if s.deployed = 64 then 0 else s.frequency) ∧
  s.division64 = (if s.deployed = s.via64 then 0 else s.frequency) ∧
  s.reciprocal = (if s.deployed = s.viaInv then 0 else s.frequency)

instance : Decidable s.counts := by unfold counts; infer_instance

def guard : Prop :=
  256 ≤ s.peak ∧ 0 < magnitude s.peak ∧ Nat.Coprime 127 (magnitude s.peak) ∧
  2 * s.v = magnitude s.peak ∧ s.p.ideal s.half = 64 ∧
  2^52 < s.q64 ∧ s.q64 + 1 < 2^53 ∧
  Boundary.Close s.v (magnitude s.peak) (grid32 (s.p.quotient s.half)) unit ∧
  Boundary.Close s.v (magnitude s.peak) s.q64 unit64 ∧
  Boundary.Close s.v (magnitude s.peak) (grid32 s.product) unit ∧
  s.deployed ≤ 127 ∧ s.via64 ≤ 127 ∧ s.viaInv ≤ 127

instance : Decidable s.guard := by unfold guard; infer_instance

def check : Bool :=
  s.p.valid && s.p.accepts s.half &&
  inside id (s.v * unit64) (grid32 s.scale) s.q64 &&
  inside id s.q64 unit64 s.via64 &&
  valid32 (unit * unit) (grid32 s.scale) s.inv &&
  valid32 (s.v * grid32 s.inv) unit s.product &&
  inside id (grid32 s.product) unit s.viaInv &&
  decide (s.guard ∧ s.counts)

def Correct : Prop :=
  s.p.Scale ∧ s.p.Correct s.half ∧
  Nearest id (s.v * unit64) (grid32 s.scale) s.q64 ∧
  Nearest id s.q64 unit64 s.via64 ∧
  Nearest grid32 (unit * unit) (grid32 s.scale) s.inv ∧
  Nearest grid32 (s.v * grid32 s.inv) unit s.product ∧
  Nearest id (grid32 s.product) unit s.viaInv ∧
  s.guard ∧ s.counts

theorem correct (ok : s.check = true) : s.Correct := by
  simp only [check, Bool.and_eq_true, decide_eq_true_eq] at ok
  obtain ⟨⟨⟨⟨⟨⟨⟨scale,valid⟩,div⟩,r64⟩,inv⟩,product⟩,r32⟩,guards⟩ := ok
  have pass := s.p.scale_spec scale
  exact ⟨pass, s.p.correct _ pass.2.1 valid, rnInt div, rnInt r64,
    (rn32 inv).2.2, (rn32 product).2.2, rnInt r32, guards⟩

theorem outside (ok : s.check = true) {w a b c d i j : Nat}
    (order : absolute w ≤ absolute s.peak)
    (x : Boundary.Close (magnitude w) (magnitude s.peak) a b)
    (y : Boundary.Close (magnitude w) (magnitude s.peak) c d)
    (left : inside id a b i = true) (right : inside id c d j = true)
    (low : i ≤ 127) (high : j ≤ 127) (away : 2 * magnitude w ≠ magnitude s.peak) :
    i = j := by
  have guards := (s.correct ok).2.2.2.2.2.2.2.1
  exact Boundary.invariant order guards.2.1 guards.2.2.1 x y left right low high away

end Summary

end SafeTensors.BF16
