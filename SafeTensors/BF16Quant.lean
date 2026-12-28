import SafeTensors.BF16Round

/-!
Per-tensor symmetric quantization of finite BF16 values. Magnitudes use
units of 2^-149. A scale and an intermediate quotient each pass the
nearest-even binary32 check, then the quotient is rounded to an integer.
An independently rounded rational with no intermediate rounding is
retained for comparison.
-/

namespace SafeTensors.BF16

open AWQ

def unit : Nat := 2^149

def absolute (w : Nat) := w % 32768

def finite (w : Nat) : Bool := decide (w < 65536 ∧ absolute w < 32640)

/-- BF16 uses an eight-bit biased exponent and seven fraction bits. -/
def magnitude (w : Nat) :=
  let u := absolute w
  if u < 128 then u * 65536 else (128 + u % 128) * 2^(u / 128 + 15)

def signed (w m : Nat) : Int := if w < 32768 then m else -(m : Int)

theorem magnitude_eq (w : Nat) : magnitude w = grid32 (absolute w * 65536) := by
  let u := absolute w
  change (if u < 128 then u * 65536 else (128 + u % 128) * 2^(u / 128 + 15)) =
    grid32 (u * 65536)
  unfold grid32
  split
  · rw [ite_eq_left (by omega)]
  · rw [ite_eq_right (by omega),
      show u * 65536 / 8388608 = u / 128 by omega,
      show 8388608 + u * 65536 % 8388608 = (128 + u % 128) * 2^16 by omega,
      Nat.mul_assoc, ← Nat.pow_add, show 16 + (u / 128 - 1) = u / 128 + 15 by omega]

theorem widen {w : Nat} (ok : finite w = true) :
    finite32 (w * 65536) = true ∧ units32 (w * 65536) = signed w (magnitude w) := by
  unfold finite at ok
  have good := of_decide_eq_true ok
  unfold absolute at good
  have eq : w * 65536 % 2^31 = absolute w * 65536 := by unfold absolute; omega
  simp only [finite32, decide_eq_true_eq, units32, magnitude32, eq, magnitude_eq, grid32, signed,
    show w * 65536 < 2^31 ↔ w < 32768 by omega]
  unfold absolute
  exact ⟨⟨by omega, by omega⟩, trivial⟩

inductive Kind where
  | i8
  | u8
  deriving Repr, DecidableEq

def Kind.range : Kind → Nat
  | .i8 => 254
  | .u8 => 255

def Kind.offset : Kind → Nat
  | .i8 => 0
  | .u8 => 128

/-- The signed profile checks the absence of clipping. The unsigned
profile adds 128 and clips to the legal byte range. -/
def Kind.encode (kind : Kind) (w m : Nat) : Nat :=
  match kind with
  | .i8 => if w < 32768 ∨ m = 0 then m else 256 - m
  | .u8 => if w < 32768 then min 255 (128 + m) else 128 - m

def decode (v : Nat) : Int := if v < 128 then v else (v : Int) - 256

theorem i8_exact {w m : Nat} (ok : m ≤ 127) :
    decode (Kind.i8.encode w m) = signed w m ∧ -127 ≤ signed w m ∧ signed w m ≤ 127 := by
  simp only [Kind.encode, decode, signed]
  repeat' first | omega | split

theorem u8_exact (w m : Nat) :
    ((Kind.u8.encode w m : Nat) : Int) = min 255 (max 0 (128 + signed w m)) := by
  simp only [Kind.encode, signed]
  repeat' first | omega | split

/-- Peak is the magnitude field of a BF16 word from the original tensor. -/
structure Params where
  kind : Kind
  peak : Nat
  scale : Nat
  zero : Nat
  deriving Repr

namespace Params

variable (p : Params) (w : Nat)

def peakUnits := magnitude p.peak

def valid : Bool :=
  decide (0 < p.peak ∧ p.peak < 32640 ∧ 0 < p.scale ∧ p.zero = p.kind.offset) &&
  valid32 (2 * p.peakUnits) p.kind.range p.scale

def Scale : Prop :=
  0 < p.peak ∧ p.peak < 32640 ∧ p.zero = p.kind.offset ∧
  finite32 p.scale = true ∧ units32 p.scale = (grid32 p.scale : Int) ∧
  0 < grid32 p.scale ∧ Nearest grid32 (2 * p.peakUnits) p.kind.range p.scale

theorem scale_spec (ok : p.valid = true) : p.Scale := by
  simp only [valid, Bool.and_eq_true, decide_eq_true_eq] at ok
  obtain ⟨⟨lo,hi,pos,z⟩,round⟩ := ok
  obtain ⟨f,u,best⟩ := rn32 round
  exact ⟨lo,hi,z,f,u,grid32_lt 0 _ pos,best⟩

def quotient := binary32 (magnitude w * unit) (grid32 p.scale)
def deployed := rne (grid32 (p.quotient w)) unit
def ideal := rne (magnitude w * p.kind.range) (2 * p.peakUnits)
def byte := p.kind.encode w (p.deployed w)
def idealByte := p.kind.encode w (p.ideal w)
def change := if p.byte w = p.idealByte w then 0 else 1

/-- Classify each actual difference in the signed profile. Inputs that
do not satisfy this check are refused, never silently re-labeled. -/
def halfCase : Prop :=
  2 * magnitude w = p.peakUnits ∧ p.deployed w = 63 ∧ p.ideal w = 64

instance : Decidable (p.halfCase w) := by unfold halfCase; infer_instance

def accepts : Bool :=
  finite w && decide (absolute w ≤ p.peak) &&
  valid32 (magnitude w * unit) (grid32 p.scale) (p.quotient w) &&
  inside id (grid32 (p.quotient w)) unit (p.deployed w) &&
  inside id (magnitude w * p.kind.range) (2 * p.peakUnits) (p.ideal w) &&
  decide (p.kind = .i8 → p.deployed w ≤ 127 ∧ p.ideal w ≤ 127 ∧
    (p.byte w ≠ p.idealByte w → p.halfCase w))

def Correct : Prop :=
  finite w = true ∧ magnitude w ≤ p.peakUnits ∧
  finite32 (p.quotient w) = true ∧
  Nearest grid32 (magnitude w * unit) (grid32 p.scale) (p.quotient w) ∧
  Nearest id (grid32 (p.quotient w)) unit (p.deployed w) ∧
  Nearest id (magnitude w * p.kind.range) (2 * p.peakUnits) (p.ideal w) ∧
  (p.kind = .i8 → p.deployed w ≤ 127 ∧ p.ideal w ≤ 127 ∧
    (p.byte w ≠ p.idealByte w → p.halfCase w))

theorem correct (validPeak : p.peak < 32640) (ok : p.accepts w = true) : p.Correct w := by
  simp only [accepts, Bool.and_eq_true, decide_eq_true_eq] at ok
  obtain ⟨⟨⟨⟨⟨fin,bound⟩,q⟩,deploy⟩,ideal⟩,more⟩ := ok
  refine ⟨fin,?_,(rn32 q).1,(rn32 q).2.2,rnInt deploy,rnInt ideal,more⟩
  have h : p.peak < 32768 := by omega
  · rw [peakUnits, magnitude_eq, magnitude_eq, show absolute p.peak = p.peak from Nat.mod_eq_of_lt h]
    rcases Nat.eq_or_lt_of_le bound with same | lt
    · rw [same]; exact Nat.le_refl _
    · exact Nat.le_of_lt (grid32_lt _ _ (by omega))

end Params
end SafeTensors.BF16
