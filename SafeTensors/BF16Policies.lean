import SafeTensors.BF16Half

/-! From an observed half-peak frequency to an exact count of *signed byte*
differences. The counting argument never assumes which words change. -/
namespace SafeTensors.BF16

/-- A nonnegative rational approximation followed by nearest-even rounding.
The numerator depends on the magnitude in units of 2^-149. -/
structure Policy where
  numerator : Nat → Nat
  denominator : Nat → Nat

namespace Policy

def code (x : Policy) (v : Nat) := rne (x.numerator v) (x.denominator v)

def byte (x : Policy) (w : Nat) := Kind.i8.encode w (x.code (magnitude w))

/-- The numerical obligations can be checked independently for each distinct
word. They talk only about one policy at a time. -/
def Accurate (x : Policy) (p w : Nat) : Prop :=
  let v := magnitude w
  Boundary.Close v (magnitude p) (x.numerator v) (x.denominator v) ∧
  inside id (x.numerator v) (x.denominator v) (x.code v) = true ∧ x.code v ≤ 127

instance (x : Policy) (p w : Nat) : Decidable (x.Accurate p w) := by
  unfold Accurate
  exact inferInstanceAs (Decidable (_ ∧ _ ∧ _))

def differences (x y : Policy) (words : List Nat) : Nat :=
  words.countP fun w => decide (x.byte w ≠ y.byte w)

def frequency (p : Nat) (words : List Nat) : Nat :=
  words.countP fun w => decide (2 * magnitude w = magnitude p)

theorem changed_iff {p w : Nat} {x y : Policy}
    (pos : 0 < magnitude p) (co : Nat.Coprime 127 (magnitude p))
    (order : absolute w ≤ absolute p) (left : x.Accurate p w) (right : y.Accurate p w) :
    x.byte w ≠ y.byte w ↔
      2 * magnitude w = magnitude p ∧ x.code (magnitude p / 2) ≠ y.code (magnitude p / 2) := by
  obtain ⟨a,ra,xa⟩ := left
  obtain ⟨b,rb,yb⟩ := right
  constructor
  · intro diff
    have different : x.code (magnitude w) ≠ y.code (magnitude w) := by
      intro h
      exact diff (congrArg (Kind.i8.encode w) h)
    have half : 2 * magnitude w = magnitude p := by
      apply Decidable.byContradiction
      intro away
      exact different (Boundary.invariant order pos co a b ra rb xa yb away)
    rw [show magnitude p / 2 = magnitude w by omega]
    exact ⟨half, different⟩
  · rintro ⟨half, diff⟩ eq
    have signedEq := congrArg decode eq
    rw [byte, byte, (i8_exact xa).1, (i8_exact yb).1] at signedEq
    rw [show magnitude p / 2 = magnitude w by omega] at diff
    unfold signed at signedEq
    split at signedEq <;> omega

theorem count {p : Nat} {x y : Policy} (words : List Nat)
    (pos : 0 < magnitude p) (co : Nat.Coprime 127 (magnitude p))
    (good : ∀ w ∈ words, absolute w ≤ absolute p ∧ x.Accurate p w ∧ y.Accurate p w) :
    x.differences y words =
      if x.code (magnitude p / 2) = y.code (magnitude p / 2) then 0 else frequency p words := by
  induction words with
  | nil => simp [differences, frequency]
  | cons w ws ih =>
    obtain ⟨order,hx,hy⟩ := good w (by simp)
    have tail := ih (fun u hu => good u (List.mem_cons_of_mem w hu))
    unfold differences frequency at tail ⊢
    rw [List.countP_cons, List.countP_cons, tail]
    by_cases same : x.code (magnitude p / 2) = y.code (magnitude p / 2) <;>
      simp [changed_iff pos co order hx hy, same]

end Policy

namespace Summary

def division32 (s : Summary) : Policy :=
  ⟨fun v => grid32 (binary32 (v * unit) (grid32 s.scale)), fun _ => unit⟩

def direct (s : Summary) : Policy := ⟨fun v => v * 254, fun _ => 2 * magnitude s.peak⟩

/-- Reciprocal binary64 spacing at the nonnegative quotient (range 0 to
127 in this profile). A 53-bit significand has spacing 2^-47 only on
[32,64). For zero and subnormals the spacing is 2^-1074. -/
def denominator64 (s : Summary) (v : Nat) : Nat :=
  let scale := grid32 s.scale
  if v < scale then
    let units := v * 2^1074 / scale
    2 ^ (1074 - (units.log2 - 52))
  else
    2 ^ (52 - (v / scale).log2)

def wide (s : Summary) : Policy :=
  ⟨fun v => rne (v * s.denominator64 v) (grid32 s.scale), s.denominator64⟩

def reciprocal32 (s : Summary) : Policy :=
  ⟨fun v => grid32 (binary32 (v * grid32 s.inv) unit), fun _ => unit⟩

def Accurate (s : Summary) (w : Nat) : Prop :=
  finite w = true ∧ absolute w ≤ absolute s.peak ∧
  s.division32.Accurate s.peak w ∧ s.direct.Accurate s.peak w ∧
  s.wide.Accurate s.peak w ∧ s.reciprocal32.Accurate s.peak w

instance (s : Summary) (w : Nat) : Decidable (s.Accurate w) := by
  unfold Accurate
  infer_instance

/-- An accepted summary predicts all three byte-change counts for any list
with the supplied half-peak frequency and the stated per-policy precision. -/
theorem changes (s : Summary) (ok : s.check = true)
    (spacing : s.denominator64 s.v = unit64) (words : List Nat)
    (frequency : Policy.frequency s.peak words = s.frequency)
    (good : ∀ w ∈ words, s.Accurate w) :
    s.division32.differences s.direct words = s.ideal ∧
    s.division32.differences s.wide words = s.division64 ∧
    s.division32.differences s.reciprocal32 words = s.reciprocal := by
  obtain ⟨guard,counts⟩ := (s.correct ok).2.2.2.2.2.2.2
  obtain ⟨_,pos,co,twice,ideal,_⟩ := guard
  have tally (x : Policy) (hx : ∀ w ∈ words, x.Accurate s.peak w) :
      s.division32.differences x words =
        if s.division32.code s.v = x.code s.v then 0 else s.frequency := by
    rw [Policy.count words pos co (fun w hw =>
      ⟨(good w hw).2.1,(good w hw).2.2.1,hx w hw⟩), frequency, show magnitude s.peak / 2 = s.v by omega]
  rw [tally s.direct (fun w hw => (good w hw).2.2.2.1),
      tally s.wide (fun w hw => (good w hw).2.2.2.2.1),
      tally s.reciprocal32 (fun w hw => (good w hw).2.2.2.2.2)]
  have baseEq : s.division32.code s.v = s.deployed := by
    simp only [division32, Policy.code, Summary.deployed, v, Params.deployed, Params.quotient, p]
  have directEq : s.direct.code s.v = s.p.ideal s.half := by
    simp only [direct, Policy.code, v, Params.ideal, Params.peakUnits, p, Kind.range]
  have wideEq : s.wide.code s.v = s.via64 := by
    simp only [wide, Policy.code, via64, q64, spacing]
  have reciprocalEq : s.reciprocal32.code s.v = s.viaInv := by
    simp only [reciprocal32, Policy.code, viaInv, product]
  rw [baseEq, directEq, wideEq, reciprocalEq, ideal]
  exact ⟨counts.2.1.symm, counts.2.2.1.symm, counts.2.2.2.symm⟩

/-- Exhaust the unsigned magnitudes once per peak and scale. This check
depends on neither the reported frequency nor any counterfactual count. -/
def covers (peak scale : Nat) : Bool :=
  let ref : Summary := ⟨peak, scale, 0, 0, 0, 0, 0⟩
  (List.range (peak + 1)).all fun w => decide (ref.Accurate w)

theorem covered (s : Summary) (pass : covers s.peak s.scale = true)
    (w : Nat) (small : w < 65536) (order : absolute w ≤ s.peak) : s.Accurate w := by
  have h := of_decide_eq_true
    (List.all_eq_true.mp pass (absolute w) (List.mem_range.mpr (by omega)))
  have mag : magnitude (absolute w) = magnitude w := by simp [magnitude, absolute]
  have abs : absolute (absolute w) = absolute w := by simp [absolute]
  have pos : s.Accurate (absolute w) := h
  simp only [Accurate, Policy.Accurate, mag, abs] at pos
  have fin := of_decide_eq_true pos.1
  exact ⟨decide_eq_true ⟨small, by rw [abs] at fin; exact fin.2⟩, pos.2⟩

theorem changes_of_coverage (s : Summary) (ok : s.check = true)
    (spacing : s.denominator64 s.v = unit64) (pass : covers s.peak s.scale = true)
    (words : List Nat) (frequency : Policy.frequency s.peak words = s.frequency)
    (bounds : ∀ w ∈ words, w < 65536 ∧ absolute w ≤ s.peak) :
    s.division32.differences s.direct words = s.ideal ∧
    s.division32.differences s.wide words = s.division64 ∧
    s.division32.differences s.reciprocal32 words = s.reciprocal :=
  s.changes ok spacing words frequency (fun w hw =>
    s.covered pass w (bounds w hw).1 (bounds w hw).2)

end Summary
end SafeTensors.BF16
