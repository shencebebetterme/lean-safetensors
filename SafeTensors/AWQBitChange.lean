import SafeTensors.AWQScale

/-!
Single-digit AWQ faults and exact comparison of two language-model outputs.
The changed digit can be one weight or the zero shared by a 128-row group.
The readout compares the two scores before the common positive RMS divisor.
-/

namespace SafeTensors.AWQ
namespace Half

/-- Discard the binary16 sign while preserving every other bit. -/
def absolute (h : Half) : Half := ⟨h.lo, h.hi % 128⟩

theorem absolute_bits (h : Half) : h.absolute.bits = h.bits % 32768 := by
  have := h.lo.toNat_lt
  have := h.hi.toNat_lt
  simp [bits, absolute, decodeLE]
  omega

def finite (h : Half) : Bool := decide (h.absolute.bits < 31744)

/-- Units of the smallest positive binary16 value, 2^-24. -/
def smallUnits (h : Half) : Nat :=
  if h.bits < 1024 then h.bits else (1024 + h.bits % 1024) * 2^(h.bits / 1024 - 1)

def signedUnits (h : Half) : Int :=
  if h.bits < 32768 then (h.absolute.smallUnits : Int) else -(h.absolute.smallUnits : Int)

def magnitudeBits (h : Half) : Nat := if h.bits = 0 then 0 else h.scaleBits

def signedBits (h : Half) : Nat :=
  if h.bits < 32768 then h.absolute.magnitudeBits else 2^31 + h.absolute.magnitudeBits

theorem magnitude_exact {h : Half} (ok : h.bits < 31744) :
    finite32 h.magnitudeBits = true ∧ h.magnitudeBits < 2^31 ∧
    units32 h.magnitudeBits = (h.smallUnits : Int) * 2^125 := by
  by_cases z : h.bits = 0
  · simp only [magnitudeBits, z, ite_true, smallUnits, ite_eq_left (show 0 < 1024 by decide)]
    decide
  have valid : h.positive = true := decide_eq_true ⟨by omega, ok⟩
  rw [magnitudeBits, ite_eq_right z]
  obtain ⟨a,b,c⟩ := scale_exact valid
  refine ⟨a,b,?_⟩
  have relation : h.scaleUnits = h.smallUnits * 2^125 := by
    unfold scaleUnits smallUnits
    split
    · rfl
    · rw [units, Nat.mul_assoc, ←Nat.pow_add,
          show h.bits / 1024 - 1 + 125 = h.bits / 1024 + 124 by omega]
  rw [c, relation, Int.natCast_mul, Int.natCast_pow]
  rfl

/-- Exact widening holds for both signs, zero and every finite subnormal. -/
theorem signed_exact {h : Half} (ok : h.finite = true) :
    finite32 h.signedBits = true ∧ units32 h.signedBits = h.signedUnits * 2^125 := by
  obtain ⟨a,b,c⟩ := magnitude_exact (h := h.absolute) (of_decide_eq_true ok)
  unfold signedBits signedUnits
  split
  · exact ⟨a,c⟩
  · constructor
    · simp only [finite32, decide_eq_true_eq] at a ⊢
      omega
    · have sign : ¬2^31 + h.absolute.magnitudeBits < 2^31 := by omega
      have low : (2^31 + h.absolute.magnitudeBits) % 2^31 = h.absolute.magnitudeBits := by omega
      rw [units32, ite_eq_right sign, Int.neg_mul, ←c, units32, ite_eq_left b]
      simp only [magnitude32, low, Nat.mod_eq_of_lt b]

end Half
namespace Single

structure Digit where
  source : Word
  lane : J
  zero : Bool
  upperSlot : Bool
  before : UInt8
  after : UInt8
  bit : Fin 8
  scale : Half

namespace Digit
variable (d : Digit)

def read (b : UInt8) := if d.upperSlot then upper b else lower b
def neighbor (b : UInt8) := if d.upperSlot then lower b else upper b

def check : Bool :=
  d.scale.positive &&
  decide (d.before.toNat ^^^ d.after.toNat = 2^d.bit.val ∧
    d.neighbor d.before = d.neighbor d.after ∧ d.read d.before = d.source.read d.lane ∧
    d.read d.after = d.source.nibble d.lane)

def code (bad : Bool) : Int :=
  ((d.read (if bad then d.after else d.before)).val : Int)

/-- Negating the change is necessary for a zero point. -/
def change : Int := if d.zero then d.code false - d.code true else d.code true - d.code false

def adjustment (xs : List Int) : Int := xs.sum * d.change * d.scale.scaleUnits

def centered (bad : Bool) (other : Int) :=
  if d.zero then other - d.code bad else d.code bad - other

/-- Each term holds an exact activation and the untouched counterpart digit.
For a weight fault this is the zero point, and conversely for a zero fault. -/
def contribution (bad : Bool) (xs : List (Int × Int)) : Int :=
  (xs.map fun p => p.1 * d.centered bad p.2).sum * d.scale.scaleUnits

theorem shift (xs : List (Int × Int)) :
    d.contribution true xs - d.contribution false xs = d.adjustment (xs.map Prod.fst) := by
  unfold contribution adjustment
  rw [← Int.sub_mul]
  apply congrArg (· * (d.scale.scaleUnits : Int))
  induction xs with
  | nil => simp
  | cons p xs ih =>
    have sub : d.centered true p.2 - d.centered false p.2 = d.change := by
      simp only [centered, change]
      split <;> omega
    have term := congrArg (p.1 * ·) sub
    rw [Int.mul_sub] at term
    simp only [List.map_cons, List.sum_cons, Int.add_mul]
    omega

theorem source_change (ok : d.check = true) :
    d.change = if d.zero then
      ((d.source.read d.lane).val : Int) - (d.source.nibble d.lane).val
    else ((d.source.nibble d.lane).val : Int) - (d.source.read d.lane).val := by
  simp only [check, Bool.and_eq_true, decide_eq_true_eq] at ok
  simp [change, code, ok.2.2.2.1, ok.2.2.2.2]

end Digit

/-- A MatMulNBits field stores two rows in each byte. For weight codes,
row is an input coordinate. For zeros, row is an input-group number. -/
def flat (buf : Nat → UInt8) (stride column row : Nat) : U4 :=
  let byte := buf (column * stride + row / 2)
  if row % 2 = 1 then upper byte else lower byte

def patch (buf : Nat → UInt8) (atByte : Nat) (new : UInt8) (i : Nat) :=
  if i = atByte then new else buf i

theorem address_unique (stride c j r k : Nat) (hr : r < 2 * stride) (hk : k < 2 * stride)
    (eq : c * stride + r / 2 = j * stride + k / 2) : c = j ∧ r / 2 = k / 2 := by
  have same : c = j := by
    by_cases lt : c < j
    · have bound := Nat.mul_le_mul_right stride (show c + 1 ≤ j from lt)
      rw [Nat.add_mul, Nat.one_mul] at bound
      omega
    · by_cases gt : j < c
      · have bound := Nat.mul_le_mul_right stride (show j + 1 ≤ c from gt)
        rw [Nat.add_mul, Nat.one_mul] at bound
        omega
      · omega
  subst c
  exact ⟨rfl, by omega⟩

theorem Digit.different (d : Digit) (ok : d.check = true) :
    d.read d.before ≠ d.read d.after := by
  simp only [Digit.check, Bool.and_eq_true, decide_eq_true_eq] at ok
  have neighbor := ok.2.2.1
  intro same
  have eq : d.before = d.after := by
    rw [← pair_split d.before, ← pair_split d.after]
    cases h : d.upperSlot <;> simp only [Digit.neighbor, Digit.read, h, Bool.false_eq_true,
      ite_false, ite_true] at neighbor same <;> rw [same, neighbor]
  have mask := ok.2.1
  rw [eq, Nat.xor_self] at mask
  exact (Nat.ne_of_gt (Nat.pow_pos (by decide : 0 < 2))) mask.symm

theorem Digit.locality (d : Digit) (ok : d.check = true) (buf : Nat → UInt8) (stride c r : Nat)
    (hr : r < 2 * stride) (atByte : buf (c * stride + r / 2) = d.before)
    (side : d.upperSlot = decide (r % 2 = 1)) (j k : Nat) (hk : k < 2 * stride) :
    flat (patch buf (c * stride + r / 2) d.after) stride j k ≠ flat buf stride j k ↔
    j = c ∧ k = r := by
  by_cases eq : j * stride + k / 2 = c * stride + r / 2
  · obtain ⟨rfl, q⟩ := address_unique _ _ _ _ _ hk hr eq
    simp only [flat, eq, patch, ite_true, atByte, true_and]
    by_cases same : k = r
    · subst k
      have ne := Ne.symm (d.different ok)
      simpa only [read, side, decide_eq_true_eq, iff_true] using ne
    · have adjacent := ok
      simp only [check, Bool.and_eq_true, decide_eq_true_eq] at adjacent
      have shared := adjacent.2.2.1
      simp only [neighbor, side, decide_eq_true_eq] at shared
      split at shared
      · have lowerSlot : ¬k % 2 = 1 := by omega
        simp [lowerSlot, shared, same]
      · have upperSlot : k % 2 = 1 := by omega
        simp [upperSlot, shared, same]
  · have diff : ¬(j = c ∧ k = r) := by rintro ⟨rfl,rfl⟩; exact eq rfl
    simp [flat, patch, eq, diff]


/-- A caller supplies the untouched digit (weight for a zero fault, zero
for a weight fault) and the common strictly positive per-group scale. -/
def coefficient (zero : Bool) (buf : Nat → UInt8) (stride j k : Nat) (other : U4) (scale : Int) :=
  let v : Int := (flat buf stride j (if zero then k/128 else k)).val
  (if zero then other.val - v else v - other.val) * scale

theorem Digit.coefficients (d : Digit) (ok : d.check = true) (buf : Nat → UInt8) (stride c r : Nat)
    (hr : r < 2 * stride) (atByte : buf (c * stride + r / 2) = d.before)
    (side : d.upperSlot = decide (r % 2 = 1)) (j k : Nat)
    (hk : (if d.zero then k/128 else k) < 2 * stride)
    (other : U4) (scale : Int) (positive : 0 < scale) :
    coefficient d.zero (patch buf (c * stride + r / 2) d.after) stride j k other scale ≠
      coefficient d.zero buf stride j k other scale ↔
    j = c ∧ (if d.zero then k/128 else k) = r := by
  rw [← d.locality ok buf stride c r hr atByte side j _ hk]
  unfold coefficient
  dsimp only
  generalize flat (patch buf _ d.after) _ _ _ = a
  generalize flat buf _ _ _ = b
  constructor
  · exact fun ne eq => ne (by rw [eq])
  · intro ne eq
    apply ne
    apply Fin.ext
    split at eq
    · have h : ((other.val - (a.val : Int)) - (other.val - (b.val : Int))) * scale = 0 := by
        rw [Int.sub_mul, eq, Int.sub_self]
      rcases Int.mul_eq_zero.mp h with h|h <;> omega
    · have h : (((a.val : Int) - other.val) - ((b.val : Int) - other.val)) * scale = 0 := by
        rw [Int.sub_mul, eq, Int.sub_self]
      rcases Int.mul_eq_zero.mp h with h|h <;> omega

/-- Recorded last-token activations affected by one digit. -/
structure Probe where
  digit : Digit
  inputs : List Nat
  downBefore : Nat
  downAfter : Nat

namespace Probe
variable (p : Probe)

def check : Bool :=
  p.digit.check && p.inputs.all finite32 &&
  decide (p.inputs.length = if p.digit.zero then 128 else 1) &&
  finite32 p.downBefore && finite32 p.downAfter

/-- Units of 2^-298. -/
def predicted := p.digit.adjustment (p.inputs.map units32)

def close (before after : Nat) : Bool :=
  decide (1000 * (p.predicted - (units32 after - units32 before) * 2^149).natAbs < 2^298)

theorem exact (xs : List (Int × Int)) (same : xs.map Prod.fst = p.inputs.map units32) :
    p.digit.contribution true xs - p.digit.contribution false xs = p.predicted := by
  rw [Digit.shift, same]
  rfl

end Probe

/-- The input to the final RMSNorm and the three corresponding signed
binary16 words. Readout weights use the two competing vocabulary rows. -/
structure Feature where
  hidden : Nat
  norm : Half
  left : Half
  right : Half

namespace Feature
variable (v : Feature)

def check : Bool := finite32 v.hidden && v.norm.finite && v.left.finite && v.right.finite

def lhs := units32 v.hidden * v.norm.signedUnits * v.left.signedUnits
def rhs := units32 v.hidden * v.norm.signedUnits * v.right.signedUnits

/-- Units of 2^-48. -/
def slope := v.norm.signedUnits * (v.left.signedUnits - v.right.signedUnits)

/-- Units of 2^-197. -/
def term := units32 v.hidden * v.slope

theorem difference : v.term = v.lhs - v.rhs := by
  rw [lhs, rhs, term, slope, ← Int.mul_assoc, Int.mul_sub]

end Feature

/-- Store unchanged positions once. Any number of blocks may be used to
keep the kernel's reduction stack bounded. -/
structure Readout where
  preceding : List (List Feature)
  focus : Feature
  replacement : Nat
  following : List (List Feature)

namespace Readout
variable (r : Readout)

def position := r.preceding.flatten.length
def size := r.position + 1 + r.following.flatten.length

def atFocus (control : Bool) : Feature :=
  if control then {r.focus with hidden := r.replacement} else r.focus

def data (control : Bool) :=
  r.preceding.flatten ++ r.atFocus control :: r.following.flatten

def check : Bool :=
  r.preceding.all (·.all Feature.check) && r.focus.check && finite32 r.replacement &&
  r.following.all (·.all Feature.check) && decide (r.focus.hidden ≠ r.replacement)

def margin (control : Bool) : Int :=
  ((r.preceding.map fun block => (block.map Feature.term).sum).sum +
    (r.atFocus control).term) +
    (r.following.map fun block => (block.map Feature.term).sum).sum

theorem unchanged (i : Nat) (ne : i ≠ r.position) : (r.data true)[i]? = (r.data false)[i]? := by
  unfold position at ne
  unfold data
  by_cases lt : i < r.preceding.flatten.length
  · rw [List.getElem?_append_left lt, List.getElem?_append_left lt]
  · rw [List.getElem?_append_right (Nat.le_of_not_lt lt), List.getElem?_append_right (Nat.le_of_not_lt lt)]
    rw [show i - r.preceding.flatten.length = i - r.preceding.flatten.length - 1 + 1 by omega]
    rfl

theorem shifted : r.margin true - r.margin false =
    (units32 r.replacement - units32 r.focus.hidden) * r.focus.slope := by
  simp only [margin, atFocus, ite_true, Bool.false_eq_true, ite_false, Feature.term, Int.sub_mul]
  change (_ + units32 r.replacement * r.focus.slope + _) - _ = _
  omega

private theorem sum_blocks (bs : List (List Feature)) :
    (bs.map fun block => (block.map Feature.term).sum).sum = (bs.flatten.map Feature.term).sum := by
  induction bs with
  | nil => rfl
  | cons b bs ih => simp [ih, List.sum_append]

theorem difference (control : Bool) :
    r.margin control =
    ((r.data control).map Feature.lhs).sum - ((r.data control).map Feature.rhs).sum := by
  have all (xs : List Feature) : (xs.map Feature.term).sum =
      (xs.map Feature.lhs).sum - (xs.map Feature.rhs).sum := by
    induction xs with
    | nil => simp
    | cons v xs ih =>
      simp only [List.map_cons, List.sum_cons, Feature.difference, ih]
      omega
  rw [← all]
  simp only [margin, data, sum_blocks, List.map_append, List.sum_append, List.map_cons, List.sum_cons,
    Int.add_assoc]

/-- Whichever positive factor the RMS divisor contributes, the exact
unnormalized numerators already determine the pairwise ordering. -/
theorem order (flip : 0 < r.margin false ∧ r.margin true < 0) :
    ((r.data false).map Feature.rhs).sum < ((r.data false).map Feature.lhs).sum ∧
    ((r.data true).map Feature.lhs).sum < ((r.data true).map Feature.rhs).sum := by
  rw [difference, difference] at flip
  omega

theorem margin_bound (p : Probe) (near : p.close r.focus.hidden r.replacement = true) :
    ((r.margin true - r.margin false) * 2^149 - p.predicted * r.focus.slope).natAbs * 1000 ≤
      2^298 * r.focus.slope.natAbs := by
  have bound := of_decide_eq_true near
  rw [shifted, Int.mul_right_comm, ← Int.sub_mul, Int.natAbs_mul, Nat.mul_right_comm, Nat.mul_comm _ 1000]
  apply Nat.mul_le_mul_right
  omega

end Readout

end Single
end SafeTensors.AWQ
