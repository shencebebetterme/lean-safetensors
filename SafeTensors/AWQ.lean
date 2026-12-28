import SafeTensors.Frame

/-!
AWQ GEMM, four bits per weight. Each little-endian I32 word contains
eight output channels. A MatMulNBits byte contains two *input* channels
of a single output. The layout here is for one complete 128-row group.

Values are exact integers in units of 2^-149. The scale conversion handles
positive, normal binary16 values only. Floating-point accumulation and
the execution provider are outside this semantics.
-/

namespace SafeTensors.AWQ

abbrev U4 := Fin 16

def pair (lo hi : U4) : UInt8 := UInt8.ofNat (lo.val + 16 * hi.val)

def lower (b : UInt8) : U4 := ⟨b.toNat % 16, Nat.mod_lt _ (by decide)⟩

def upper (b : UInt8) : U4 := ⟨b.toNat / 16, by have := b.toNat_lt; omega⟩

theorem pair_value (lo hi : U4) : (pair lo hi).toNat = lo.val + 16 * hi.val := by
  rw [pair, UInt8.toNat_ofNat', Nat.mod_eq_of_lt (by omega)]

@[simp] theorem lower_pair (lo hi : U4) : lower (pair lo hi) = lo := by
  apply Fin.ext
  simp [lower, pair_value, Nat.mod_eq_of_lt lo.isLt]

@[simp] theorem upper_pair (lo hi : U4) : upper (pair lo hi) = hi := by
  apply Fin.ext
  simp only [upper, pair_value]
  omega

@[simp] theorem pair_split (b : UInt8) : pair (lower b) (upper b) = b := by
  apply UInt8.toNat_inj.mp
  rw [pair_value]
  exact Nat.mod_add_div _ _

/-- Logical column to physical nibble, from least to most significant.
The eight values are 0, 4, 1, 5, 2, 6, 3, 7. -/
def slot (j : Fin 8) : Fin 8 := ⟨j.val / 2 + 4 * (j.val % 2), by omega⟩

/-- AWQ's serialized order is 0, 2, 4, 6, 1, 3, 5, 7. -/
def channel (p : Fin 8) : Fin 8 := ⟨2 * (p.val % 4) + p.val / 4, by omega⟩

@[simp] theorem channel_slot (j : Fin 8) : channel (slot j) = j := by
  apply Fin.ext
  simp only [channel, slot]
  omega

@[simp] theorem slot_channel (p : Fin 8) : slot (channel p) = p := by
  apply Fin.ext
  simp only [channel, slot]
  omega

structure Word where
  b0 : UInt8
  b1 : UInt8
  b2 : UInt8
  b3 : UInt8
  deriving Repr, DecidableEq

def Word.bits (w : Word) : Nat := decodeLE [w.b0, w.b1, w.b2, w.b3]

theorem Word.bits_lt (w : Word) : w.bits < 2^32 := by
  rw [show (2:Nat)^32 = 256^4 by decide +kernel]
  exact decodeLE_lt [w.b0, w.b1, w.b2, w.b3]

def Word.signed (w : Word) : Int :=
  if w.bits < 2^31 then w.bits else (w.bits : Int) - 2^32

def Word.nibble (w : Word) (p : Fin 8) : U4 :=
  ⟨(w.bits / 16^p.val) % 16, Nat.mod_lt _ (by decide)⟩

/-- Arithmetic right shift and low-four-bit extraction agree with the
unsigned word model, even when the Safetensors I32 is negative. -/
theorem Word.signed_shift (w : Word) (p : Fin 8) :
    (w.signed >>> (4 * p.val)) % 16 = ((w.nibble p).val : Int) := by
  rw [Int.shiftRight_eq_div_pow]
  simp only [Word.nibble, Word.signed]
  have hp := p.isLt
  generalize p.val = n at *
  have cases : n = 0 ∨ n = 1 ∨ n = 2 ∨ n = 3 ∨ n = 4 ∨ n = 5 ∨ n = 6 ∨ n = 7 := by omega
  rcases cases with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl <;> split <;> omega

def Word.read (w : Word) (j : Fin 8) : U4 := w.nibble (slot j)

def Word.pack (f : Fin 8 → U4) : Word :=
  ⟨pair (f 0) (f 2), pair (f 4) (f 6), pair (f 1) (f 3), pair (f 5) (f 7)⟩

theorem Word.nibbles (w : Word) :
    w.nibble 0 = lower w.b0 ∧ w.nibble 1 = upper w.b0 ∧
    w.nibble 2 = lower w.b1 ∧ w.nibble 3 = upper w.b1 ∧
    w.nibble 4 = lower w.b2 ∧ w.nibble 5 = upper w.b2 ∧
    w.nibble 6 = lower w.b3 ∧ w.nibble 7 = upper w.b3 := by
  have := w.b0.toNat_lt
  have := w.b1.toNat_lt
  have := w.b2.toNat_lt
  have := w.b3.toNat_lt
  simp [Fin.ext_iff, Word.nibble, lower, upper, Word.bits, decodeLE,
    show (3 : Fin 8).val = 3 from rfl,
    show (4 : Fin 8).val = 4 from rfl, show (5 : Fin 8).val = 5 from rfl,
    show (6 : Fin 8).val = 6 from rfl, show (7 : Fin 8).val = 7 from rfl]
  omega

@[simp] theorem Word.read_pack (f : Fin 8 → U4) (j : Fin 8) :
    (pack f).read j = f j := by
  obtain ⟨a,b,c,d,e,g,h,i⟩ := (pack f).nibbles
  revert j
  simp only [Fin.forall_fin_succ, Fin.forall_fin_zero, and_true]
  exact ⟨a.trans (lower_pair ..), e.trans (lower_pair ..),
    b.trans (upper_pair ..), g.trans (upper_pair ..),
    c.trans (lower_pair ..), h.trans (lower_pair ..),
    d.trans (upper_pair ..), i.trans (upper_pair ..)⟩

@[simp] theorem Word.pack_read (w : Word) : pack w.read = w := by
  obtain ⟨a,b,c,d,e,g,h,i⟩ := w.nibbles
  change Word.mk (pair (w.nibble 0) (w.nibble 1)) (pair (w.nibble 2) (w.nibble 3))
    (pair (w.nibble 4) (w.nibble 5)) (pair (w.nibble 6) (w.nibble 7)) = w
  rw [a,b,c,d,e,g,h,i,pair_split,pair_split,pair_split,pair_split]

structure Half where
  lo : UInt8
  hi : UInt8
  deriving Repr, DecidableEq

def Half.bits (h : Half) : Nat := decodeLE [h.lo, h.hi]

/-- No sign bit, no subnormal, zero, infinity or NaN. -/
def Half.normal (h : Half) : Bool := decide (1024 ≤ h.bits ∧ h.bits < 31744)

/-- Exact binary16 value in units of the smallest binary32 subnormal.
For positive normals the exponent of the integer significand is e - 25. -/
def Half.units (h : Half) : Nat :=
  (1024 + h.bits % 1024) * 2 ^ (h.bits / 1024 + 124)

/-- Adjust the bias from 15 to 127 and extend the fraction to 23 bits. -/
def Half.widen (h : Half) : Nat :=
  (h.bits / 1024 + 112) * 8388608 + (h.bits % 1024) * 8192

def finite32 (b : Nat) : Bool :=
  decide (b < 2^32 ∧ b % 2^31 < 255 * 8388608)

/-- Unsigned magnitude in the same units, for a finite binary32 bit pattern. -/
def magnitude32 (b : Nat) : Nat :=
  let m := b % 2^31
  if m < 8388608 then m else (8388608 + m % 8388608) * 2 ^ (m / 8388608 - 1)

def units32 (b : Nat) : Int :=
  if b < 2^31 then (magnitude32 b : Int) else -(magnitude32 b : Int)

theorem Half.widen_finite {h : Half} (ok : h.normal = true) :
    finite32 h.widen = true ∧ h.widen < 2^31 := by
  simp only [normal, decide_eq_true_eq] at ok
  refine ⟨decide_eq_true ?_, ?_⟩ <;> unfold widen <;> omega

theorem Half.widen_exact {h : Half} (ok : h.normal = true) :
    units32 h.widen = (h.units : Int) := by
  have lt := (widen_finite ok).2
  have normal : ¬h.widen < 8388608 := by unfold widen; omega
  have exp : h.widen / 8388608 = h.bits / 1024 + 112 := by unfold widen; omega
  have frac : h.widen % 8388608 = (h.bits % 1024) * 8192 := by unfold widen; omega
  simp only [units32, ite_eq_left lt, magnitude32, Nat.mod_eq_of_lt lt, ite_eq_right normal, exp, frac, units]
  have extend : 8388608 + h.bits % 1024 * 8192 = (1024 + h.bits % 1024) * 2^13 := by omega
  rw [extend, Nat.mul_assoc, ← Nat.pow_add,
    show 13 + (h.bits / 1024 + 112 - 1) = h.bits / 1024 + 124 by omega]

/-- The original 16 bits can be recovered from the widened initializer. -/
theorem Half.recover (h : Half) : h.widen / 8192 - 112 * 1024 = h.bits := by
  unfold widen
  omega

abbrev K := Fin 128
abbrev J := Fin 8
abbrev P := Fin 64

def even (i : P) : K := ⟨2 * i.val, by omega⟩
def odd (i : P) : K := ⟨2 * i.val + 1, by omega⟩
def packet (k : K) : P := ⟨k.val / 2, by omega⟩

def atRow (b : UInt8) (k : K) : U4 :=
  if k.val % 2 = 0 then lower b else upper b

theorem atRow_pair (f : K → U4) (k : K) :
    atRow (pair (f (even (packet k))) (f (odd (packet k)))) k = f k := by
  unfold atRow
  split
  · rw [lower_pair]
    congr 1
    apply Fin.ext
    simp only [even, packet]
    omega
  · rw [upper_pair]
    congr 1
    apply Fin.ext
    simp only [odd, packet]
    omega

/-- One 8-output pack of a complete AWQ input group. -/
structure Source where
  qweight : K → Word
  qzeros : Word
  scales : J → Half

/-- MatMulNBits B[N, 1, 64], zero_points[N, 1], scales[N, 1].
There is only one input group, so the high zero-point nibble is padding. -/
structure Target where
  weights : J → P → UInt8
  zeros : J → UInt8
  scales : J → Nat

def repackWith (perm : J → J) (s : Source) : Target where
  weights j p := pair ((s.qweight (even p)).nibble (perm j))
    ((s.qweight (odd p)).nibble (perm j))
  zeros j := pair (s.qzeros.nibble (perm j)) 0
  scales j := (s.scales j).widen

def Source.code (s : Source) (k : K) (j : J) : Int :=
  (((s.qweight k).read j).val : Int) - (s.qzeros.read j).val

def Target.code (t : Target) (k : K) (j : J) : Int :=
  ((atRow (t.weights j (packet k)) k).val : Int) - (lower (t.zeros j)).val

def Source.coeff (s : Source) (k : K) (j : J) : Int :=
  s.code k j * (s.scales j).units

def Target.coeff (t : Target) (k : K) (j : J) : Int :=
  t.code k j * units32 (t.scales j)

/-- The conversion transposes the packing axis without changing *either*
the unsigned code or the zero point. The padding nibble is canonical. -/
theorem repack_digits (s : Source) (k : K) (j : J) :
    let t := repackWith slot s
    atRow (t.weights j (packet k)) k = (s.qweight k).read j ∧
    lower (t.zeros j) = s.qzeros.read j ∧ upper (t.zeros j) = 0 := by
  exact ⟨atRow_pair (fun r => (s.qweight r).read j) k, lower_pair .., upper_pair ..⟩

/-- Skipping the permutation selects another column's *centered*
code and still applies the requested column's scale. -/
theorem wrong_column (s : Source) (k : K) (j : J) :
    (repackWith id s).code k j = s.code k (channel j) := by
  have weight := atRow_pair (fun r => (s.qweight r).nibble j) k
  simp only [Target.code, repackWith, id, lower_pair, weight,
    Source.code, Word.read, slot_channel]

theorem repack_exact (s : Source) (k : K) (j : J) (ok : (s.scales j).normal = true) :
    (repackWith slot s).coeff k j = s.coeff k j := by
  obtain ⟨a,b,_⟩ := repack_digits s k j
  rw [Target.coeff, Target.code, a, b]
  exact congrArg (s.code k j * ·) (Half.widen_exact ok)

/-- Exact, unrounded matrix product. This makes no assumption about how
a library orders or rounds floating-point additions. -/
def dot (x : K → Int) (coeff : K → J → Int) (j : J) : Int :=
  ((List.finRange 128).map fun k => x k * coeff k j).sum

theorem repack_dot (s : Source) (x : K → Int) (j : J) (ok : (s.scales j).normal = true) :
    dot x (repackWith slot s).coeff j = dot x s.coeff j := by
  simp only [dot, repack_exact s _ j ok]

def basis (i : K) (k : K) : Int := if i = k then 1 else 0

private theorem select_basis (i : K) (f : K → Int) (xs : List K) (nd : xs.Nodup) :
    (xs.map fun k => basis i k * f k).sum = if i ∈ xs then f i else 0 := by
  induction xs with
  | nil => simp
  | cons a xs ih =>
    rw [List.nodup_cons] at nd
    rw [List.map_cons, List.sum_cons, ih nd.2]
    by_cases eq : i = a
    · subst a
      simp [basis, nd.1]
    · simp [basis, eq]

theorem dot_basis (i : K) (coeff : K → J → Int) (j : J) :
    dot (basis i) coeff j = coeff i j := by
  rw [dot, select_basis i (fun k => coeff k j) _ (List.nodup_finRange _),
    ite_eq_left (List.mem_finRange i)]

/-- For exact linear maps, the finite identity probe is a complete test.
No inference about other input values in a floating-point runtime follows. -/
theorem basis_complete (a b : K → J → Int) :
    (∀ i j, dot (basis i) a j = dot (basis i) b j) ↔
    (∀ x j, dot x a j = dot x b j) := by
  constructor
  · intro h
    simp only [dot_basis] at h
    rw [show a = b from funext fun i => funext (h i)]
    exact fun _ _ => rfl
  · exact fun h i j => h (basis i) j

end SafeTensors.AWQ
