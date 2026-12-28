import Std

/-!
The reference profile is safetensors 0.8.0 on a 64-bit host.
All arithmetic in this model uses unbounded natural numbers. The Rust
overflow conditions are explicit predicates, independent of the host.
-/

namespace SafeTensors

inductive DType where
  | BOOL | F4 | F6_E2M3 | F6_E3M2 | U8 | I8
  | F8_E5M2 | F8_E4M3 | F8_E8M0 | F8_E4M3FNUZ | F8_E5M2FNUZ
  | I16 | U16 | F16 | BF16 | I32 | U32 | F32 | C64 | F64 | I64 | U64
  deriving Repr, DecidableEq, Inhabited

namespace DType

/-- Bits per element. A whole tensor must always occupy integral bytes. -/
def bits : DType → Nat
  | F4 => 4
  | F6_E2M3 | F6_E3M2 => 6
  | BOOL | U8 | I8 | F8_E5M2 | F8_E4M3 | F8_E8M0 | F8_E4M3FNUZ | F8_E5M2FNUZ => 8
  | I16 | U16 | F16 | BF16 => 16
  | I32 | U32 | F32 => 32
  | C64 | F64 | I64 | U64 => 64

theorem bits_pos (d : DType) : 0 < d.bits := by cases d <;> decide

def tag : DType → String
  | BOOL => "BOOL"
  | F4 => "F4"
  | F6_E2M3 => "F6_E2M3"
  | F6_E3M2 => "F6_E3M2"
  | U8 => "U8"
  | I8 => "I8"
  | F8_E5M2 => "F8_E5M2"
  | F8_E4M3 => "F8_E4M3"
  | F8_E8M0 => "F8_E8M0"
  | F8_E4M3FNUZ => "F8_E4M3FNUZ"
  | F8_E5M2FNUZ => "F8_E5M2FNUZ"
  | I16 => "I16"
  | U16 => "U16"
  | F16 => "F16"
  | BF16 => "BF16"
  | I32 => "I32"
  | U32 => "U32"
  | F32 => "F32"
  | C64 => "C64"
  | F64 => "F64"
  | I64 => "I64"
  | U64 => "U64"

def all : List DType := [
  BOOL, F4, F6_E2M3, F6_E3M2, U8, I8, F8_E5M2, F8_E4M3,
  F8_E8M0, F8_E4M3FNUZ, F8_E5M2FNUZ, I16, U16, F16, BF16,
  I32, U32, F32, C64, F64, I64, U64]

def ofTag? (s : String) : Option DType := all.find? (fun d => d.tag == s)

@[simp] theorem ofTag_tag (d : DType) : ofTag? d.tag = some d := by cases d <;> decide

theorem tag_ofTag {s : String} {d : DType} (h : ofTag? s = some d) : d.tag = s :=
  eq_of_beq (List.find?_some (p := fun x : DType => x.tag == s) (l := all) h)

end DType

/-- `lo` and `hi` are half-open offsets relative to the payload, in bytes. -/
structure Tensor where
  name : String
  dtype : DType
  shape : List Nat
  lo : Nat
  hi : Nat
  deriving Repr, DecidableEq, Inhabited

abbrev u64Limit : Nat := 2 ^ 64

/-- Bound every dimension and every intermediate product. A zero later in the shape cannot
undo an earlier overflow in the v0.8.0 reference reader. -/
def PrefixesFit (acc : Nat) (dims : List Nat) : Prop :=
  (∀ d ∈ dims, d < u64Limit) ∧
  ∀ p q : List Nat, p ++ q = dims → acc * p.prod < u64Limit

theorem prefixesFit_nil {a : Nat} : PrefixesFit a [] ↔ a < u64Limit := by
  simp [PrefixesFit]

theorem prefixesFit_cons {a d : Nat} {ds : List Nat} :
    PrefixesFit a (d :: ds) ↔ a < u64Limit ∧ d < u64Limit ∧ PrefixesFit (a*d) ds := by
  constructor
  · rintro ⟨dims, h⟩
    obtain ⟨head, tail⟩ := List.forall_mem_cons.mp dims
    refine ⟨by simpa using h [] (d :: ds) rfl, head, tail, ?_⟩
    intro p q hp
    simpa [Nat.mul_assoc] using h (d :: p) q (by simp [hp])
  · rintro ⟨ha, head, tail, hd⟩
    refine ⟨List.forall_mem_cons.mpr ⟨head, tail⟩, ?_⟩
    intro p q hp
    cases p with
    | nil => simpa using ha
    | cons e p =>
      simp only [List.cons_append, List.cons.injEq] at hp
      rcases hp with ⟨rfl, hp⟩
      simpa [Nat.mul_assoc] using hd p q hp

/-- Stop on the first overflowing prefix. No multiplication grows beyond
128 bits. Check individual dimensions even after seeing a zero. -/
def product? (acc : Nat) (dims : List Nat) : Option Nat :=
  if acc < u64Limit then
    match dims with
    | [] => some acc
    | d :: ds => if d < u64Limit then product? (acc*d) ds else none
  else none

theorem product?_iff (acc n : Nat) (ds : List Nat) :
    product? acc ds = some n ↔ PrefixesFit acc ds ∧ n = acc * ds.prod := by
  induction ds generalizing acc with
  | nil =>
    rw [product?, prefixesFit_nil]
    split <;> simp_all [eq_comm] <;> omega
  | cons d ds ih =>
    rw [product?, prefixesFit_cons]
    split
    · split <;> simp_all [Nat.mul_assoc] <;> omega
    · simp; omega

namespace Tensor

def byteCount (t : Tensor) : Nat := t.hi - t.lo

def bitCount (t : Tensor) : Nat := t.shape.prod * t.dtype.bits

/-- The value of a scalar occupies one element. -/
theorem scalar_bits (t : Tensor) (h : t.shape = []) : t.bitCount = t.dtype.bits := by
  simp [bitCount, h]

theorem prod_zero_iff (ds : List Nat) : ds.prod = 0 ↔ 0 ∈ ds := by
  induction ds with
  | nil => simp
  | cons d ds ih => simp [Nat.mul_eq_zero, ih, eq_comm (a := d)]

theorem empty_iff (t : Tensor) : t.bitCount = 0 ↔ 0 ∈ t.shape := by
  simp [bitCount, Nat.mul_eq_zero, prod_zero_iff, Nat.ne_of_gt t.dtype.bits_pos]

/-- A tensor agrees with its descriptor, including sub-byte packing. -/
structure Exact (t : Tensor) : Prop where
  ordered : t.lo ≤ t.hi
  checked : PrefixesFit 1 t.shape
  fits : t.bitCount < u64Limit
  size : t.byteCount * 8 = t.bitCount

theorem Exact.empty_iff {t : Tensor} (h : t.Exact) :
    t.lo = t.hi ↔ 0 ∈ t.shape := by
  rw [← t.empty_iff, ← h.size]
  have := h.ordered
  unfold byteCount
  omega

def owns (t : Tensor) (i : Nat) : Prop := t.lo ≤ i ∧ i < t.hi

instance (t : Tensor) (i : Nat) : Decidable (t.owns i) := by unfold owns; infer_instance

def separated (a b : Tensor) : Prop := a.hi ≤ b.lo ∨ b.hi ≤ a.lo

end Tensor

/-- A global, order-independent specification. Every byte has an owner,
all intervals are in range, each has the declared size, and distinct
positions in the list are separated, including empty intervals. -/
structure Layout (base limit : Nat) (xs : List Tensor) : Prop where
  ordered : base ≤ limit
  bounds : ∀ t ∈ xs, base ≤ t.lo ∧ t.hi ≤ limit
  sized : ∀ t ∈ xs, t.Exact
  disjoint : xs.Pairwise Tensor.separated
  covers : ∀ i, base ≤ i → i < limit → ∃ t ∈ xs, t.owns i

theorem Layout.perm {a b : Nat} {xs ys : List Tensor}
    (h : Layout a b xs) (p : xs.Perm ys) : Layout a b ys where
  ordered := h.ordered
  bounds t ht := h.bounds t (p.mem_iff.mpr ht)
  sized t ht := h.sized t (p.mem_iff.mpr ht)
  disjoint := p.pairwise h.disjoint (fun h => h.symm)
  covers i lo hi := by
    obtain ⟨t, ht, own⟩ := h.covers i lo hi
    exact ⟨t, p.mem_iff.mp ht, own⟩

end SafeTensors
