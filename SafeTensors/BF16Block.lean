import SafeTensors.BF16Policies

/-!
A small, independently replayable BF16 / I8 block. The input consists of
little-endian octets and a candidate for the maximum absolute BF16 word.
No frequencies, change flags, alternate codes or precision bounds are
supplied by the recorder.
-/
namespace SafeTensors.BF16

structure Octets where
  b0 : Nat
  b1 : Nat
  b2 : Nat
  b3 : Nat

def Octets.bits (q : Octets) := q.b0 + 256 * (q.b1 + 256 * (q.b2 + 256 * q.b3))

structure Cell where
  low : Nat
  high : Nat
  observed : Nat
  deriving DecidableEq

def Cell.word (c : Cell) := c.low + 256 * c.high

structure Block where
  peak : Nat
  scale : Octets
  zero : Nat
  cells : List Cell

namespace Block
variable (b : Block)

/-- Only the peak and scale participate in policy definitions. The five
unused report fields are fixed at zero. No summary count check is used. -/
def model : Summary := ⟨b.peak, b.scale.bits, 0, 0, 0, 0, 0⟩
def words := b.cells.map Cell.word
def frequency := Policy.frequency b.peak b.words

/-- Compare *recorded* I8 octets (in source order) to the new policy. -/
def changes (x : Policy) :=
  b.cells.countP fun c => decide (c.observed ≠ x.byte c.word)

def cellsOK (c : Cell) : Prop :=
  let s := b.model
  let v := magnitude c.word
  c.low < 256 ∧ c.high < 256 ∧ c.observed < 256 ∧
  c.observed = s.division32.byte c.word ∧ s.Accurate c.word ∧
  valid32 (v * unit) (grid32 s.scale) (s.p.quotient c.word) = true ∧
  inside id (v * s.denominator64 v) (grid32 s.scale) (s.wide.numerator v) = true ∧
  valid32 (v * grid32 s.inv) unit (binary32 (v * grid32 s.inv) unit) = true

instance (c : Cell) : Decidable (b.cellsOK c) := by
  unfold cellsOK
  dsimp only
  infer_instance

def check : Bool :=
  let s := b.model
  decide (b.scale.b0 < 256 ∧ b.scale.b1 < 256 ∧ b.scale.b2 < 256 ∧ b.scale.b3 < 256 ∧
    b.zero = 0 ∧ 0 < magnitude b.peak ∧ Nat.Coprime 127 (magnitude b.peak)) &&
  s.p.valid && valid32 (unit * unit) (grid32 s.scale) s.inv &&
  b.cells.any (fun c => decide (absolute c.word = b.peak)) &&
  b.cells.all (fun c => decide (b.cellsOK c))

/-- The block itself witnesses its positive, finite peak and supplies the
precision checks for all four policies, including all intermediate rounds. -/
def Valid : Prop :=
  b.scale.b0 < 256 ∧ b.scale.b1 < 256 ∧ b.scale.b2 < 256 ∧ b.scale.b3 < 256 ∧
  b.zero = 0 ∧ 0 < magnitude b.peak ∧ Nat.Coprime 127 (magnitude b.peak) ∧
  b.model.p.Scale ∧ Nearest grid32 (unit * unit) (grid32 b.scale.bits) b.model.inv ∧
  (∃ c ∈ b.cells, absolute c.word = b.peak) ∧ ∀ c ∈ b.cells, b.cellsOK c

theorem valid (ok : b.check = true) : b.Valid := by
  simp only [check, Bool.and_eq_true, decide_eq_true_eq, List.any_eq_true, List.all_eq_true] at ok
  obtain ⟨⟨⟨⟨⟨a,d,e,f,z,pos,co⟩,scale⟩,inv⟩,peak⟩,all⟩ := ok
  exact ⟨a,d,e,f,z,pos,co,b.model.p.scale_spec scale,(rn32 inv).2.2,peak,all⟩

theorem cell (ok : b.Valid) (c : Cell) (mem : c ∈ b.cells) :
    let s := b.model
    let v := magnitude c.word
    c.word < 65536 ∧ absolute c.word ≤ b.peak ∧
    c.observed = s.division32.byte c.word ∧ s.Accurate c.word ∧
    Nearest grid32 (v * unit) (grid32 s.scale) (s.p.quotient c.word) ∧
    Nearest id (v * s.denominator64 v) (grid32 s.scale) (s.wide.numerator v) ∧
    Nearest grid32 (v * grid32 s.inv) unit (binary32 (v * grid32 s.inv) unit) := by
  obtain ⟨_,_,_,_,_,_,_,scale,_,_,all⟩ := ok
  obtain ⟨lo,hi,_,eq,accurate,q,w,r⟩ := all c mem
  have small : b.peak < 32640 := scale.2.1
  have order : absolute c.word ≤ absolute b.peak := accurate.2.1
  rw [show absolute b.peak = b.peak from Nat.mod_eq_of_lt (by omega : b.peak < 32768)] at order
  exact ⟨by unfold Cell.word; omega,order,eq,accurate,(rn32 q).2.2,rnInt w,(rn32 r).2.2⟩

theorem precise (ok : b.Valid) (w : Nat) (mem : w ∈ b.words) : b.model.Accurate w := by
  obtain ⟨c,mc,rfl⟩ := List.mem_map.mp mem
  exact (b.cell ok c mc).2.2.2.1

theorem observed (ok : b.Valid) (x : Policy) :
    b.changes x = b.model.division32.differences x b.words := by
  unfold changes Policy.differences words
  rw [List.countP_map]
  have h : ∀ c ∈ b.cells, c.observed = b.model.division32.byte c.word :=
    fun c mc => (b.cell ok c mc).2.2.1
  generalize b.cells = cs at h ⊢
  induction cs with
  | nil => rfl
  | cons c cs ih =>
    rw [List.countP_cons, List.countP_cons, ih (fun u hu => h u (List.mem_cons_of_mem c hu))]
    simp [h c (by simp)]

/-- The recorder never supplies a difference count. Per-policy precision
and observed-byte agreement reduce this count to one frequency scan. -/
def predicted (x : Policy) :=
  let h := magnitude b.peak / 2
  if b.model.division32.code h = x.code h then 0 else b.frequency

theorem count (ok : b.Valid) :
    b.changes b.model.direct = b.predicted b.model.direct ∧
    b.changes b.model.wide = b.predicted b.model.wide ∧
    b.changes b.model.reciprocal32 = b.predicted b.model.reciprocal32 := by
  have acc := b.precise ok
  have eq := b.observed ok
  obtain ⟨_,_,_,_,_,pos,co,_⟩ := ok
  have tally (x : Policy) (hx : ∀ w ∈ b.words, x.Accurate b.peak w) :
      b.changes x = b.predicted x := by
    rw [eq x]
    exact Policy.count b.words pos co fun w hw =>
      ⟨(acc w hw).2.1,(acc w hw).2.2.1,hx w hw⟩
  exact ⟨tally _ (fun w h => (acc w h).2.2.2.1),
    tally _ (fun w h => (acc w h).2.2.2.2.1),
    tally _ (fun w h => (acc w h).2.2.2.2.2)⟩

end Block
end SafeTensors.BF16
