import SafeTensors.AWQBits
import SafeTensors.AWQLayout

/-!
An executable certificate checker for a 128 × 8 AWQ tile. A packet carries
two source I32 words, a byte for each of eight output columns from each
serialized MatMulNBits graph, and the observed output bits from two rows of
an identity probe. This representation avoids reducing a flat list lookup
for every coefficient during kernel and Nanoda replay.
-/

namespace SafeTensors.AWQ

def eight {α : Type} (a b c d e f g h : α) (j : J) : α :=
  match j.val with
  | 0 => a | 1 => b | 2 => c | 3 => d
  | 4 => e | 5 => f | 6 => g | _ => h

structure Params where
  zeroAt : Nat
  scaleAt : Nat
  zero : Word
  scale : J → Half
  correctZero : J → UInt8
  naiveZero : J → UInt8
  widened : J → Nat

/-- One column-major pair of rows from the serialized graph and CPU run. -/
structure Samples where
  packed : J → UInt8
  firstBits : J → Nat
  secondBits : J → Nat

structure Packet where
  firstAt : Nat
  secondAt : Nat
  packedAt : Nat
  first : Word
  second : Word
  correct : Samples
  naive : Samples

def Packet.samples (p : Packet) (bad : Bool) := if bad then p.naive else p.correct

def Params.zeroBytes (a : Params) (bad : Bool) := if bad then a.naiveZero else a.correctZero

def order (bad : Bool) : J → J := if bad then id else slot

def Params.check (a : Params) : Bool :=
  (List.finRange 8).all fun j =>
    (a.scale j).normal &&
    decide (a.widened j = (a.scale j).widen) &&
    decide (a.correctZero j = pair (a.zero.read j) 0) &&
    decide (a.naiveZero j = pair (a.zero.nibble j) 0)

def centered (w z : Word) (lane : J) : Int :=
  ((w.nibble lane).val : Int) - (z.nibble lane).val

def Packet.checkAt (p : Packet) (a : Params) (bad : Bool) (j : J) : Bool :=
  let lane := order bad j
  let s := p.samples bad
  decide (s.packed j = pair (p.first.nibble lane) (p.second.nibble lane)) &&
  represents (s.firstBits j) (centered p.first a.zero lane * (a.scale j).units) &&
  represents (s.secondBits j) (centered p.second a.zero lane * (a.scale j).units)

def Packet.check (a : Params) (p : Packet) : Bool :=
  (List.finRange 8).all fun j => p.checkAt a false j && p.checkAt a true j

def Packet.misses (p : Packet) : Nat :=
  ((List.finRange 8).map fun j =>
    (if p.correct.firstBits j = p.naive.firstBits j then 0 else 1) +
    (if p.correct.secondBits j = p.naive.secondBits j then 0 else 1)).sum

def differences (rows : List Packet) := (rows.map Packet.misses).sum

structure Witness where
  params : Params
  rows : List Packet
  length : rows.length = 64
  params_ok : params.check = true
  rows_ok : rows.all (Packet.check params) = true

namespace Witness
variable (w : Witness)

def block (p : P) : Packet := w.rows[p.val]'(by rw [w.length]; exact p.isLt)

def source : Source where
  qweight k := if k.val % 2 = 0 then (w.block (packet k)).first else (w.block (packet k)).second
  qzeros := w.params.zero
  scales := w.params.scale

def recorded (bad : Bool) : Target where
  weights j p := ((w.block p).samples bad).packed j
  zeros := w.params.zeroBytes bad
  scales := w.params.widened

def observed (bad : Bool) (k : K) (j : J) : Nat :=
  let obs := (w.block (packet k)).samples bad
  if k.val % 2 = 0 then obs.firstBits j else obs.secondBits j

private theorem metadata (j : J) :
    (w.params.scale j).normal = true ∧
    w.params.widened j = (w.params.scale j).widen ∧
    w.params.correctZero j = pair (w.params.zero.read j) 0 ∧
    w.params.naiveZero j = pair (w.params.zero.nibble j) 0 := by
  have h := List.all_eq_true.mp w.params_ok j (List.mem_finRange j)
  simpa only [Bool.and_eq_true, decide_eq_true_eq, and_assoc] using h

private theorem sample (p : P) (bad : Bool) (j : J) :
    let r := w.block p
    let s := r.samples bad
    let lane := order bad j
    s.packed j = pair (r.first.nibble lane) (r.second.nibble lane) ∧
    represents (s.firstBits j)
      (centered r.first w.params.zero lane * (w.params.scale j).units) = true ∧
    represents (s.secondBits j)
      (centered r.second w.params.zero lane * (w.params.scale j).units) = true := by
  have mem : w.block p ∈ w.rows := List.getElem_mem _
  have hp := List.all_eq_true.mp w.rows_ok _ mem
  have hj := List.all_eq_true.mp hp j (List.mem_finRange j)
  rw [Bool.and_eq_true] at hj
  have run : (w.block p).checkAt w.params bad j = true := by
    cases bad
    · exact hj.1
    · exact hj.2
  simpa only [Packet.checkAt, Bool.and_eq_true, decide_eq_true_eq, and_assoc] using run

@[simp] theorem first (p : P) : w.source.qweight (even p) = (w.block p).first := by
  have h : packet (even p) = p := by apply Fin.ext; simp only [packet, even]; omega
  simp only [source, h, ite_eq_left (show (even p).val % 2 = 0 by simp only [even]; omega)]

@[simp] theorem second (p : P) : w.source.qweight (odd p) = (w.block p).second := by
  have h : packet (odd p) = p := by apply Fin.ext; simp only [packet, odd]; omega
  simp only [source, h, ite_eq_right (show ¬(odd p).val % 2 = 0 by simp only [odd]; omega)]

/-- The bytes read back from *both* graphs match their respective conversion
formula, including both nibbles, the padded zero point and all scale bits. -/
theorem initializers (bad : Bool) :
    w.recorded bad = repackWith (order bad) w.source := by
  have weights : (w.recorded bad).weights = (repackWith (order bad) w.source).weights := by
    funext j p
    simp only [repackWith, w.first, w.second]
    exact (w.sample p bad j).1
  have zeros : (w.recorded bad).zeros = (repackWith (order bad) w.source).zeros := by
    funext j
    cases bad
    · exact (w.metadata j).2.2.1
    · exact (w.metadata j).2.2.2
  have scales : (w.recorded bad).scales = (repackWith (order bad) w.source).scales :=
    funext fun j => (w.metadata j).2.1
  change Target.mk (w.recorded bad).weights (w.recorded bad).zeros (w.recorded bad).scales = _
  rw [weights, zeros, scales]

/-- The converted tile preserves every exact dot product for integer inputs. -/
theorem exact_dot (x : K → Int) (j : J) :
    dot x (w.recorded false).coeff j = dot x w.source.coeff j := by
  rw [w.initializers]
  exact repack_dot w.source x j (w.metadata j).1

private theorem output (bad : Bool) (k : K) (j : J) :
    represents (w.observed bad k j)
      (centered (w.source.qweight k) w.params.zero (order bad j) * (w.params.scale j).units) = true := by
  have h := (w.sample (packet k) bad j).2
  unfold observed source
  dsimp only
  split
  · exact h.1
  · exact h.2

/-- A one-hot input reads a single coefficient. Each observed binary32 value
has the exact mathematical value, with the single canonical encoding. -/
theorem exact_output (k : K) (j : J) :
    represents (w.observed false k j) (w.source.coeff k j) = true :=
  w.output false k j

theorem naive_output (k : K) (j : J) :
    represents (w.observed true k j)
      (w.source.code k (channel j) * (w.source.scales j).units) = true := by
  simp only [Source.code, Word.read, slot_channel]
  exact w.output true k j

/-- This characterizes the silent failure, including coincidentally correct
outputs. Channel 0 and 7 are always fixed points. -/
theorem same_bits_iff (k : K) (j : J) :
    w.observed false k j = w.observed true k j ↔
      w.source.code k j = w.source.code k (channel j) :=
  bits_eq_iff (w.exact_output k j) (w.naive_output k j)

theorem basis_output (k : K) (j : J) :
    represents (w.observed false k j) (dot (basis k) (w.recorded false).coeff j) = true := by
  rw [w.exact_dot, dot_basis]
  exact w.exact_output k j

/-- The count on raw samples is the number of locations where using the
physical order changes the exact logical code. -/
theorem differences_eq :
    differences w.rows = ((List.finRange 64).map fun p =>
      ((List.finRange 8).map fun j =>
        (if w.source.code (even p) j = w.source.code (even p) (channel j) then 0 else 1) +
        (if w.source.code (odd p) j = w.source.code (odd p) (channel j) then 0 else 1)).sum).sum := by
  have rows : w.rows = (List.finRange 64).map w.block := by
    apply List.ext_getElem (by simp [w.length])
    intro i hi hi'
    rw [List.getElem_map, List.getElem_finRange]
    rfl
  rw [differences, rows, List.map_map]
  apply congrArg List.sum
  apply List.map_congr_left
  intro p _
  have e : packet (even p) = p := by apply Fin.ext; simp only [packet, even]; omega
  have o : packet (odd p) = p := by apply Fin.ext; simp only [packet, odd]; omega
  simp only [← w.same_bits_iff, observed, e, o,
    ite_eq_left (show (even p).val % 2 = 0 by simp only [even]; omega),
    ite_eq_right (show ¬(odd p).val % 2 = 0 by simp only [odd]; omega)]
  rfl

/-- File-local position attached to the exact I32 bytes used as input. -/
def fileOffset (k : K) : Nat :=
  if k.val % 2 = 0 then (w.block (packet k)).firstAt else (w.block (packet k)).secondAt

end Witness

namespace Projection
variable {r : Inspection} {groups packs : Nat} (m : Projection r groups packs)
    (g : Fin groups) (p : Fin packs) (w : Witness)

/-- Check the recorded source addresses and the offset of the first
selected column in the flattened MatMulNBits B initializer. -/
def placed : Bool :=
  decide (w.params.zeroAt = (m.zero.fileOffsets r.headerBytes).1 + (g.val * packs + p.val) * 4 ∧
    w.params.scaleAt = (m.scale.fileOffsets r.headerBytes).1 + (g.val * (8 * packs) + 8 * p.val) * 2) &&
  (List.finRange 128).all fun k =>
    decide (w.fileOffset k = (m.weight.fileOffsets r.headerBytes).1 +
      (input g.val k * packs + p.val) * 4 ∧
      (w.block (packet k)).packedAt = 8 * p.val * 64 + k.val / 2)

/-- The boxed bytes are located at the correct physical cells, including
their grouping axis, column and packed destination. -/
theorem placed_layout (ok : m.placed g p w = true) (k : K) (j : J) :
    Cell r m.weight (input g.val k) p.val 4 (w.fileOffset k) ∧
    Cell r m.zero (input g.val k / 128) p.val 4 w.params.zeroAt ∧
    Cell r m.scale (input g.val k / 128) (output p.val j) 2 (w.params.scaleAt + 2 * j.val) ∧
    rowMajor [output p.val j, 0, (packet k).val] [8 * packs, 1, 64] =
      (w.block (packet k)).packedAt + 64 * j.val := by
  rw [placed, Bool.and_eq_true, decide_eq_true_eq] at ok
  obtain ⟨⟨hz, hs⟩, rows⟩ := ok
  have hw := of_decide_eq_true (List.all_eq_true.mp rows k (List.mem_finRange _))
  rw [hw.1, hz, hs, hw.2, (target_index p k j).2.1]
  refine ⟨m.weight_cell g p k, m.zero_cell g p k, ?_, by unfold output; omega⟩
  rw [Nat.add_assoc, Nat.mul_comm 2, ← Nat.add_mul, Nat.add_assoc (g.val * _)]
  exact m.scale_cell g p k j

end Projection
end SafeTensors.AWQ
