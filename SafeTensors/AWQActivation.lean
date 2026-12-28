import SafeTensors.AWQCertificate

/-!
An exact projection of a *measured* binary32 activation. A finite binary32
value is an integer times 2^-149. A product of two such values is an
integer times 2^-298. The checker takes the RMSNorm result as input,
without assuming a particular floating-point reduction order in the CPU.
-/

namespace SafeTensors.AWQ.Activation

structure RowPair where
  x : Nat
  y : Nat
  w0 : Word
  w1 : Word
  actual : UInt8
  naive : UInt8

structure Batch where
  zero : Word
  scale : Half
  widened : Nat
  zeros : UInt8
  naiveZeros : UInt8
  terms : List RowPair

structure Probe where
  lane : J
  bias : Nat
  batches : List Batch
  actual : Nat
  naive : Nat

def weighted (r : RowPair) (lo hi z : U4) : Int :=
  units32 r.x * ((lo.val : Int) - z.val) + units32 r.y * ((hi.val : Int) - z.val)

def RowPair.packed (r : RowPair) (bad : Bool) := if bad then r.naive else r.actual

def RowPair.check (r : RowPair) (lane : J) (bad : Bool) : Bool :=
  decide (r.packed bad = pair (r.w0.nibble (order bad lane)) (r.w1.nibble (order bad lane)))

def Batch.zeroByte (a : Batch) (bad : Bool) := if bad then a.naiveZeros else a.zeros

def Batch.z (a : Batch) (i : Nat) (bad : Bool) : U4 :=
  if i % 2 = 0 then lower (a.zeroByte bad) else upper (a.zeroByte bad)

def Batch.check (a : Batch) (i : Nat) (lane : J) : Bool :=
  a.scale.normal && decide (a.widened = a.scale.widen) &&
    decide (a.z i false = a.zero.read lane) && decide (a.z i true = a.zero.nibble lane) &&
    decide (a.terms.length = 64) &&
    a.terms.all (fun r => finite32 r.x && finite32 r.y && r.check lane false && r.check lane true)

def Batch.source (a : Batch) (lane : J) (bad : Bool) : Int :=
  let j := order bad lane
  (a.terms.map fun r =>
    weighted r (r.w0.nibble j) (r.w1.nibble j) (a.zero.nibble j)).sum * a.scale.units

def Batch.converted (a : Batch) (i : Nat) (bad : Bool) : Int :=
  (a.terms.map fun r =>
    weighted r (lower (r.packed bad)) (upper (r.packed bad)) (a.z i bad)).sum * units32 a.widened

theorem Batch.zero_exact {a : Batch} {i : Nat} {lane : J} (ok : a.check i lane = true)
    (bad : Bool) : a.z i bad = a.zero.nibble (order bad lane) := by
  simp only [check, Bool.and_eq_true, decide_eq_true_eq] at ok
  cases bad
  · exact ok.1.1.1.2
  · exact ok.1.1.2

theorem Batch.preserved {a : Batch} {i : Nat} {lane : J}
    (ok : a.check i lane = true) (bad : Bool) : a.converted i bad = a.source lane bad := by
  have zero := Batch.zero_exact ok bad
  simp only [check, Bool.and_eq_true, decide_eq_true_eq] at ok
  obtain ⟨⟨⟨⟨⟨normal,wide⟩,_⟩,_⟩,_⟩,all⟩ := ok
  unfold converted source
  rw [wide, Half.widen_exact normal, zero]
  apply congrArg (· * (a.scale.units : Int))
  apply congrArg List.sum
  apply List.map_congr_left
  intro r mem
  have test := List.all_eq_true.mp all r mem
  simp only [Bool.and_eq_true, RowPair.check, decide_eq_true_eq] at test
  cases bad
  · rw [test.1.2, lower_pair, upper_pair]
  · rw [test.2, lower_pair, upper_pair]

/-- The trace records a byte at each input group, even though each pair
of groups shares a single zero-point byte. Reject inconsistent copies. -/
def Probe.paired (p : Probe) : Bool :=
  (List.range (p.batches.length / 2)).all fun i =>
    match p.batches[2*i]?, p.batches[2*i+1]? with
    | some a, some b => decide (a.zeros = b.zeros ∧ a.naiveZeros = b.naiveZeros)
    | _, _ => false

def Probe.check (p : Probe) : Bool :=
  finite32 p.bias && finite32 p.actual && finite32 p.naive && p.paired &&
  p.batches.zipIdx.all fun (a,i) => a.check i p.lane

theorem Probe.batch_ok {p : Probe} (ok : p.check = true) (i : Nat)
    (hi : i < p.batches.length) : p.batches[i].check i p.lane = true := by
  simp only [check, Bool.and_eq_true] at ok
  have h := List.all_eq_true.mp ok.2 _ (List.getElem_mem
    (l := p.batches.zipIdx) (n := i) (by simpa using hi))
  simpa only [List.getElem_zipIdx, Nat.zero_add] using h

/-- In both recorded graphs the physical byte at pair i is uniquely
determined by the two source zero words, including the unused nibble
of each separate batch observation. -/
theorem Probe.shared_zeros {p : Probe} (ok : p.check = true) (bad : Bool) (i : Nat)
    (hi : 2*i + 1 < p.batches.length) :
    let a := p.batches[2*i]'(by omega)
    let b := p.batches[2*i+1]
    a.zeroByte bad = b.zeroByte bad ∧
    a.zeroByte bad = pair (a.zero.nibble (order bad p.lane))
      (b.zero.nibble (order bad p.lane)) := by
  have left := Batch.zero_exact (batch_ok ok (2*i) (by omega)) bad
  have right := Batch.zero_exact (batch_ok ok (2*i+1) hi) bad
  simp only [check, Bool.and_eq_true] at ok
  have copies := List.all_eq_true.mp ok.1.2 i (List.mem_range.mpr (by omega))
  simp only [List.getElem?_eq_getElem (show 2*i < p.batches.length by omega),
    List.getElem?_eq_getElem hi, decide_eq_true_eq] at copies
  have eq : (p.batches[2*i]'(by omega)).zeroByte bad = p.batches[2*i+1].zeroByte bad := by
    cases bad
    · exact copies.1
    · exact copies.2
  refine ⟨eq, ?_⟩
  simp only [Batch.z, ite_eq_left (show 2*i % 2 = 0 by omega)] at left
  simp only [Batch.z, ite_eq_right (show ¬ (2*i+1) % 2 = 0 by omega)] at right
  rw [← left, ← right, ← eq, pair_split]

def Probe.source (p : Probe) (bad : Bool) : Int :=
  units32 p.bias * 2^149 + (p.batches.map fun a => a.source p.lane bad).sum

def Probe.converted (p : Probe) (bad : Bool) : Int :=
  units32 p.bias * 2^149 + (p.batches.zipIdx.map fun (a,i) => a.converted i bad).sum

theorem Probe.preserved {p : Probe} (ok : p.check = true) (bad : Bool) :
    p.converted bad = p.source bad := by
  simp only [check, Bool.and_eq_true] at ok
  unfold converted source
  apply congrArg (units32 p.bias * 2^149 + ·)
  apply congrArg List.sum
  apply List.ext_getElem (by simp)
  intro i hi hj
  rw [List.getElem_map, List.getElem_map]
  have h := List.all_eq_true.mp ok.2 _ (List.getElem_mem
    (l := p.batches.zipIdx) (n := i) (by simpa using hi))
  simp only [List.getElem_zipIdx] at h ⊢
  exact Batch.preserved h bad

/-- Error below 10^-4, measured against the exact sum for the recorded input. -/
def close (observed : Nat) (exactValue : Int) : Prop :=
  (units32 observed * 2^149 - exactValue).natAbs * 10000 < 2^298

instance (observed : Nat) (exactValue : Int) : Decidable (close observed exactValue) :=
  inferInstanceAs (Decidable (_ < _ : Prop))

end SafeTensors.AWQ.Activation
