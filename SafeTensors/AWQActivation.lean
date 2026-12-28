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

def Batch.z (a : Batch) (i : Nat) (bad : Bool) : U4 :=
  let b := if bad then a.naiveZeros else a.zeros
  if i % 2 = 0 then lower b else upper b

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

theorem Batch.preserved {a : Batch} {i : Nat} {lane : J}
    (ok : a.check i lane = true) (bad : Bool) : a.converted i bad = a.source lane bad := by
  simp only [check, Bool.and_eq_true, decide_eq_true_eq] at ok
  obtain ⟨⟨⟨⟨⟨normal,wide⟩,good⟩,wrong⟩,_⟩,all⟩ := ok
  have zero : a.z i bad = a.zero.nibble (order bad lane) := by
    cases bad
    · exact good
    · exact wrong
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

def Probe.check (p : Probe) : Bool :=
  finite32 p.bias && finite32 p.actual && finite32 p.naive &&
  p.batches.zipIdx.all fun (a,i) => a.check i p.lane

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
