import SafeTensors.TiedGradient

/-!
A complete single-storage checkpoint and two executions. Every measured
F32 value is a bit pattern. A successful observation checks each run
against its own aliasing, without comparing the two runs' gradients,
loss or updated values. Preservation is a separate theorem.
-/
namespace SafeTensors.Ties
open AWQ

/-- Canonical bytes from the single-key, one-duplicate save_model profile.
The eight-byte prefix and the complete body are checked separately below. -/
def header (rows cols : Nat) : List UInt8 :=
  let json := "{\"__metadata__\":{\"lm_head.weight\":\"embedding.weight\"}," ++
    "\"embedding.weight\":{\"dtype\":\"F32\",\"shape\":[" ++ toString rows ++ "," ++
    toString cols ++ "],\"data_offsets\":[0," ++ toString (4 * rows * cols) ++ "]}}"
  let bytes := json.toUTF8.data.toList
  bytes ++ List.replicate ((8 - bytes.length % 8) % 8) 32

/-- A coordinate in the element list selects the four bytes at its
physical file address, including the prefix and padded header. -/
theorem frame_word (json : List UInt8) (ws : List Nat) (i v : Nat) (found : ws[i]? = some v) :
    let file := frame json (ws.flatMap (encodeLE 4))
    (file.drop (8 + json.length + 4*i)).take 4 = encodeLE 4 v := by
  simp only [frame, ← List.drop_drop, List.drop_left' (length_encodeLE ..), List.drop_left]
  induction ws generalizing i with
  | nil => simp at found
  | cons w ws ih =>
    rw [List.flatMap_cons]
    cases i with
    | zero =>
      have id : w = v := by simpa using found
      rw [Nat.mul_zero, List.drop_zero, List.take_left' (length_encodeLE ..), id]
    | succ j =>
      rw [Nat.mul_succ, Nat.add_comm, ← List.drop_drop, List.drop_left' (length_encodeLE ..)]
      exact ih j (by simpa using found)

structure Shape where
  rows : Nat
  cols : Nat
  headRows : Nat

def Shape.size (s : Shape) := s.rows * s.cols
def Shape.headSize (s : Shape) := s.headRows * s.cols

/-- Identifiers are local to one run. Capacity is bytes, offset and strides
are elements, slot is the actual index in the single SGD parameter group. -/
structure Binding where
  rows : Nat
  cols : Nat
  strideRow : Nat
  strideCol : Nat
  offset : Nat
  storage : Nat
  capacity : Nat
  parameter : Nat
  slot : Nat
  before : List Nat
  grad : List Nat
  after : List Nat

def Binding.fits (b : Binding) (rows cols size : Nat) : Bool :=
  let n := rows * cols
  decide (b.rows = rows ∧ b.cols = cols ∧ b.strideRow = cols ∧ b.strideCol = 1 ∧
    b.capacity = 4 * size ∧ b.before.length = n ∧ b.grad.length = n ∧ b.after.length = n) &&
    b.before.all finite32 && b.grad.all finite32 && b.after.all finite32

structure Run where
  base : Binding
  head : Binding
  parameters : Nat
  loss : Nat

namespace Run
variable (s : Run)

def plan : Plan :=
  ⟨s.head.offset, s.head.rows * s.head.cols, decide (s.base.parameter = s.head.parameter)⟩

def binding (head : Bool) := if head then s.head else s.base

def initial := (s.base.before, s.head.before)
def weights : Named := (s.base.before.map units32, s.head.before.map units32)
def gradients : Named := (s.base.grad.map units32, s.head.grad.map units32)
def updated : Named := (s.base.after.map units32, s.head.after.map units32)
def history (d : Driver) (n : Nat) : Named :=
  s.plan.read (s.plan.run d s.weights.1 n)

def metadata (shape : Shape) : Bool :=
  s.base.fits shape.rows shape.cols shape.size && s.head.fits shape.headRows shape.cols shape.size &&
  finite32 s.loss &&
  decide (s.base.storage = s.head.storage ∧ s.base.offset = 0 ∧
          s.head.offset % shape.cols = 0 ∧ s.base.slot = 0 ∧
          s.head.slot = (if s.plan.tied then 0 else 1) ∧ s.parameters = s.head.slot + 1 ∧
          (s.plan.tied = true → s.head.grad = s.base.grad))

/-- Check gradients, the complete loss, both optimizer writes wherever
they occur, and the two post-step views. No other run enters this predicate. -/
def Replays (shape : Shape) (input : List Nat) (b : Probe) : Prop :=
  s.metadata shape = true ∧ s.plan.Valid shape.size ∧ s.plan.count = shape.headSize ∧
  s.initial = s.plan.read input ∧
  s.gradients = s.plan.accumulate (b.gradients shape.rows shape.cols) ∧
  units32 s.loss = b.loss shape.rows shape.cols s.weights ∧
  ((List.range shape.size).all fun i =>
    decide (s.plan.exactAt (b.gradients shape.rows shape.cols) s.weights.1 i)) = true ∧
  s.head.after = (s.plan.read s.base.after).2 ∧
  s.updated = s.history (b.driver shape.rows shape.cols) 1

instance (shape : Shape) (input : List Nat) (b : Probe) :
    Decidable (s.Replays shape input b) := by unfold Replays; infer_instance

theorem exact {shape : Shape} {input : List Nat} {b : Probe}
    (ok : s.Replays shape input b) {i : Nat} (hi : i < shape.size) :
    s.plan.exactAt (b.gradients shape.rows shape.cols) s.weights.1 i := by
  obtain ⟨_,_,_,_,_,_,all,_,_⟩ := ok
  exact of_decide_eq_true (List.all_eq_true.mp all i (List.mem_range.mpr hi))

theorem binding_size {v : Binding} {rows cols size : Nat} (ok : v.fits rows cols size = true) :
    v.before.length = rows * cols := by
  simp only [Binding.fits, Bool.and_eq_true, decide_eq_true_eq] at ok
  obtain ⟨⟨⟨⟨_,_,_,_,_,len,_,_⟩,_⟩,_⟩,_⟩ := ok
  exact len

theorem size {shape : Shape} {input : List Nat} {b : Probe}
    (ok : s.Replays shape input b) : s.weights.1.length = shape.size := by
  have valid := ok.1
  simp only [metadata, Bool.and_eq_true] at valid
  simpa only [weights, Shape.size, List.length_map] using binding_size valid.1.1.1

/-- Every recorded gradient component is the exact finite difference
coefficient of the probe with respect to that autograd leaf. -/
theorem derivative {shape : Shape} {input : List Nat} {b : Probe}
    (ok : s.Replays shape input b)
    (head : Bool) (i : Nat) (hi : i < (s.weights.select head).length) (d : Int) :
    (b.loss shape.rows shape.cols (s.plan.perturb s.weights head i d) - units32 s.loss) * 2^149 =
      (s.gradients.select head)[i]?.getD 0 * d := by
  have valid := ok.1
  simp only [metadata, Bool.and_eq_true] at valid
  have len : s.weights.2.length = s.plan.count := by
    rw [ok.2.2.1]
    simpa only [weights, Shape.headSize, List.length_map] using binding_size valid.1.1.2
  have planOK := ok.2.1
  rw [← s.size ok] at planOK
  obtain ⟨_,_,_,_,grad,loss,_⟩ := ok
  rw [grad, loss]
  exact b.difference _ _ _ _ planOK len head i hi d

theorem start {shape : Shape} {input : List Nat} {b : Probe}
    (ok : s.Replays shape input b) : s.weights.1 = input.map units32 := by
  exact congrArg (fun x : List Nat × List Nat => x.1.map units32) ok.2.2.2.1

theorem coordinate {shape : Shape} {input : List Nat} {b : Probe}
    (ok : s.Replays shape input b) (head : Bool) (i v : Nat)
    (read : (s.binding head).before[i]? = some v) :
    input[(s.binding head).offset + i]? = some v := by
  have initial := ok.2.2.2.1
  have valid := ok.1
  simp only [metadata, Bool.and_eq_true, decide_eq_true_eq] at valid
  cases head with
  | false =>
    have eq : s.base.before = input := congrArg Prod.fst initial
    change s.base.before[i]? = some v at read
    change input[s.base.offset + i]? = some v
    rw [valid.2.2.1, Nat.zero_add, ← eq]
    exact read
  | true =>
    have eq : s.head.before = (input.drop s.head.offset).take s.plan.count :=
      congrArg Prod.snd initial
    change s.head.before[i]? = some v at read
    rw [eq, List.getElem?_take, List.getElem?_drop] at read
    split at read
    · exact read
    · contradiction

theorem step_at {shape : Shape} {input : List Nat} {b : Probe}
    (ok : s.Replays shape input b) {i : Nat} (hi : i < shape.size) :
    s.updated.1[i]?.getD 0 =
    s.plan.cell (fun _ _ => sgd) (b.gradients shape.rows shape.cols) i (s.weights.1[i]?.getD 0) := by
  have h : i < s.weights.1.length := by rw [s.size ok]; exact hi
  obtain ⟨_,_,_,_,_,_,_,_,step⟩ := ok
  rw [step]
  simp only [history, Plan.read, Plan.run, Plan.advance, Probe.driver, List.getElem?_map,
    List.getElem?_range h, Option.map_some, Option.getD_some]

/-- Equality of full histories, allowing deterministic feedback
from both views at every step. -/
theorem histories {t : Run} (p : s.plan = t.plan) (start : s.weights = t.weights)
    (d : Driver) (n : Nat) : s.history d n = t.history d n := by
  unfold history
  rw [p, start]

end Run

structure Record where
  checkpoint : List UInt8
  probe : Probe
  source : Run
  loaded : Run

namespace Record
variable (r : Record)

def shape : Shape := ⟨r.source.base.rows, r.source.base.cols, r.source.head.rows⟩
def json := header r.shape.rows r.shape.cols
def data := r.source.base.before.flatMap (encodeLE 4)
def driver := r.probe.driver r.shape.rows r.shape.cols

/-- Discrepancies count numerical cells. Signed zeros count as equal.
Initial values and gradients count both names. Updates count storage once. -/
def changes (a b : List Int) := (a.zip b).countP fun x => decide (x.1 ≠ x.2)

def initialDifferences :=
  changes r.source.weights.1 r.loaded.weights.1 + changes r.source.weights.2 r.loaded.weights.2
def gradientDifferences :=
  changes r.source.gradients.1 r.loaded.gradients.1 + changes r.source.gradients.2 r.loaded.gradients.2
def updateDifferences := changes r.source.updated.1 r.loaded.updated.1
def counterDifferences :=
  changes (r.source.history Plan.counter 1).1 (r.loaded.history Plan.counter 1).1

/-- Well-formed evidence can expose an incompatible restore. Both runs
must correspond to the same physical file and the same probe. -/
def Observed : Prop :=
  0 < r.shape.rows ∧ 0 < r.shape.cols ∧ r.json.length < u64Limit ∧
  r.checkpoint = frame r.json r.data ∧
  r.probe.valid r.shape.rows r.shape.cols r.shape.headRows = true ∧
  r.source.Replays r.shape r.source.base.before r.probe ∧
  r.loaded.Replays r.shape r.source.base.before r.probe

instance : Decidable r.Observed := by unfold Observed; infer_instance

def observed : Bool := decide r.Observed

def check : Bool :=
  r.observed && decide (r.source.head.offset = r.loaded.head.offset ∧
    (r.source.base.parameter = r.source.head.parameter ↔
      r.loaded.base.parameter = r.loaded.head.parameter))

def location (head : Bool) (i : Nat) :=
  8 + r.json.length + 4 * ((r.loaded.binding head).offset + i)

/-- Every loaded word, including a dropped name, is recoverable from
its absolute address in this very file. -/
def Mapped : Prop :=
  ∀ (head : Bool) (i v : Nat), (r.loaded.binding head).before[i]? = some v →
    decodeLE ((r.checkpoint.drop (r.location head i)).take 4) = v

theorem mapped (evidence : r.observed = true) : r.Mapped := by
  intro head i v read
  obtain ⟨_,_,_,file,_,s,t⟩ := of_decide_eq_true evidence
  have found := r.loaded.coordinate t head i v read
  have valid := s.1
  simp only [Run.metadata, Binding.fits, Bool.and_eq_true] at valid
  obtain ⟨⟨⟨_,finite⟩,_⟩,_⟩ := valid.1.1.1
  have bound := List.all_eq_true.mp finite v (List.mem_of_getElem? found)
  simp only [finite32, decide_eq_true_eq] at bound
  rw [file, data, location, frame_word _ _ _ _ found]
  exact decode_encodeLE _ _ (by change v < 2^32; exact bound.1)

/-- The local witness contains no comparisons of the two executions'
actual outcomes. The results below are consequences of the correspondence. -/
structure Preserved : Prop where
  file : splitFrame r.checkpoint = some (r.json, r.data)
  address : r.Mapped
  restored : r.source.initial = r.loaded.initial
  effect : r.source.plan.Equivalent r.loaded.plan r.shape.size
  gradients : r.source.gradients = r.loaded.gradients
  objective : units32 r.source.loss = units32 r.loaded.loss
  derivative : ∀ (head : Bool) (i : Nat), i < (r.loaded.weights.select head).length →
    ∀ (d : Int), (r.probe.loss r.shape.rows r.shape.cols
      (r.loaded.plan.perturb r.loaded.weights head i d) - units32 r.loaded.loss) * 2^149 =
      (r.loaded.gradients.select head)[i]?.getD 0 * d
  updated : r.source.updated = r.loaded.updated
  future : ∀ d n, r.source.history d n = r.loaded.history d n
  exact : ∀ i, i < r.shape.size →
    r.loaded.plan.exactAt (r.probe.gradients r.shape.rows r.shape.cols) r.loaded.weights.1 i

/-- A failure of optimizer equivalence follows from a certified topology
mismatch even when a particular loss or update happens to agree. -/
theorem refusal (evidence : r.observed = true) (bad : r.check = false) :
    ¬r.source.plan.Equivalent r.loaded.plan r.shape.size := by
  intro h
  obtain ⟨_,_,_,_,_,s,t⟩ := of_decide_eq_true evidence
  have plans := (r.source.plan.equivalent_iff s.2.1 t.2.1
    (s.2.2.1.trans t.2.2.1.symm)).mp h
  have start := congrArg Plan.start plans
  have tied := congrArg Plan.tied plans
  simp only [Run.plan, decide_eq_decide] at start tied
  simp [check, evidence, start, tied] at bad

/-- Even when all the recorded outputs agree, one deterministic driver
separates the two plans starting from the actual checkpoint. -/
theorem distinguish (evidence : r.observed = true) (bad : r.check = false) :
    r.source.history Plan.counter 1 ≠ r.loaded.history Plan.counter 1 := by
  intro all
  have same := congrArg Prod.fst all
  obtain ⟨_,_,_,_,_,s,t⟩ := of_decide_eq_true evidence
  have counts := s.2.2.1.trans t.2.2.1.symm
  have a := s.2.1
  have b := t.2.1
  have root := (r.source.start s).trans (r.loaded.start t).symm
  simp only [Run.history, Plan.read, ← root] at same
  have eq := (r.source.plan.equivalent_iff a b counts).mpr
  rw [← r.source.size s] at a b
  exact r.refusal evidence bad (eq (r.source.plan.counter_complete a b counts same))

/-- A stronger, measured counterexample when the actual probe diverges. -/
theorem divergence (evidence : r.observed = true) (bad : r.source.updated ≠ r.loaded.updated) :
    r.source.history r.driver 1 ≠ r.loaded.history r.driver 1 := by
  obtain ⟨_,_,_,_,_,⟨_,_,_,_,_,_,_,_,a⟩,⟨_,_,_,_,_,_,_,_,b⟩⟩ :=
    of_decide_eq_true evidence
  rw [a,b] at bad
  exact bad

/-- Explain every measured discrepancy when a single Parameter is
recreated as two full leaves on the very same storage. The formula uses
only the file value and the embedding contribution to the gradient. -/
theorem split_effect (evidence : r.observed = true)
    (tied : r.source.plan.tied = true) (split : r.loaded.plan.tied = false)
    (i : Nat) (hi : i < r.shape.size) :
    16384 * (r.loaded.updated.1[i]?.getD 0 - r.source.updated.1[i]?.getD 0) =
    16 * (r.probe.gradients r.shape.rows r.shape.cols).1[i]?.getD 0 -
    127 * r.source.weights.1[i]?.getD 0 := by
  obtain ⟨_,_,_,_,_,s,t⟩ := of_decide_eq_true evidence
  have a := r.source.exact s hi
  have b := r.loaded.exact t hi
  have root := (r.loaded.start t).trans (r.source.start s).symm
  have full := (s.2.1.2.2 tied).2
  have same := t.2.2.1.trans s.2.2.1.symm
  have bound := t.2.1.2.1
  have h : i < r.source.plan.count := by omega
  have zero : r.loaded.plan.start = 0 := by omega
  have once : r.source.plan.twice i = false := by simp [Plan.twice, tied]
  have twice : r.loaded.plan.twice i = true := by simp [Plan.twice, split, zero, same, h]
  rw [r.source.step_at s hi, r.loaded.step_at t hi]
  simp only [Plan.exactAt, Plan.cell, Plan.accumulate, root, once, twice, tied, split, zero,
    Bool.false_eq_true, ite_true, ite_false, Nat.sub_zero, List.getElem?_map, List.getElem?_range h,
    Option.map_some, Option.getD_some] at a b ⊢
  exact split_delta a.1 b.1 (b.2 trivial)

end Record

/-- File correspondence, current observations and arbitrary future
pointwise updates from a single closed acceptance witness. -/
theorem sound {r : Record} (ok : r.check = true) : r.Preserved := by
  have address := r.mapped (Bool.and_eq_true _ _ ▸ ok : _ ∧ _).1
  simp only [Record.check, Record.observed, Bool.and_eq_true, decide_eq_true_eq] at ok
  obtain ⟨⟨_,_,hdr,file,_,s,t⟩,offset,tied⟩ := ok
  have plans : r.source.plan = r.loaded.plan := by
    have count := s.2.2.1.trans t.2.2.1.symm
    simp only [Run.plan] at count ⊢
    simp only [offset, count, tied]
  have precise := @Run.exact _ _ _ _ t
  have derivative := r.loaded.derivative t
  obtain ⟨_,a,c,fromS,backS,lossS,_,_,stepS⟩ := s
  obtain ⟨_,b,d,fromT,backT,lossT,_,_,stepT⟩ := t
  have starts := fromS.trans ((congrArg (fun p : Plan => p.read r.source.base.before) plans).trans
    fromT.symm)
  have weights : r.source.weights = r.loaded.weights :=
    congrArg (fun pair => (pair.1.map units32, pair.2.map units32)) starts
  have future := r.source.histories plans weights
  refine ⟨file.symm ▸ split_frame _ _ hdr, address, starts,
    (r.source.plan.equivalent_iff a b (c.trans d.symm)).mpr plans, ?_, ?_, derivative, ?_, future, ?_⟩
  · rw [backS,backT,plans]
  · rw [lossS,lossT,weights]
  · exact stepS.trans ((future _ 1).trans stepT.symm)
  · intro i hi
    exact precise hi

/-- Completeness within the independently checked evidence profile. -/
theorem complete {r : Record} (evidence : r.observed = true) :
    r.check = true ↔ ∀ d n, r.source.history d n = r.loaded.history d n := by
  refine ⟨fun h => (sound h).future, fun h => ?_⟩
  cases verdict : r.check with
  | false => exact False.elim (r.distinguish evidence verdict (h _ 1))
  | true => rfl

end SafeTensors.Ties
