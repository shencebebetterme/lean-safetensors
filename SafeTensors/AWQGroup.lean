import SafeTensors.AWQCertificate

/-!
Check the whole group of a conversion, including the CPU probes. The
standalone reader supplies bounded Safetensors fields with the specified
extents. No tensor runtime is needed to recheck the resulting artifact.
-/

namespace SafeTensors.AWQ

/-- Contiguous row-major bytes. Width is bytes per scalar. -/
structure Field (rows cols width : Nat) where
  data : ByteArray
  extent : data.size = rows * cols * width

namespace Field
variable {rows cols width : Nat}

def byte (a : Field rows cols width) (i : Fin rows) (j : Fin cols) (b : Fin width) : UInt8 :=
  a.data[(i.val * cols + j.val) * width + b.val]'(by
    rw [a.extent]
    have lim : i.val * cols + j.val < rows * cols := by
      have h := Nat.mul_le_mul_right cols i.isLt
      rw [Nat.succ_mul] at h
      omega
    have h := Nat.mul_le_mul_right width lim
    rw [Nat.succ_mul] at h
    omega)

def word (a : Field rows cols 4) (i : Fin rows) (j : Fin cols) : Word :=
  ⟨a.byte i j 0, a.byte i j 1, a.byte i j 2, a.byte i j 3⟩

def half (a : Field rows cols 2) (i : Fin rows) (j : Fin cols) : Half :=
  ⟨a.byte i j 0, a.byte i j 1⟩

end Field

structure Observations (packs : Nat) where
  packed : Field (8 * packs) 64 1
  zeros : Field (8 * packs) 1 1
  basis : Field 128 (8 * packs) 4
  ones : Field 1 (8 * packs) 4

structure Group (packs : Nat) where
  qweight : Field 128 packs 4
  qzeros : Field 1 packs 4
  scales : Field 1 (8 * packs) 2
  widened : Field (8 * packs) 1 4
  correct : Observations packs
  naive : Observations packs

namespace Group
variable {n : Nat} (g : Group n) (p : Fin n)

def col (p : Fin n) (j : J) : Fin (8 * n) := ⟨output p.val j, by unfold output; omega⟩

theorem covers (j : Fin (8 * n)) :
    ∃ (p : Fin n) (lane : J), col p lane = j ∧
      ∀ (q : Fin n) (i : J), col q i = j → q = p ∧ i = lane := by
  refine ⟨⟨j.val / 8, by omega⟩, ⟨j.val % 8, by omega⟩, ?_, ?_⟩
  · apply Fin.ext
    exact Nat.div_add_mod _ _
  · intro q i h
    have eq := congrArg Fin.val h
    simp only [col, output] at eq
    simp only [Fin.ext_iff]
    omega

def run (bad : Bool) := if bad then g.naive else g.correct

def source : Source where
  qweight k := g.qweight.word k p
  qzeros := g.qzeros.word 0 p
  scales j := g.scales.half 0 (col p j)

def target (bad : Bool) : Target where
  weights j i := (g.run bad).packed.byte (col p j) i 0
  zeros j := (g.run bad).zeros.byte (col p j) 0 0
  scales j := (g.widened.word (col p j) 0).bits

def params : Params where
  zeroAt := 4 * p.val
  scaleAt := 16 * p.val
  zero := (g.source p).qzeros
  scale := (g.source p).scales
  correctZero := (g.target p false).zeros
  naiveZero := (g.target p true).zeros
  widened := (g.target p false).scales

def observed (bad : Bool) (k : K) (j : J) := ((g.run bad).basis.word k (col p j)).bits

def samples (bad : Bool) (i : P) : Samples where
  packed j := (g.target p bad).weights j i
  firstBits := g.observed p bad (even i)
  secondBits := g.observed p bad (odd i)

def packetAt (i : P) : Packet where
  firstAt := ((even i).val * n + p.val) * 4
  secondAt := ((odd i).val * n + p.val) * 4
  packedAt := p.val * 8 * 64 + i.val
  first := (g.source p).qweight (even i)
  second := (g.source p).qweight (odd i)
  correct := g.samples p false i
  naive := g.samples p true i

def rows := List.ofFn (g.packetAt p)

def checkDense (bad : Bool) : Bool :=
  (List.finRange 8).all fun j =>
    represents ((g.run bad).ones.word 0 (col p j)).bits
      (dot (fun _ => 1) (g.target p bad).coeff j)

def checkPack : Bool :=
  (g.params p).check && (g.rows p).all (Packet.check (g.params p)) &&
    g.checkDense p false && g.checkDense p true

/-- None means every pack has been checked. -/
def failure : Option (Fin n) :=
  (List.finRange n).find? fun i => !(g.checkPack i)

theorem accepted (ok : g.failure = none) :
    (g.params p).check = true ∧ (g.rows p).all (Packet.check (g.params p)) = true ∧
    ∀ bad, g.checkDense p bad = true := by
  rw [failure, List.find?_eq_none] at ok
  have h := ok p (List.mem_finRange p)
  simp only [Bool.not_eq_true', Bool.not_eq_false,
    checkPack, Bool.and_eq_true] at h
  exact ⟨h.1.1.1, h.1.1.2, fun bad => by cases bad; exact h.1.2; exact h.2⟩

def witness (ok : g.failure = none) : Witness where
  params := g.params p
  rows := g.rows p
  length := List.length_ofFn
  params_ok := (g.accepted p ok).1
  rows_ok := (g.accepted p ok).2.1

theorem block (ok : g.failure = none) (i : P) :
    (g.witness p ok).block i = g.packetAt p i := by
  simp only [Witness.block, witness, rows, List.getElem_ofFn]

theorem original (ok : g.failure = none) : (g.witness p ok).source = g.source p := by
  have same : (g.witness p ok).source.qweight = (g.source p).qweight := by
    funext k
    simp only [Witness.source, g.block p ok, packetAt]
    split
    · rw [show even (packet k) = k by apply Fin.ext; simp only [even, packet]; omega]
    · rw [show odd (packet k) = k by apply Fin.ext; simp only [odd, packet]; omega]
  change Source.mk (g.witness p ok).source.qweight (g.source p).qzeros
    (g.source p).scales = _
  rw [same]

theorem serialized (ok : g.failure = none) (bad : Bool) :
    (g.witness p ok).recorded bad = g.target p bad := by
  have same : ((g.witness p ok).recorded bad).weights = (g.target p bad).weights := by
    funext j i
    simp only [Witness.recorded, g.block p ok]
    cases bad <;> rfl
  cases bad <;> rw [Witness.recorded] at same ⊢ <;> simp only at same <;> rw [same] <;> rfl

theorem observation (ok : g.failure = none) (bad : Bool) (k : K) (j : J) :
    (g.witness p ok).observed bad k j = g.observed p bad k j := by
  simp only [Witness.observed, g.block p ok]
  split
  · have he : even (packet k) = k := by apply Fin.ext; simp only [even, packet]; omega
    cases bad <;> change g.observed p _ (even (packet k)) j = _ <;> rw [he]
  · have ho : odd (packet k) = k := by apply Fin.ext; simp only [odd, packet]; omega
    cases bad <;> change g.observed p _ (odd (packet k)) j = _ <;> rw [ho]

theorem initializers (ok : g.failure = none) (bad : Bool) :
    g.target p bad = repackWith (order bad) (g.source p) := by
  rw [←g.serialized p ok, ←g.original p ok]
  exact (g.witness p ok).initializers bad

theorem preserves (ok : g.failure = none) (x : K → Int) (j : J) :
    dot x (g.target p false).coeff j = dot x (g.source p).coeff j := by
  rw [←g.serialized p ok, ←g.original p ok]
  exact (g.witness p ok).exact_dot x j

theorem identity (ok : g.failure = none) (k : K) (j : J) :
    represents (g.observed p false k j) (dot (basis k) (g.source p).coeff j) = true := by
  rw [dot_basis, ←g.observation p ok, ←g.original p ok]
  exact (g.witness p ok).exact_output k j

theorem all_ones (ok : g.failure = none) (j : J) :
    represents (g.correct.ones.word 0 (col p j)).bits
      (dot (fun _ => 1) (g.source p).coeff j) = true := by
  rw [←g.preserves p ok]
  exact List.all_eq_true.mp ((g.accepted p ok).2.2 false) j (List.mem_finRange _)

theorem naive_output (ok : g.failure = none) (k : K) (j : J) :
    represents (g.observed p true k j)
      ((g.source p).code k (channel j) * ((g.source p).scales j).units) = true := by
  rw [←g.observation p ok, ←g.original p ok]
  exact (g.witness p ok).naive_output k j

theorem same_bits_iff (ok : g.failure = none) (k : K) (j : J) :
    g.observed p false k j = g.observed p true k j ↔
      (g.source p).code k j = (g.source p).code k (channel j) := by
  rw [←g.observation p ok, ←g.observation p ok, ←g.original p ok]
  exact (g.witness p ok).same_bits_iff k j

def errorCount := ((List.finRange n).map fun i => differences (g.rows i)).sum

theorem errorCount_eq (ok : g.failure = none) :
    g.errorCount = ((List.finRange n).map fun i =>
      ((List.finRange 64).map fun b =>
        ((List.finRange 8).map fun j =>
          (if (g.source i).code (even b) j = (g.source i).code (even b) (channel j)
            then 0 else 1) +
          (if (g.source i).code (odd b) j = (g.source i).code (odd b) (channel j)
            then 0 else 1)).sum).sum).sum := by
  apply congrArg List.sum
  apply List.map_congr_left
  intro i _
  rw [←g.original i ok]
  exact (g.witness i ok).differences_eq

end Group
end SafeTensors.AWQ
