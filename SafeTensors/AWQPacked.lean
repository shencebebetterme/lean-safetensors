import SafeTensors.AWQGeneration

/-!
Kernel replay of complete binary32 vocabulary rows. A positive, finite
winner is required. Raw scores are preserved in base 2^32 (first word
least significant). Blocks avoid elaborating a term per vocabulary entry.

In each word, reserve bit 31 as a guard. Add 2^31 - k to the lower 31 bits.
The guard becomes one exactly when the magnitude bits are at least k. The
sum never reaches 2^32, so a word cannot carry into the next one. We check
finiteness via the infinity threshold and strict maximality via the winning
bit pattern. Magnitudes of negative competitors need only be finite.
-/

namespace SafeTensors.AWQ.Greedy.Packed

abbrev H : Nat := 2^31
abbrev D : Nat := 2^32
abbrev Inf : Nat := 255 * 8388608

/-- Repeat the same 32-bit digit in n consecutive words. -/
def rep (n v : Nat) := ((D ^ n - 1) / (D - 1)) * v

private theorem geom (n : Nat) : 1 + (D-1) * ((D^n - 1) / (D-1)) = D^n := by
  induction n with
  | zero => decide
  | succ n ih => rw [Nat.pow_succ]; unfold D at *; omega

theorem rep_succ (n v : Nat) : rep (n+1) v = v + D * rep n v := by
  have h := geom n
  have eq : (D^(n+1) - 1) / (D-1) = 1 + D * ((D^n - 1) / (D-1)) := by
    rw [Nat.pow_succ]
    unfold D at *
    omega
  rw [rep, eq, Nat.add_mul, Nat.one_mul, Nat.mul_assoc, rep]

theorem rep_mod {v : Nat} (h : v < D) (n : Nat) : rep (n+1) v % D = v := by
  rw [rep_succ]
  unfold D at *
  omega

theorem rep_div {v : Nat} (h : v < D) (n : Nat) : rep (n+1) v / D = rep n v := by
  rw [rep_succ]
  unfold D at *
  omega

def flags (n x k : Nat) := (x &&& rep n (H-1)) + rep n (H-k)

theorem flagStep (n x k : Nat) :
    flags (n+1) x k = D * flags n (x / D) k + (x % H + (H-k)) := by
  have lo : (x &&& rep (n+1) (H-1)) % D = x % H := by
    rw [Nat.and_mod_two_pow, rep_mod (by decide), Nat.and_two_pow_sub_one_eq_mod]
    unfold H
    omega
  have hi : (x &&& rep (n+1) (H-1)) / D = x/D &&& rep n (H-1) := by
    rw [Nat.and_div_two_pow, rep_div (by decide)]
  unfold flags
  rw [rep_succ n (H-k)]
  unfold D at *
  omega

theorem flags_div (n x k : Nat) : flags (n+1) x k / D = flags n (x / D) k := by
  rw [flagStep]
  unfold H D
  omega

theorem flags_bit (n x k : Nat) : (flags (n+1) x k).testBit 31 = decide (k ≤ H ∧ k ≤ x % H) := by
  rw [Nat.testBit_eq_decide_div_mod_eq, flagStep]
  apply Bool.eq_iff_iff.mpr
  simp only [decide_eq_true_eq]
  unfold D H
  omega

/-- No infinity guard, and every guard set at k belongs to a negative input. -/
def Within (n x k : Nat) : Prop :=
    (flags n x Inf &&& rep n H) = 0 ∧
    (flags n x k &&& rep n H &&& x) = (flags n x k &&& rep n H)

theorem Within.tail {n x k : Nat} (h : Within (n+1) x k) : Within n (x/D) k := by
  obtain ⟨a,b⟩ := h
  have ha := congrArg (fun v : Nat => v / D) a
  have hb := congrArg (fun v : Nat => v / D) b
  simp only [Nat.and_div_two_pow, flags_div, rep_div (by decide : H < D)] at ha hb
  exact ⟨ha,hb⟩

theorem Within.head {n x k : Nat} (h : Within (n+1) x k) (hK : k < H) :
    x % H < Inf ∧ (x % D < H → x % H < k) := by
  obtain ⟨a,b⟩ := h
  have mask : (rep (n+1) H).testBit 31 = true := by
    rw [Nat.testBit_eq_decide_div_mod_eq, rep_succ]
    unfold D H
    apply decide_eq_true
    omega
  have ha := congrArg (fun m : Nat => m.testBit 31) a
  have hb := congrArg (fun m : Nat => m.testBit 31) b
  simp only [Nat.testBit_and, flags_bit, mask, Bool.and_true, Nat.zero_testBit] at ha hb
  unfold H D Inf at *
  constructor
  · simp at ha
    omega
  · intro pos
    by_cases bad : x % 2 ^ 31 < k
    · exact bad
    rw [Nat.testBit_eq_decide_div_mod_eq] at hb
    rw [decide_eq_true (by omega : k ≤ 2 ^ 31 ∧ k ≤ x % 2 ^ 31)] at hb
    simp at hb
    omega

theorem magnitude_mono {a b : Nat} (ha : a < b) (hb : b < H) :
    magnitude32 a < magnitude32 b := by
  unfold magnitude32
  rw [Nat.mod_eq_of_lt hb, Nat.mod_eq_of_lt (Nat.lt_trans ha hb)]
  dsimp only
  split <;> split
  · exact ha
  · have pos : 0 < 2 ^ (b / 8388608 - 1) := Nat.pow_pos (by decide)
    exact Nat.lt_of_lt_of_le (by omega) (Nat.le_mul_of_pos_right _ pos)
  · omega
  · by_cases eq : a / 8388608 = b / 8388608
    · rw [eq]
      exact Nat.mul_lt_mul_of_pos_right (by omega) (Nat.pow_pos (by decide))
    · have shift : a / 8388608 - 1 + 1 ≤ b / 8388608 - 1 := by omega
      have mul : 0 < 2 ^ (a / 8388608 - 1) := Nat.pow_pos (by decide)
      have lo := Nat.mul_lt_mul_of_pos_right
        (show 8388608 + a % 8388608 < 8388608 * 2 by omega) mul
      rw [Nat.mul_assoc, ← Nat.pow_succ'] at lo
      exact Nat.lt_of_lt_of_le lo
        (Nat.mul_le_mul (by omega) (Nat.pow_le_pow_right (by decide) shift))

theorem positive {k : Nat} (pos : 0 < k) (lt : k < H) : 0 < units32 k := by
  have h := magnitude_mono pos lt
  have h0 : magnitude32 0 = 0 := rfl
  rw [h0] at h
  unfold units32
  rw [ite_eq_left lt]
  omega

def word (x i : Nat) := x / D^i % D

theorem Within.word_lt {n x k : Nat} (ok : Within n x k) (lo : 0 < k) (hi : k < H)
    (i : Nat) (lt : i < n) :
    finite32 (word x i) = true ∧ units32 (word x i) < units32 k := by
  induction i generalizing n x with
  | zero =>
    cases n with
    | zero => omega
    | succ n =>
      obtain ⟨fin,cond⟩ := ok.head hi
      simp only [word, Nat.pow_zero, Nat.div_one]
      constructor
      · apply decide_eq_true
        unfold D
        unfold H Inf at fin
        omega
      · by_cases pos : x % D < H
        · have h := cond pos
          have hw : x % D = x % H := by unfold H D at *; omega
          rw [← hw] at h
          unfold units32
          rw [ite_eq_left pos, ite_eq_left hi]
          exact Int.ofNat_lt.mpr (magnitude_mono h hi)
        · have h := positive lo hi
          rw [units32, ite_eq_right pos]
          omega
  | succ i ih =>
    cases n with
    | zero => omega
    | succ n =>
      have idx : word x (i+1) = word (x/D) i := by rw [word, word, Nat.pow_succ', Nat.div_div_eq_div_mul]
      rw [idx]
      exact ih ok.tail (by omega)


structure Block where
  count : Nat
  bits : Nat

def Block.words (b : Block) := List.ofFn fun i : Fin b.count => word b.bits i.val

def Block.check (k : Nat) (b : Block) : Bool :=
  decide (b.bits < D^b.count ∧
      (flags b.count b.bits Inf &&& rep b.count H) = 0 ∧
      (flags b.count b.bits k &&& rep b.count H &&& b.bits) = (flags b.count b.bits k &&& rep b.count H))

def size (bs : List Block) := (bs.map Block.count).sum

def words (bs : List Block) := bs.flatMap Block.words

theorem words_length (bs : List Block) : (words bs).length = size bs := by
  induction bs with
  | nil => rfl
  | cons b bs ih => simp [words, size, Block.words] at *

theorem member_lt {k : Nat} (lo : 0 < k) (hi : k < H) {bs : List Block}
    (ok : bs.all (Block.check k) = true) (v : Nat) (mem : v ∈ words bs) :
    finite32 v = true ∧ units32 v < units32 k := by
  obtain ⟨b,inn,inb⟩ := List.mem_flatMap.mp mem
  obtain ⟨i,rfl⟩ := List.mem_ofFn.mp inb
  have within : Within b.count b.bits k :=
    (of_decide_eq_true (List.all_eq_true.mp ok b inn)).2
  exact within.word_lt lo hi _ i.isLt

/-- Split the original row around its proposed winner, retaining every bit. -/
structure Scores where
  before : List Block
  best : Nat
  after : List Block

namespace Scores
variable (r : Scores)

def check (n i : Nat) : Bool :=
  decide (0 < r.best ∧ r.best < Inf ∧ size r.before = i ∧ size r.after + i + 1 = n) &&
    r.before.all (Block.check r.best) && r.after.all (Block.check r.best)

def data := words r.before ++ r.best :: words r.after
def bits (i : Nat) := (r.data[i]?).getD 0

/-- Acceptance certifies the complete unpacked row, including both signs of zero. -/
theorem checked {n : Nat} (w : Fin n) (ok : r.check n w.val = true) :
    r.data.length = n ∧ r.bits w.val = r.best ∧
    (∀ i : Fin n, finite32 (r.bits i.val) = true) ∧
    Winner (fun i => units32 (r.bits i.val)) w := by
  simp only [check, Bool.and_eq_true, decide_eq_true_eq] at ok
  obtain ⟨⟨⟨pos, lt, left, right⟩, goodL⟩, goodR⟩ := ok
  have h : r.best < H := by unfold Inf at lt; unfold H; omega
  have len : r.data.length = n := by
    simp only [data, List.length_append, List.length_cons, words_length]
    omega
  have loc : (words r.before).length = w.val := by rw [words_length, left]
  have top : r.bits w.val = r.best := by
    simp [bits, data, loc]
  have others : ∀ i : Fin n, i ≠ w →
      finite32 (r.bits i.val) = true ∧ units32 (r.bits i.val) < units32 r.best := by
    intro i ne
    have ne' : i.val ≠ w.val := fun eq => ne (Fin.ext eq)
    have valid : i.val < r.data.length := by rw [len]; exact i.isLt
    have test : r.data[i.val]? = some (r.bits i.val) := by
      simp [bits, List.getElem?_eq_getElem valid]
    unfold data at test
    by_cases below : i.val < (words r.before).length
    · rw [List.getElem?_append_left below] at test
      exact member_lt pos h goodL _ (List.mem_of_getElem? test)
    · rw [List.getElem?_append_right (Nat.le_of_not_lt below)] at test
      have shift : i.val - (words r.before).length = (i.val - w.val - 1) + 1 := by omega
      rw [shift, List.getElem?_cons_succ] at test
      exact member_lt pos h goodR _ (List.mem_of_getElem? test)
  refine ⟨len,top,?_,?_⟩
  · intro i
    by_cases eq : i = w
    · rw [eq, top]
      apply decide_eq_true
      unfold Inf at lt
      omega
    · exact (others i eq).1
  · intro i ne
    change units32 (r.bits i.val) < units32 (r.bits w.val)
    rw [top]
    exact (others i ne).2

end Scores


structure Step where
  token : Nat
  runtime : Scores
  reference : Scores

namespace Step
variable (s : Step)

def check (n : Nat) : Bool :=
  decide (s.token < n) && s.runtime.check n s.token && s.reference.check n s.token

def Strict (n : Nat) : Prop :=
  ∃ w : Fin n, w.val = s.token ∧
    ∀ r ∈ [s.runtime, s.reference], r.data.length = n ∧ r.bits w.val = r.best ∧
      (∀ i : Fin n, finite32 (r.bits i.val) = true) ∧
      Winner (fun i => units32 (r.bits i.val)) w

theorem strict {n : Nat} (ok : s.check n = true) : s.Strict n := by
  simp only [check, Bool.and_eq_true, decide_eq_true_eq] at ok
  let w : Fin n := ⟨s.token, ok.1.1⟩
  refine ⟨w, rfl, ?_⟩
  intro r hr
  simp at hr
  rcases hr with rfl | rfl
  · exact s.runtime.checked w ok.1.2
  · exact s.reference.checked w ok.2

theorem reversed (t : Step) {n : Nat} (a : s.check n = true) (b : t.check n = true)
    (diff : s.token ≠ t.token) :
    (∀ r ∈ [s.runtime, s.reference], units32 (r.bits t.token) < units32 (r.bits s.token)) ∧
    (∀ r ∈ [t.runtime, t.reference], units32 (r.bits s.token) < units32 (r.bits t.token)) := by
  obtain ⟨i, hi, si⟩ := s.strict a
  obtain ⟨j, hj, tj⟩ := t.strict b
  have ne : i ≠ j := by rintro rfl; exact diff (hi.symm.trans hj)
  rw [← hi, ← hj]
  exact ⟨fun r hr => (si r hr).2.2.2 j (Ne.symm ne), fun r hr => (tj r hr).2.2.2 i ne⟩

end Step

/-- A complete or length-capped generated answer. -/
structure Run where
  rows : List Step

namespace Run
variable (r : Run)

def tokens := r.rows.map Step.token

def check (n : Nat) (complete : Bool) : Bool :=
  r.rows.all (Step.check · n) &&
  (r.tokens.dropLast.all fun i => !stop i) &&
  decide (r.tokens.getLast?.map stop = some complete)

theorem checked {n : Nat} {complete : Bool} (ok : r.check n complete = true) :
    (∀ s ∈ r.rows, s.Strict n) ∧
    (∀ i ∈ r.tokens.dropLast, stop i = false) ∧ r.tokens.getLast?.map stop = some complete := by
  simp only [check, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at ok
  exact ⟨fun s hs => s.strict (ok.1.1 s hs), by simpa using ok.1.2, ok.2⟩

/-- The only model assumption relates the function to the captured rows
on already generated prefixes. The kernel checks every vocabulary word. -/
def Matches {n : Nat} (reference : Bool) (prompt : List Nat)
    (model : List Nat → Fin n → Int) : Prop :=
  ∀ k s, r.rows[k]? = some s → ∀ j : Fin n,
    model (prompt ++ r.tokens.take k) j =
      units32 ((if reference then s.reference else s.runtime).bits j.val)

def Path {n : Nat} (prompt : List Nat) (model : List Nat → Fin n → Int) : Prop :=
  ∀ k token, r.tokens[k]? = some token → ∃ w : Fin n, w.val = token ∧
    Winner (model (prompt ++ r.tokens.take k)) w

theorem path {n : Nat} {complete reference : Bool} (ok : r.check n complete = true)
    {prompt : List Nat} {model : List Nat → Fin n → Int}
    (scores : r.Matches reference prompt model) : r.Path prompt model := by
  intro k token atK
  rw [tokens, List.getElem?_map] at atK
  cases step : r.rows[k]? with
  | none => simp [step] at atK
  | some s =>
    simp [step] at atK
    obtain ⟨w, hw, all⟩ := (r.checked ok).1 s (List.mem_of_getElem? step)
    refine ⟨w, hw.trans atK, ?_⟩
    intro j ne
    rw [scores k s step, scores k s step]
    exact (all _ (by split <;> simp)).2.2.2 j ne

end Run
end SafeTensors.AWQ.Greedy.Packed
