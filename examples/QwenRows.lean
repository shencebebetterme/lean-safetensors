import Checkpoint

/-!
Specialize the row planner to the pinned Qwen2.5-7B-Instruct headers.
Checkpoint.lean is emitted from the four decoded headers and their index.
Indices start at zero. A byte range includes both endpoints.
-/

open SafeTensors
namespace CertifiedCheckpoint

def embedding : Tensor := ⟨"model.embed_tokens.weight", .BF16, [152064,3584], 0, 1089994752⟩

theorem present : embedding ∈ shard1.file.tensors := by
  exact .head _

def span (i : Nat) : BitSpan := ⟨i * 57344, (i+1)*57344⟩

theorem selected (i : Fin 152064) :
    embedding.selectRows i.val 1 = .ok (span i.val) := by
  have h : i.val + 1 ≤ 152064 := i.isLt
  simp [embedding, span, Tensor.selectRows, h, Tensor.byteCount]

theorem request (i : Fin 152064) :
    (span i.val).httpRange? (embedding.fileOffsets shard1.file.headerBytes).1 =
      some (9376 + 7168*i.val, 16543 + 7168*i.val) := by
  change (span i.val).httpRange? 9376 = _
  unfold span BitSpan.httpRange?
  simp only
  split <;> simp <;> omega

theorem owns (i : Fin 152064) :
    ("model.embed_tokens.weight", "model-00001-of-00004.safetensors") ∈ manifest.weights ∧
    ∀ pos, 9376 + 7168*i.val ≤ pos → pos ≤ 16543 + 7168*i.val →
      shard1.file.owner? pos = some embedding :=
  Shards.row_owners checked (show shard1 ∈ shards from .head _) present (selected i) (request i)

theorem minimal (i : Fin 152064) (a b : Nat) :
    (∀ k, embedding.InRows i.val 1 k → a ≤ 9376 + k / 8 ∧ 9376 + k / 8 ≤ b) ↔
      a ≤ 9376 + 7168*i.val ∧ 16543 + 7168*i.val ≤ b :=
  (Inspection.row_range present (selected i) (request i)).2.2.2.2 a b

theorem row42 :
    (span 42).httpRange? (embedding.fileOffsets shard1.file.headerBytes).1 =
      some (310432, 317599) := request 42

#print axioms checked
#print axioms owns
#print axioms minimal
end CertifiedCheckpoint
