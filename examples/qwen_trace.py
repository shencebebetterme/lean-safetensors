"""Names and bounded formats shared by the decoder and the independent reference."""
import hashlib
import numpy as np

MAX_STEPS = 48
MAX_PROMPTS = 4
MAX_MODES = 5
VOCAB = 152064


# One concrete source projection per deliberately incorrect layer-0 conversion.
FAULTS = {"q_order": "self_attn.q_proj", "k_order": "self_attn.k_proj",
          "v_order": "self_attn.v_proj", "o_order": "self_attn.o_proj",
          "gate_order": "mlp.gate_proj", "up_order": "mlp.up_proj", "down_order": "mlp.down_proj"}
STOP = frozenset({151645, 151643})
DEFAULT_PROMPT = "What is the capital of France?"


def render(prompt):
    """The pinned tokenizer's one-user-turn template with the implicit system message."""
    return ("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant."
            "<|im_end|>\n<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n")


def filename(i, mode):
    if type(i) is not int or not 0 <= i < MAX_PROMPTS or mode not in ("correct", *FAULTS):
        raise ValueError("invalid request or conversion identifier")
    return f"request-{i}-{mode}.safetensors"


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def top(scores):
    """Strict unique winner and one runner-up per row, including any runner-up tie."""
    if scores.ndim != 2 or scores.shape[1] < 2 or not np.isfinite(scores).all():
        raise ValueError("expected finite scores for a vocabulary of at least two tokens")
    rows = np.arange(len(scores))
    ids = np.argmax(scores, axis=1)
    winners = scores[rows, ids]
    others = scores.copy()
    others[rows, ids] = -np.inf
    runners = np.argmax(others, axis=1)
    second = scores[rows, runners]
    if np.any(winners <= second):
        raise ValueError("ambiguous greedy winner")
    return ids, runners, winners.astype(np.float64) - second
