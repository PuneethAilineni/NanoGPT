"""
hellaswag_utils.py

Utilities for evaluating a language model on HellaSwag the "likelihood"
way (this is the approach Andrej Karpathy uses in build-nanogpt / llm.c):

  For each example we have a context and 4 candidate endings. We tokenize
  ctx+ending for all 4 candidates, run the model forward, and compute the
  cross-entropy loss *only over the ending tokens* for each candidate.
  Whichever candidate has the lowest average per-token loss is the model's
  "guess" - there is no sampling/generation involved at all.

  acc       -> picks the candidate with lowest SUM loss over ending tokens
  acc_norm  -> picks the candidate with lowest AVERAGE (length-normalized)
               loss over ending tokens. This is the number people usually
               quote, since it isn't biased toward shorter endings.

Reference numbers (completion-loss style, val split, 10,042 examples),
as reported by Karpathy's build-nanogpt/hellaswag.py:
    gpt2     (124M):  acc=0.2859  acc_norm=0.2955
    gpt2-xl (1558M):  acc=0.3842  acc_norm=0.4893
Random guessing on 4 options gives 0.25.
"""

import os
import json
import torch
import tiktoken
from torch.nn import functional as F

HELLASWAG_URLS = {
    "train": "https://raw.githubusercontent.com/rowanz/hellaswag/master/data/hellaswag_train.jsonl",
    "val": "https://raw.githubusercontent.com/rowanz/hellaswag/master/data/hellaswag_val.jsonl",
    "test": "https://raw.githubusercontent.com/rowanz/hellaswag/master/data/hellaswag_test.jsonl",
}

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hellaswag_data")
_enc = None


def _get_enc():
    # lazy-loaded so importing this module (e.g. from plot_results.py, which
    # only needs the baseline numbers below) never requires network access
    global _enc
    if _enc is None:
        _enc = tiktoken.get_encoding("gpt2")
    return _enc

# Published baselines, completion-loss style (val split, 10042 examples)
GPT2_BASELINES = {
    "gpt2":    {"params": "124M", "acc": 0.2859, "acc_norm": 0.2955},
    "gpt2-xl": {"params": "1558M", "acc": 0.3842, "acc_norm": 0.4893},
}
RANDOM_BASELINE = 0.25


def ensure_downloaded(split: str):
    """Downloads the requested HellaSwag jsonl split if not already cached."""
    assert split in HELLASWAG_URLS
    os.makedirs(DATA_DIR, exist_ok=True)
    dest = os.path.join(DATA_DIR, f"hellaswag_{split}.jsonl")
    if not os.path.exists(dest):
        import requests
        print(f"[hellaswag] downloading {split} split...")
        resp = requests.get(HELLASWAG_URLS[split], timeout=60)
        resp.raise_for_status()
        with open(dest, "wb") as f:
            f.write(resp.content)
    return dest


def iter_examples(split: str, limit: int = None):
    """Yields raw HellaSwag json dicts. `limit` caps the number returned
    (handy for fast periodic eval during training)."""
    path = ensure_downloaded(split)
    with open(path, "r") as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            yield json.loads(line)


def render_example(example):
    """
    Turns one HellaSwag example into batched tensors:
      tokens: (4, N) long tensor - context+ending tokens for each candidate,
              right-padded with zeros to the longest candidate
      mask:   (4, N) long tensor - 1 over the ending tokens only (the region
              we actually score), 0 elsewhere
      label:  int, index (0-3) of the correct ending
    """
    ctx = example["ctx"]
    label = example["label"]
    endings = example["endings"]

    enc = _get_enc()
    ctx_tokens = enc.encode(ctx)
    row_tokens, row_mask = [], []
    for ending in endings:
        # leading space matters for GPT-2's BPE
        end_tokens = enc.encode(" " + ending)
        row_tokens.append(ctx_tokens + end_tokens)
        row_mask.append([0] * len(ctx_tokens) + [1] * len(end_tokens))

    max_len = max(len(r) for r in row_tokens)
    tokens = torch.zeros((4, max_len), dtype=torch.long)
    mask = torch.zeros((4, max_len), dtype=torch.long)
    for i, (t_row, m_row) in enumerate(zip(row_tokens, row_mask)):
        tokens[i, :len(t_row)] = torch.tensor(t_row)
        mask[i, :len(m_row)] = torch.tensor(m_row)

    return tokens, mask, label


def pick_most_likely(tokens, mask, logits):
    """
    Given logits of shape (4, N, vocab) for the 4 candidates, scores each
    candidate by its cross-entropy loss over the masked (ending) region and
    returns (pred, pred_norm) - the argmin index under sum-loss and under
    length-normalized average loss respectively.
    """
    shift_logits = logits[..., :-1, :].contiguous()
    shift_tokens = tokens[..., 1:].contiguous()
    flat_logits = shift_logits.view(-1, shift_logits.size(-1))
    flat_tokens = shift_tokens.view(-1)
    losses = F.cross_entropy(flat_logits, flat_tokens, reduction='none')
    losses = losses.view(tokens.size(0), -1)

    shift_mask = mask[..., 1:].contiguous()
    masked_losses = losses * shift_mask
    sum_loss = masked_losses.sum(dim=1)
    avg_loss = sum_loss / shift_mask.sum(dim=1)

    pred = sum_loss.argmin().item()
    pred_norm = avg_loss.argmin().item()
    return pred, pred_norm, avg_loss