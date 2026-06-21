"""
eval_hellaswag.py

Standalone, full (10,042-example) HellaSwag evaluation for a checkpoint
produced by train.py. This is the "completion-loss" style eval, not
generation:

  For each example, encode ctx+ending for all 4 candidates, run the model,
  take the cross-entropy loss over the ending tokens only, and predict the
  candidate with the lowest (length-normalized) loss.

acc       = accuracy using raw summed loss over the ending tokens
acc_norm  = accuracy using average (length-normalized) loss - this is the
            number you want to compare against published baselines

Usage:
    python eval_hellaswag.py
    python eval_hellaswag.py --checkpoint checkpoint.pt --limit 2000
    python eval_hellaswag.py --compare_hf gpt2        # also scores real GPT-2 (124M) for a live comparison point (needs internet + `transformers`)

Results are appended to log.txt as:
    final hella_acc <value>
    final hella_acc_norm <value>
so plot_results.py can mark your final score against the baselines.
"""

import argparse
import torch

from model import GPT, GPTConfig
import hellaswagUtils as hs


def strip_compiled_prefix(state_dict):
    """If the checkpoint was saved from a torch.compile()-wrapped model,
    every key is prefixed with '_orig_mod.' (that's the attribute name
    torch.compile's OptimizedModule wrapper stores the real module under).
    Strip it so the state dict matches a plain GPT module. No-op if the
    prefix isn't present."""
    if any(k.startswith("_orig_mod.") for k in state_dict.keys()):
        state_dict = {k[len("_orig_mod."):]: v for k, v in state_dict.items()}
    return state_dict


@torch.no_grad()
def evaluate_model(model, device, limit=None, label="model"):
    model.eval()
    model.to(device)
    num_correct, num_correct_norm, num_total = 0, 0, 0
    for example in hs.iter_examples("val", limit=limit):
        tokens, mask, true_label = hs.render_example(example)
        tokens, mask = tokens.to(device), mask.to(device)
        logits, _ = model(tokens)
        pred, pred_norm, _ = hs.pick_most_likely(tokens, mask, logits)
        num_total += 1
        num_correct += int(pred == true_label)
        num_correct_norm += int(pred_norm == true_label)
        if num_total % 1000 == 0:
            print(f"[{label}] {num_total}/{limit or 10042}  "
                  f"acc={num_correct/num_total:.4f}  acc_norm={num_correct_norm/num_total:.4f}")
    acc = num_correct / num_total
    acc_norm = num_correct_norm / num_total
    print(f"[{label}] FINAL  n={num_total}  acc={acc:.4f}  acc_norm={acc_norm:.4f}")
    return acc, acc_norm, num_total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="checkpoint.pt")
    parser.add_argument("--device", type=str, default="cpu",
                         help="'cpu', 'cuda', or 'xla' depending on what's available where you run this")
    parser.add_argument("--limit", type=int, default=None,
                         help="cap number of examples (default: all 10042)")
    parser.add_argument("--compare_hf", type=str, default=None,
                         help="optionally also evaluate a real HF GPT-2 checkpoint, e.g. gpt2 or gpt2-xl, for a live side-by-side number")
    args = parser.parse_args()

    device = args.device

    print(f"Loading your checkpoint from {args.checkpoint} ...")
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model = GPT(GPTConfig(vocab_size=50304))
    state_dict = strip_compiled_prefix(ckpt['model'])
    model.load_state_dict(state_dict)
    step = ckpt.get('step', '?')
    print(f"Checkpoint is from training step {step}")

    acc, acc_norm, n = evaluate_model(model, device, limit=args.limit, label="your_model")

    with open("log.txt", "a") as f:
        f.write(f"final hella_acc {acc:.4f}\n")
        f.write(f"final hella_acc_norm {acc_norm:.4f}\n")

    print("\n--- Published baselines (completion-loss style, full val split) ---")
    for name, b in hs.GPT2_BASELINES.items():
        print(f"{name:>8} ({b['params']:>5}): acc={b['acc']:.4f}  acc_norm={b['acc_norm']:.4f}")
    print(f"{'random':>8} {'':>7}: acc_norm={hs.RANDOM_BASELINE:.4f}")

    print(f"\nYour model (step {step}, n={n}): acc={acc:.4f}  acc_norm={acc_norm:.4f}")
    if acc_norm <= hs.RANDOM_BASELINE + 0.01:
        print("-> This is at/near random chance (0.25). Expected for a model trained "
              "briefly on Shakespeare text only - HellaSwag needs broad world/commonsense "
              "knowledge that a small char-level Shakespeare run won't have learned.")

    if args.compare_hf:
        print(f"\nAlso evaluating real HF checkpoint: {args.compare_hf} (needs internet + `transformers`)...")
        hf_model = GPT.from_pretrained(args.compare_hf)
        evaluate_model(hf_model, device, limit=args.limit, label=args.compare_hf)


if __name__ == "__main__":
    main()