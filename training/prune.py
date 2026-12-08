"""
Structured pruning for the NNUE trained by Training_NN.py.

Removes whole hidden neurons from fc1/fc2/fc3 (and their BatchNorm entries and
the matching input columns of the next layer), so the matrices really get
smaller and nnue.hpp really gets faster. No sparse kernels needed.

Pipeline:
    Training_NN.py      -> weights.pth          (full 512/256/128 model)
    prune.py            -> weights_pruned.pth   (smaller model, fine-tuned)
    convert_pth_to_bin.py weights_pruned.pth
                        -> nnue_weights.bin + nnue_dims.hpp
    recompile engine    (nnue.hpp picks the new sizes up from nnue_dims.hpp)

How a neuron is scored
----------------------
For a hidden neuron i with post-ReLU activation a_i, the next layer receives
W_next[:, i] * a_i. If we delete the neuron but add its MEAN contribution
W_next[:, i] * mean(a_i) into the next layer's bias, the only error left is
W_next[:, i] * (a_i - mean(a_i)), whose size is about

    score_i = std(a_i) * ||W_next[:, i]||

So neurons that are dead (always 0) or nearly constant cost nothing to remove,
even if their weights are large. Those go first. Dead neurons are removed
exactly (zero error).

Pruning is done gradually (STEPS rounds), with a short fine-tune after each
round so the remaining neurons can compensate.
"""

import argparse
import copy
import math
import os
import time

import torch
import torch.nn as nn

# ---------------------------------------------------------------- settings --

# Paths match the PRUNED/data folder layout (run this script from PRUNED/data).
IN_WEIGHTS = "NN weights/weights.pth"
OUT_WEIGHTS = "NN weights/weights_pruned.pth"
DATA_DIR = "Partially processed"

# Final hidden sizes. The engine's per-eval cost is dominated by fc2
# (H1 * H2 multiply-adds), and every move updates 2 accumulators of size H1,
# so H1 and H2 are the ones that matter most for speed.
TARGET_H1 = 256
TARGET_H2 = 128
TARGET_H3 = 64

# Safety stop: if a pruning step (after fine-tuning) makes the validation error
# more than this fraction worse than the unpruned model, that step is undone and
# pruning stops there. You get the smallest network that stays within budget.
#
# The error checked is the SQUASHED one -- evals converted to win probability,
# the same space the training loss works in. Raw cp RMSE is also printed, but
# it is dominated by lopsided positions (+800 vs +1000) that don't change any
# decision in a game, so it's a poor guide to playing strength.
MAX_REL_INCREASE = 0.03   # 3%

STEPS = 4                 # prune gradually: sizes shrink geometrically over this many rounds
FT_EPOCHS = 2             # fine-tune epochs after each round (final round gets FINAL_FT_EPOCHS)
FINAL_FT_EPOCHS = 4
FT_BATCHES_PER_EPOCH = None   # e.g. 2000 to cap epoch length on a slow CPU; None = full epoch
FT_LR = 3e-4              # 10x below training LR: higher knocked a trained net out of its minimum
WEIGHT_DECAY = 1e-2
DROPOUT_P = 0.2           # same as Training_NN.py
BATCH_SIZE = 4096
CALIB_SAMPLES = 200_000   # positions used to measure activation statistics
SQUASH_K = 400.0
# Knowledge distillation: during fine-tuning the pruned net also learns to copy
# the ORIGINAL (unpruned) net's outputs. 0 = targets only, 1 = teacher only.
DISTILL_ALPHA = 0.5

# ------------------------------------------------------- command line --
# Every setting above can be overridden from the command line, e.g.
#   python3 prune.py 512 32 32                 # prune to 512/32/32
#   python3 prune.py 512 256 128 --steps 1     # no pruning: fine-tune only (control)
#   python3 prune.py 512 32 32 --no-budget     # never stop early
# Output goes to "NN weights/weights_<h1>_<h2>_<h3>.pth" unless --out is given.
_ap = argparse.ArgumentParser(description="Structured pruning for the NNUE")
_ap.add_argument("dims", nargs="*", type=int, metavar="H",
                 help="target hidden sizes H1 H2 H3 (default: %d %d %d)" % (TARGET_H1, TARGET_H2, TARGET_H3))
_ap.add_argument("--steps", type=int, default=STEPS, help="pruning rounds (default %(default)s)")
_ap.add_argument("--ft-epochs", type=int, default=FT_EPOCHS, help="fine-tune epochs per round (default %(default)s)")
_ap.add_argument("--final-ft-epochs", type=int, default=FINAL_FT_EPOCHS,
                 help="fine-tune epochs after the last round (default %(default)s)")
_ap.add_argument("--budget", type=float, default=MAX_REL_INCREASE,
                 help="max relative increase in squashed error, e.g. 0.03 = 3%% (default %(default)s)")
_ap.add_argument("--no-budget", action="store_true", help="never undo a step, prune all the way")
_ap.add_argument("--lr", type=float, default=FT_LR, help="fine-tune peak learning rate (default %(default)s)")
_ap.add_argument("--max-batches", type=int, default=FT_BATCHES_PER_EPOCH, help="cap batches per fine-tune epoch")
_ap.add_argument("--in", dest="inp", default=IN_WEIGHTS, help="input weights (default %(default)s)")
_ap.add_argument("--out", default=None, help="output weights path")
_args = _ap.parse_args()

if _args.dims:
    if len(_args.dims) != 3:
        _ap.error("give exactly three sizes: H1 H2 H3")
    TARGET_H1, TARGET_H2, TARGET_H3 = _args.dims
STEPS = _args.steps
FT_EPOCHS = _args.ft_epochs
FINAL_FT_EPOCHS = _args.final_ft_epochs
MAX_REL_INCREASE = float("inf") if _args.no_budget else _args.budget
FT_BATCHES_PER_EPOCH = _args.max_batches
FT_LR = _args.lr
IN_WEIGHTS = _args.inp
OUT_WEIGHTS = _args.out or os.path.join(os.path.dirname(IN_WEIGHTS),
                                        f"weights_{TARGET_H1}_{TARGET_H2}_{TARGET_H3}.pth")

# Uses the GPU automatically when there is one (e.g. Colab), CPU otherwise.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(os.cpu_count())

# ------------------------------------------------- data (same as training) --

piece_indices = torch.load(os.path.join(DATA_DIR, "piece_indices.pt"))
castle = torch.load(os.path.join(DATA_DIR, "castle.pt"))
ep = torch.load(os.path.join(DATA_DIR, "ep.pt"))
targets = torch.load(os.path.join(DATA_DIR, "targets.pt"))

N = piece_indices.size(0)
train_size = int(0.9 * N)
# Same seed as Training_NN.py, so validation here is the same held-out set.
split_perm = torch.randperm(N, generator=torch.Generator().manual_seed(42))
train_idx = split_perm[:train_size]
val_idx = split_perm[train_size:]


def iterate_batches(indices, batch_size, shuffle, drop_last, max_batches=None):
    if shuffle:
        indices = indices[torch.randperm(indices.size(0))]
    n = indices.size(0)
    n_batches = n // batch_size if drop_last else -(-n // batch_size)
    if max_batches is not None:
        n_batches = min(n_batches, max_batches)
    for i in range(n_batches):
        b = indices[i * batch_size:(i + 1) * batch_size]
        # Data stays in RAM; only each batch goes to the GPU.
        yield (piece_indices[b].to(DEVICE), castle[b].to(DEVICE),
               ep[b].to(DEVICE), targets[b].to(DEVICE))


def make_features(pieces, castle_b, ep_b):
    x = torch.zeros(pieces.size(0), 781, device=pieces.device)
    x.scatter_(1, pieces, 1.0)
    x[:, 769:773] = castle_b.float()
    x[:, 773:781] = ep_b.float()
    return x


# ------------------------------------------------------------------ model --

class NNUE(nn.Module):
    """Same as Training_NN.py's NNUE, but with configurable hidden sizes."""

    def __init__(self, h1=512, h2=256, h3=128):
        super().__init__()
        self.fc1 = nn.Linear(781, h1, bias=False)
        self.fc2 = nn.Linear(h1, h2, bias=False)
        self.fc3 = nn.Linear(h2, h3, bias=False)
        self.fc4 = nn.Linear(h3, 1)
        self.bn1 = nn.BatchNorm1d(h1)
        self.bn2 = nn.BatchNorm1d(h2)
        self.bn3 = nn.BatchNorm1d(h3)
        self.relu = nn.ReLU()
        self.dropout1 = nn.Dropout(DROPOUT_P)
        self.dropout2 = nn.Dropout(DROPOUT_P)
        # Output multiplier (Training_NN.py now trains with 400; old weights = 1).
        self.register_buffer("out_scale", torch.tensor(1.0))

    def hidden(self, x):
        """Post-ReLU activations of all three hidden layers (eval-mode use)."""
        a1 = self.relu(self.bn1(self.fc1(x)))
        a2 = self.relu(self.bn2(self.fc2(a1)))
        a3 = self.relu(self.bn3(self.fc3(a2)))
        return a1, a2, a3

    def forward(self, x):
        x = self.dropout1(self.relu(self.bn1(self.fc1(x))))
        x = self.dropout2(self.relu(self.bn2(self.fc2(x))))
        x = self.relu(self.bn3(self.fc3(x)))
        return self.fc4(x).squeeze(1) * self.out_scale

    def dims(self):
        return self.fc1.out_features, self.fc2.out_features, self.fc3.out_features


def load_model(path):
    state = torch.load(path, map_location="cpu")
    h1 = state["fc1.weight"].shape[0]
    h2 = state["fc2.weight"].shape[0]
    h3 = state["fc3.weight"].shape[0]
    m = NNUE(h1, h2, h3)
    state.setdefault("out_scale", torch.tensor(1.0))   # weights from before the rescale
    m.load_state_dict(state)
    return m.to(DEVICE)


def save_cpu(model, path):
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, path)


def squashed_mse(pred, target):
    return nn.functional.mse_loss(torch.sigmoid(pred / SQUASH_K), torch.sigmoid(target / SQUASH_K))


def val_metrics(model):
    """
    Returns (raw_rmse_cp, squashed_rmse_pct):
      raw_rmse_cp       -- RMSE in centipawns, as Training_NN.py reports it
      squashed_rmse_pct -- RMSE in win-probability space, in percentage points
                           (sigmoid(cp/400), the space the loss trains in)
    """
    model.eval()
    tot, tot_sq, cnt = 0.0, 0.0, 0
    with torch.no_grad():
        for p, c, e, t in iterate_batches(val_idx, BATCH_SIZE, False, False):
            pred = model(make_features(p, c, e))
            tot += nn.functional.mse_loss(pred, t, reduction="sum").item()
            tot_sq += nn.functional.mse_loss(torch.sigmoid(pred / SQUASH_K),
                                             torch.sigmoid(t / SQUASH_K), reduction="sum").item()
            cnt += t.size(0)
    return (tot / cnt) ** 0.5, 100.0 * (tot_sq / cnt) ** 0.5


def fmt(m):
    return f"raw RMSE={m[0]:.3f} cp, squashed RMSE={m[1]:.3f} pts"


# ------------------------------------------------------------ statistics --

calib_idx = train_idx[torch.randperm(train_idx.size(0), generator=torch.Generator().manual_seed(7))[:CALIB_SAMPLES]]


def activation_stats(model, layer):
    """Mean and std of post-ReLU activations of hidden layer `layer` (1..3)."""
    model.eval()
    s = s2 = None
    n = 0
    with torch.no_grad():
        for p, c, e, _ in iterate_batches(calib_idx, BATCH_SIZE, False, False):
            a = model.hidden(make_features(p, c, e))[layer - 1].double()
            if s is None:
                s = torch.zeros(a.size(1), dtype=torch.float64, device=a.device)
                s2 = torch.zeros_like(s)
            s += a.sum(0)
            s2 += (a * a).sum(0)
            n += a.size(0)
    mean = s / n
    var = (s2 / n - mean * mean).clamp_min(0.0)
    return mean.float(), var.sqrt().float()


# --------------------------------------------------------------- surgery --

def prune_layer(model, layer, keep_n):
    """
    Keep the `keep_n` most important neurons of hidden layer `layer` (1..3).
    Removed neurons' mean output is folded into the next layer so the
    network's output barely moves. Returns (n_dead_removed, n_removed).
    """
    fc = getattr(model, f"fc{layer}")
    bn = getattr(model, f"bn{layer}")
    nxt = getattr(model, f"fc{layer + 1}")

    cur = fc.out_features
    if keep_n >= cur:
        return 0, 0

    mean, std = activation_stats(model, layer)
    w_next = nxt.weight.data                      # (out_next, cur)
    score = std * w_next.norm(dim=0)

    order = torch.argsort(score, descending=True)
    keep = torch.sort(order[:keep_n]).values
    drop = torch.sort(order[keep_n:]).values
    n_dead = int((std[drop] == 0).sum())

    # Mean contribution of the dropped neurons to the next layer's pre-activation.
    delta = w_next[:, drop] @ mean[drop]

    # Shrink this layer's outputs.
    fc.weight = nn.Parameter(fc.weight.data[keep].clone())
    fc.out_features = keep_n
    new_bn = nn.BatchNorm1d(keep_n).to(DEVICE)
    new_bn.weight.data = bn.weight.data[keep].clone()
    new_bn.bias.data = bn.bias.data[keep].clone()
    new_bn.running_mean = bn.running_mean[keep].clone()
    new_bn.running_var = bn.running_var[keep].clone()
    new_bn.num_batches_tracked = bn.num_batches_tracked.clone()
    setattr(model, f"bn{layer}", new_bn)

    # Shrink the next layer's inputs and compensate with the removed means.
    nxt.weight = nn.Parameter(w_next[:, keep].clone())
    nxt.in_features = keep_n
    if layer + 1 == 4:
        nxt.bias.data += delta                    # output head has a real bias
    else:
        # fc2/fc3 have no bias; their BatchNorm subtracts running_mean, so
        # lowering running_mean by delta has exactly the same effect.
        getattr(model, f"bn{layer + 1}").running_mean -= delta

    return n_dead, cur - keep_n


# ------------------------------------------------------------- fine-tune --

def fine_tune(model, epochs, teacher=None):
    opt = torch.optim.AdamW(model.parameters(), lr=FT_LR, weight_decay=WEIGHT_DECAY)
    best = (val_metrics(model), copy.deepcopy(model.state_dict()))
    for ep_i in range(epochs):
        # cosine decay within each fine-tune so the last batches settle down
        n_batches = train_idx.size(0) // BATCH_SIZE
        if FT_BATCHES_PER_EPOCH is not None:
            n_batches = min(n_batches, FT_BATCHES_PER_EPOCH)
        model.train()
        t0 = time.time()
        for bi, (p, c, e, t) in enumerate(iterate_batches(train_idx, BATCH_SIZE, True, True, n_batches)):
            for g in opt.param_groups:
                g["lr"] = FT_LR * 0.5 * (1 + math.cos(math.pi * bi / n_batches))
            opt.zero_grad(set_to_none=True)
            x = make_features(p, c, e)
            pred = model(x)
            loss = squashed_mse(pred, t)
            if teacher is not None and DISTILL_ALPHA > 0:
                with torch.no_grad():
                    t_pred = teacher(x)          # teacher stays in eval mode
                loss = (1 - DISTILL_ALPHA) * loss + DISTILL_ALPHA * squashed_mse(pred, t_pred)
            loss.backward()
            opt.step()
        v = val_metrics(model)
        print(f"    fine-tune epoch {ep_i + 1}/{epochs}: {fmt(v)}  ({time.time() - t0:.0f}s)")
        if v[1] < best[0][1]:
            best = (v, copy.deepcopy(model.state_dict()))
    model.load_state_dict(best[1])
    return best[0]


# ------------------------------------------------------------------ main --

def eval_cost(h1, h2, h3):
    """Rough multiply-adds per evaluate() + per move update in nnue.hpp."""
    per_eval = h1 * h2 + h2 * h3 + h3
    per_move = 2 * 3 * h1      # ~3 feature changes on avg, 2 accumulators
    return per_eval, per_move


def main():
    model = load_model(IN_WEIGHTS)
    teacher = load_model(IN_WEIGHTS).eval()
    for prm in teacher.parameters():
        prm.requires_grad_(False)
    h = model.dims()
    print(f"Device: {DEVICE}   fine-tune LR: {FT_LR}   output scale: {model.out_scale.item():g}")
    base = val_metrics(model)
    print(f"Loaded {IN_WEIGHTS}: dims {h}, {fmt(base)}")

    # Report dead neurons up front -- these are free to remove.
    for L in (1, 2, 3):
        _, std = activation_stats(model, L)
        print(f"  layer {L}: {int((std == 0).sum())}/{std.numel()} neurons never fire on the calibration set")

    targets_ = (TARGET_H1, TARGET_H2, TARGET_H3)
    for step in range(1, STEPS + 1):
        backup = copy.deepcopy(model)
        frac = step / STEPS
        sizes = [max(t, round(d * (t / d) ** frac)) for d, t in zip(h, targets_)]
        print(f"\nStep {step}/{STEPS}: pruning to {tuple(sizes)}")
        for L, keep_n in zip((1, 2, 3), sizes):
            dead, removed = prune_layer(model, L, keep_n)
            if removed:
                print(f"  layer {L}: removed {removed} neurons ({dead} of them dead)")
        print(f"  right after pruning: {fmt(val_metrics(model))}")
        v = fine_tune(model, FINAL_FT_EPOCHS if step == STEPS else FT_EPOCHS, teacher)
        print(f"  after fine-tune:     {fmt(v)}  ({100 * (v[1] / base[1] - 1):+.1f}% squashed vs original)")
        if v[1] > base[1] * (1 + MAX_REL_INCREASE):
            print(f"  -> exceeds budget ({100 * MAX_REL_INCREASE:.0f}% worse squashed error); undoing this step and stopping.")
            model = backup
            break

    final = val_metrics(model)
    d = model.dims()
    e0, m0 = eval_cost(*h)
    e1, m1 = eval_cost(*d)
    print("\n================ summary ================")
    print(f"dims       : {h} -> {d}")
    print(f"raw RMSE   : {base[0]:.3f} -> {final[0]:.3f} cp")
    print(f"squashed   : {base[1]:.3f} -> {final[1]:.3f} pts  ({100 * (final[1] / base[1] - 1):+.1f}%)")
    print(f"MACs/eval  : {e0:,} -> {e1:,}  ({e0 / e1:.1f}x fewer)")
    print(f"MACs/move  : {m0:,} -> {m1:,}  ({m0 / m1:.1f}x fewer)")

    save_cpu(model, OUT_WEIGHTS)
    print(f"\nSaved {OUT_WEIGHTS}. Next: python3 convert_pth_to_bin.py \"{OUT_WEIGHTS}\"")


if __name__ == "__main__":
    main()
