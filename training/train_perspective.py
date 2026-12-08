"""
Trains the "standard fast" NNUE architecture used by most modern engines:

    us   features (781) --[ft, shared]--> 512 --SCReLU--\
                                                       concat (1024) --[out]--> 1
    them features (781) --[ft, shared]--> 512 --SCReLU--/

- ONE feature transformer `ft` (781 -> H) is applied to the board twice: once
  from the side to move's point of view ("us") and once from the opponent's
  ("them"). The engine already maintains exactly these two accumulators
  (white_acc / black_acc), so both halves are incrementally updated for free.
- There are no middle layers: after the accumulators, an evaluation is a single
  1024-long dot product, instead of the ~35k multiply-adds of 512->64->32->1.
- SCReLU = clamp(x, 0, 1)^2, the activation used by most current NNUE engines.

Uses the same .pt files as Training_NN.py (no reprocessing). The "them" view is
derived from the stored "us" piece indices on the fly.

Output: "NN weights/weights_perspective.pth"
Then:   python3 convert_pth_to_bin.py "NN weights/weights_perspective.pth"
"""

import os
import sys
import time
import copy
import torch
import torch.nn as nn

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(os.cpu_count())

H = 512                 # accumulator size per perspective (must match nnue_dims.hpp via the converter)
BATCH_SIZE = 4096
EPOCHS = 60             # ceiling; early stopping usually ends sooner
LR = 1e-3
WEIGHT_DECAY = 1e-4
EARLY_STOP_PATIENCE = 8
SQUASH_K = 400.0
OUT_SCALE = 400.0       # net predicts cp/400; converter folds the x400 back in

IN_DIM = 781
PAD_IDX = 768

DATA_DIR = "Partially processed" if os.path.isdir("Partially processed") else "."
WEIGHTS_DIR = "NN weights" if os.path.isdir("NN weights") else "."
OUT_FILE = os.path.join(WEIGHTS_DIR, "weights_perspective.pth")

piece_indices = torch.load(os.path.join(DATA_DIR, "piece_indices.pt"))
castle = torch.load(os.path.join(DATA_DIR, "castle.pt"))
ep = torch.load(os.path.join(DATA_DIR, "ep.pt"))
targets = torch.load(os.path.join(DATA_DIR, "targets.pt"))

N = piece_indices.size(0)
train_size = int(0.9 * N)
# Same seed/split as Training_NN.py, so validation numbers are comparable.
split_perm = torch.randperm(N, generator=torch.Generator().manual_seed(42))
train_idx = split_perm[:train_size]
val_idx = split_perm[train_size:]


def iterate_batches(indices, batch_size, shuffle, drop_last):
    if shuffle:
        indices = indices[torch.randperm(indices.size(0))]
    n = indices.size(0)
    n_batches = n // batch_size if drop_last else -(-n // batch_size)
    for i in range(n_batches):
        b = indices[i * batch_size:(i + 1) * batch_size]
        yield (piece_indices[b].to(DEVICE), castle[b].to(DEVICE),
               ep[b].to(DEVICE), targets[b].to(DEVICE))


def make_features(pieces, castle_b, ep_b):
    """
    Returns (x_us, x_them), each (batch, 781).

    Stored piece index = color_key*384 + type*64 + sq_us, where color_key 0 =
    side to move, and sq_us is the square, rank-mirrored if Black is to move.
    From the opponent's point of view the colours swap and the board is
    mirrored the other way, so:  them = (1-color_key)*384 + type*64 + (sq_us ^ 56).
    Castling flags are [us-K, us-Q, them-K, them-Q] -> [them-K, them-Q, us-K, us-Q].
    En passant only records the file, which mirroring doesn't change.
    """
    bsz = pieces.size(0)
    is_pad = pieces == PAD_IDX
    ck = pieces // 384
    rem = pieces % 384
    them_idx = (1 - ck) * 384 + (rem // 64) * 64 + ((rem % 64) ^ 56)
    them_idx = torch.where(is_pad, pieces, them_idx)

    x_us = torch.zeros(bsz, IN_DIM, device=pieces.device)
    x_them = torch.zeros(bsz, IN_DIM, device=pieces.device)
    x_us.scatter_(1, pieces, 1.0)
    x_them.scatter_(1, them_idx, 1.0)

    cf = castle_b.float()
    x_us[:, 769:773] = cf
    x_them[:, 769:773] = cf[:, [2, 3, 0, 1]]
    ef = ep_b.float()
    x_us[:, 773:781] = ef
    x_them[:, 773:781] = ef
    return x_us, x_them


def screlu(x):
    return torch.clamp(x, 0.0, 1.0) ** 2


class PerspectiveNNUE(nn.Module):
    def __init__(self, h=H):
        super().__init__()
        self.ft = nn.Linear(IN_DIM, h)        # shared feature transformer
        self.out = nn.Linear(2 * h, 1)
        # Saved with the weights so the converter knows how to export this net.
        self.register_buffer("out_scale", torch.tensor(OUT_SCALE))

    def forward(self, x_us, x_them):
        a = screlu(self.ft(x_us))
        b = screlu(self.ft(x_them))
        return self.out(torch.cat([a, b], dim=1)).squeeze(1) * self.out_scale


def squashed_mse(pred, target):
    return nn.functional.mse_loss(torch.sigmoid(pred / SQUASH_K), torch.sigmoid(target / SQUASH_K))


def evaluate(model, indices):
    """(raw RMSE in cp, squashed RMSE in win-probability percentage points)"""
    model.eval()
    tot, tot_sq, cnt = 0.0, 0.0, 0
    with torch.no_grad():
        for p, c, e, t in iterate_batches(indices, BATCH_SIZE, False, False):
            pred = model(*make_features(p, c, e))
            tot += nn.functional.mse_loss(pred, t, reduction="sum").item()
            tot_sq += nn.functional.mse_loss(torch.sigmoid(pred / SQUASH_K),
                                             torch.sigmoid(t / SQUASH_K), reduction="sum").item()
            cnt += t.size(0)
    return (tot / cnt) ** 0.5, 100.0 * (tot_sq / cnt) ** 0.5


def main():
    model = PerspectiveNNUE().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2,
                                                       threshold=1e-3, min_lr=1e-6)

    print(f"Device: {DEVICE}")
    print(f"Training positions   : {train_idx.size(0):,}")
    print(f"Validation positions : {val_idx.size(0):,}")
    print(f"Parameters           : {sum(p.numel() for p in model.parameters()):,}")
    print(f"Architecture         : ({IN_DIM} -> {H}) x2 perspectives -> 1, SCReLU")

    best_sq, best_raw, best_state, since = float("inf"), float("inf"), None, 0

    for epoch in range(EPOCHS):
        model.train()
        t0 = time.time()
        tot_cp, n_seen = 0.0, 0
        for p, c, e, t in iterate_batches(train_idx, BATCH_SIZE, True, True):
            opt.zero_grad(set_to_none=True)
            pred = model(*make_features(p, c, e))
            loss = squashed_mse(pred, t)
            loss.backward()
            opt.step()
            with torch.no_grad():
                tot_cp += nn.functional.mse_loss(pred, t, reduction="sum").item()
            n_seen += t.size(0)

        val_raw, val_sq = evaluate(model, val_idx)
        sched.step(val_sq)
        print(f"Epoch {epoch + 1} Train RMSE={(tot_cp / n_seen) ** 0.5:.3f} "
              f"Val RMSE={val_raw:.3f} Val squashed={val_sq:.3f} "
              f"LR={opt.param_groups[0]['lr']:.2e} Time={time.time() - t0:.1f}s")
        sys.stdout.flush()

        if val_sq < best_sq:
            best_sq, best_raw, since = val_sq, val_raw, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            since += 1
            if since >= EARLY_STOP_PATIENCE:
                print(f"\nEarly stopping: no improvement in {EARLY_STOP_PATIENCE} epochs.")
                break

    model.load_state_dict(best_state)
    print(f"\nBest: Val squashed={best_sq:.3f}, Val RMSE={best_raw:.3f}")
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, OUT_FILE)
    print(f"Saved {OUT_FILE}. Next: python3 convert_pth_to_bin.py \"{OUT_FILE}\"")


if __name__ == "__main__":
    main()
