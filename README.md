# ♟️ Deep Chess

A UCI chess engine written from scratch in C++: alpha-beta search with a
transposition table, quiescence search, null-move pruning and late-move
reductions, evaluated by an **NNUE** (efficiently updatable neural network)
trained in PyTorch on ~7.9 million positions.

Built during the *Deep Chess* Summer of Code course (course exercises are in
[`coursework/`](coursework)).

### ▶ [Play it in your browser](https://sahil-m-deo.github.io/Deep-Chess/)

Play against Deep Chess with real clocks (1, 3, 5 or 10 minutes, or untimed
Classical where it thinks up to 7 s per move) at five difficulty levels, or switch
to analysis mode to see its evaluation, search depth and best line for any
position. The engine is compiled to WebAssembly and runs locally in your browser —
nothing is sent to a server.

**Download:** ready-to-run builds for
[Windows](https://sahil-m-deo.github.io/Deep-Chess/downloads/deep-chess-windows.zip) and
[Linux](https://sahil-m-deo.github.io/Deep-Chess/downloads/deep-chess-linux.zip)
(engine + `nnue_weights.bin`; works in any UCI GUI). How it all works:
[About page](https://sahil-m-deo.github.io/Deep-Chess/about.html).

---

## Strength

| Match (5 s per move, 7 games in parallel) | Result |
|---|---|
| Deep Chess vs its own hand-written evaluation | *final result to be added* |
| Deep Chess vs Saraf (classmate's engine) | **+24 −13 =2** (64 %, ≈ +100 Elo) |
| Rating vs Stockfish 19 at fixed `UCI_Elo` levels (CCRL scale, 120+1, 80 games) | **≈ 2540** (95 % range 2440–2645) |

Gauntlet detail (20 games each): vs SF 2100 **85 %**, vs SF 2400 **72.5 %**, vs SF 2700 **30 %**, vs SF 3000 **10 %**.

## How it works

### Network: perspective NNUE

```
board seen by side to move  (781 inputs) ─┐
                                          ├─ shared 781→512 layer ─→ SCReLU ─→ concat (1024) ─→ 1 output (centipawns)
board seen by the opponent  (781 inputs) ─┘
```

* **Inputs (781):** 768 piece-square features (colour × piece type × square,
  relative to the viewing side, board mirrored for Black) + 1 "not all 32
  pieces" flag + 4 castling rights + 8 en-passant files.
* **Incremental updates:** a move changes only 2–4 inputs, so the two 512-wide
  accumulators (White's view and Black's view) are updated by adding or
  subtracting a few weight columns, and only when a position is actually
  evaluated (lazy, one slot per ply).
* **Evaluation** after the accumulators is a single fused 1024-long dot
  product with SCReLU (`clamp(x,0,1)²`).
* **Training:** squashed MSE (`sigmoid(cp/400)`) against clipped centipawn
  targets; the net predicts cp/400 internally and the ×400 is folded into the
  weights at export.

### How it got here

| Version | Speed (nodes/s, laptop) | Val. error (squashed) | Notes |
|---|---|---|---|
| Hand-written eval | ~3.8 M | — | fast but simple |
| NNUE 781→512→256→128→1 | ~165 k | 7.00 | better eval, far too slow |
| Pruned to 512→64→32→1 | ~495 k | 7.29 | structured pruning (`training/prune.py`) |
| **Perspective 781→512 ×2 → 1** | **~2.6–3.0 M** | **≈7.3** | current engine |

Other fixes along the way: `info score` is now reported from the side to
move's point of view (UCI standard); reporting it from White's view had
silently broken resign adjudication in test matches.

---

## Quick start

### Build (Linux / WSL / macOS)

```bash
cd engine
make              # ./deepchess  (NNUE)
make classical    # ./classical  (hand-written eval only)
make windows      # deepchess.exe + classical.exe via MinGW (sudo apt install g++-mingw-w64-x86-64-posix)
```

`nnue_weights.bin` must sit next to the executable. Any UCI GUI works
(Cute Chess, Arena, En Croissant, …).

### Try it from the terminal

```bash
cd engine
printf "uci\nisready\nposition startpos moves e2e4\ngo movetime 2000\nquit\n" | ./deepchess
```

### Run a test match

Needs [cutechess-cli](https://github.com/cutechess/cutechess).

```bash
cd testing
CUTECHESS=/path/to/cutechess-cli ./match.sh ../engine/deepchess ../engine/classical 40 st=5 4
```

---

## The website

`docs/` is a static site served by GitHub Pages: `index.html` + `app.js`
(board UI with [cm-chessboard](https://github.com/shaack/cm-chessboard) and
[chess.js](https://github.com/jhlywa/chess.js)), `engine-worker.js` (runs the
engine in a Web Worker), and `engine.js` / `engine.wasm` built from the same
`engine/` sources:

```bash
cd web && ./build.sh        # needs Emscripten (sudo apt install emscripten); writes docs/engine.js + docs/engine.wasm
cd ../docs && python3 -m http.server 8000   # then open http://localhost:8000
```

The weights are embedded in `engine.wasm`, so rebuild after exporting a new
network. The web build uses a 32 MB hash table (`-DTT_BITS=20`) instead of 128 MB.

---

## Training your own network

The training data (CSV files of FEN + evaluation, ~7.9 M positions) is not in
the repo because of its size.

```bash
cd training
python3 process_training_data.py       # CSVs -> piece_indices.pt, castle.pt, ep.pt, targets.pt
python3 train_perspective.py           # -> weights_perspective.pth   (GPU recommended)
python3 convert_pth_to_bin.py weights_perspective.pth   # -> nnue_weights.bin + nnue_dims.hpp
cp nnue_weights.bin nnue_dims.hpp ../engine/ && cd ../engine && make
```

`perspective_colab.ipynb` runs the training on a free Colab GPU (about
17 s per epoch on a T4). The older deep network (`Training_NN.py`) and
`prune.py` are kept for reference; `convert_pth_to_bin.py` and `nnue.hpp`
support both architectures, selected by `nnue_dims.hpp`.

---

## Repository layout

```
engine/        engine.cpp, nnue.hpp, nnue_dims.hpp, nnue_weights.bin, chess.hpp, Makefile
docs/          the website (GitHub Pages): play/analysis page, about page, engine downloads,
               and the engine compiled to WebAssembly
web/           build.sh -- compiles engine/ to docs/engine.js + docs/engine.wasm
training/      data processing, training (perspective + original), pruning, export, Colab notebook
testing/       openings.epd (28 balanced openings), match.sh (cutechess wrapper)
coursework/    weekly course exercises (weeks 1-4)
```

## Credits

* [`chess.hpp`](engine/chess.hpp) — move generation library by Disservin
  ([chess-library](https://github.com/Disservin/chess-library), MIT licence).
* Website board: [cm-chessboard](https://github.com/shaack/cm-chessboard) (MIT), rules:
  [chess.js](https://github.com/jhlywa/chess.js) (BSD-2), pieces by
  [Cburnett](https://en.wikipedia.org/wiki/User:Cburnett) (CC BY-SA 3.0).
* Course and project structure by the Deep Chess mentors
  ([suhas11A/Deep-Chess](https://github.com/suhas11A/Deep-Chess)).
