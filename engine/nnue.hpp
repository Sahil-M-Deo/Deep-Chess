#pragma once

#include <vector>
#include <string>
#include <fstream>
#include <cmath>
#include <array>
#include <cstdint>
#include <chess.hpp>

// Mirrors test.py / NN.py exactly:
//   - features are 'us' (side to move) vs 'them', not white/black
//   - squares rank-mirrored (sq ^ 56) when Black is to move
//   - castling ordered [us-KS, us-QS, them-KS, them-QS]
//   - ep file unaffected by mirroring (only rank flips)
//   - column 768 is the same PAD_IDX dump used during training
//   - network output is ALREADY side-to-move-relative cp
//
// Incremental accumulator design: rather than one stm-relative feature
// vector (which flips identity every ply and can't be updated cheaply),
// we maintain TWO fixed-perspective accumulators that never flip:
//   white_acc = W1_pieces @ features(White-is-us, no mirror)
//   black_acc = W1_pieces @ features(Black-is-us, mirrored)
// Both are updated by every move regardless of whose turn it is, since
// a move only ever changes 2-4 squares in EITHER fixed view. At eval
// time we just pick whichever accumulator matches the side to move --
// this is mathematically identical to a full recompute, just far
// cheaper, and needs no retraining since W1 is unchanged.

namespace nnue {

using namespace chess;

// Hidden sizes come from nnue_dims.hpp, written by convert_pth_to_bin.py
// alongside nnue_weights.bin, so a pruned network (prune.py) compiles to its
// real, smaller shapes. Without that file we fall back to the original sizes.
#if __has_include("nnue_dims.hpp")
#include "nnue_dims.hpp"
#endif
#ifndef NNUE_H1
#define NNUE_H1 512
#define NNUE_H2 256
#define NNUE_H3 128
#endif

constexpr int IN_DIM = 781;
constexpr int H1 = NNUE_H1;
constexpr int H2 = NNUE_H2;
constexpr int H3 = NNUE_H3;

// Written by export_weights.py at the start of nnue_weights.bin as
// (magic, IN_DIM, H1, H2, H3), each a little-endian 4-byte int. Lets
// load_weights() refuse a file whose shape doesn't match this build
// instead of silently reading a stale/mismatched binary as if it were
// valid (which previously would only fail once the file ran out of
// bytes, or worse, not fail at all and just produce garbage evals).
constexpr uint32_t WEIGHTS_MAGIC = 0x4E4E5545u;  // "NNUE" as bytes 'E','U','N','N' little-endian
// Perspective net (train_perspective.py): (781 -> H1) x2 shared -> 1. Its own
// magic, so a build for one architecture refuses the other's weight file.
constexpr uint32_t WEIGHTS_MAGIC_PERSPECTIVE = 0x4E4E5550u;

struct Weights {
    std::vector<float> w1, b1;  // H1 x IN_DIM, H1
    std::vector<float> w2, b2;  // H2 x H1,     H2
    std::vector<float> w3, b3;  // H3 x H2,     H3
    std::vector<float> w4, b4;  // 1  x H3,     1
    std::vector<float> w1t;  // IN_DIM x H1, transposed w1, so every feature column is contiguous
    // perspective net only:
    std::vector<float> w_out;     // 2*H1: [0,H1) weights for "us" half, [H1,2H1) for "them" half
    float b_out = 0.0f;
    std::vector<float> bias_tab;  // [pad 0/1][castle mask 0..15] x H1 = b1 + pad col + castling cols
    bool loaded = false;
};

inline Weights g_weights;


inline void build_w1t() {
    g_weights.w1t.resize(static_cast<size_t>(IN_DIM) * H1);
    for (int feat = 0; feat < IN_DIM; feat++)
        for (int o = 0; o < H1; o++)
            g_weights.w1t[static_cast<size_t>(feat) * H1 + o] = g_weights.w1[static_cast<size_t>(o) * IN_DIM + feat];
}

#ifdef NNUE_PERSPECTIVE
inline bool load_weights(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;

    uint32_t magic = 0;
    int32_t file_in_dim = 0, file_h = 0, file_persp = 0, file_unused = 0;
    f.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    f.read(reinterpret_cast<char*>(&file_in_dim), sizeof(file_in_dim));
    f.read(reinterpret_cast<char*>(&file_h), sizeof(file_h));
    f.read(reinterpret_cast<char*>(&file_persp), sizeof(file_persp));
    f.read(reinterpret_cast<char*>(&file_unused), sizeof(file_unused));

    if (!f || magic != WEIGHTS_MAGIC_PERSPECTIVE || file_in_dim != IN_DIM || file_h != H1 || file_persp != 2) {
        return false;  // wrong/stale file -- caller falls back to classical_evaluate()
    }

    g_weights.w1.resize(static_cast<size_t>(H1) * IN_DIM);
    g_weights.b1.resize(H1);
    g_weights.w_out.resize(2 * static_cast<size_t>(H1));

    auto read = [&](std::vector<float>& v) {
        f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
    };
    read(g_weights.w1); read(g_weights.b1); read(g_weights.w_out);
    f.read(reinterpret_cast<char*>(&g_weights.b_out), sizeof(float));

    g_weights.loaded = static_cast<bool>(f);
    if (!g_weights.loaded) return false;

    build_w1t();

    // The pad bit and the 4 castling bits change rarely, so instead of adding
    // up to 5 extra columns on every eval, precompute all 2 x 16 combinations
    // (b1 included). Castle mask bits: 1 = own K-side, 2 = own Q-side,
    // 4 = opponent K-side, 8 = opponent Q-side -- the same for both views.
    g_weights.bias_tab.assign(2 * 16 * static_cast<size_t>(H1), 0.0f);
    for (int pad = 0; pad < 2; pad++)
        for (int mask = 0; mask < 16; mask++) {
            float* t = &g_weights.bias_tab[(static_cast<size_t>(pad) * 16 + mask) * H1];
            for (int o = 0; o < H1; o++) {
                float v = g_weights.b1[o];
                if (pad) v += g_weights.w1t[768 * static_cast<size_t>(H1) + o];
                for (int k = 0; k < 4; k++)
                    if (mask & (1 << k)) v += g_weights.w1t[(769 + k) * static_cast<size_t>(H1) + o];
                t[o] = v;
            }
        }
    return true;
}
#else
inline bool load_weights(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;

    uint32_t magic = 0;
    int32_t file_in_dim = 0, file_h1 = 0, file_h2 = 0, file_h3 = 0;
    f.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    f.read(reinterpret_cast<char*>(&file_in_dim), sizeof(file_in_dim));
    f.read(reinterpret_cast<char*>(&file_h1), sizeof(file_h1));
    f.read(reinterpret_cast<char*>(&file_h2), sizeof(file_h2));
    f.read(reinterpret_cast<char*>(&file_h3), sizeof(file_h3));

    if (!f || magic != WEIGHTS_MAGIC || file_in_dim != IN_DIM ||
        file_h1 != H1 || file_h2 != H2 || file_h3 != H3) {
        return false;  // wrong/stale file -- caller falls back to classical_evaluate()
    }

    g_weights.w1.resize(static_cast<size_t>(H1) * IN_DIM);
    g_weights.b1.resize(H1);
    g_weights.w2.resize(static_cast<size_t>(H2) * H1);
    g_weights.b2.resize(H2);
    g_weights.w3.resize(static_cast<size_t>(H3) * H2);
    g_weights.b3.resize(H3);
    g_weights.w4.resize(static_cast<size_t>(1) * H3);
    g_weights.b4.resize(1);

    auto read = [&](std::vector<float>& v) {
        f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
    };

    read(g_weights.w1); read(g_weights.b1);
    read(g_weights.w2); read(g_weights.b2);
    read(g_weights.w3); read(g_weights.b3);
    read(g_weights.w4); read(g_weights.b4);

    g_weights.loaded = static_cast<bool>(f);

    if (g_weights.loaded) build_w1t();

    return g_weights.loaded;
}
#endif

struct alignas(64) Accumulator {
    std::array<float, H1> v{};
};

// ---------------------------------------------------------------------------
// Accumulator stack: one slot per ply, updated lazily.
//
// Old design: every move copied BOTH accumulators (2 x H1 floats) onto a
// std::vector snapshot stack, then patched them in place with 2-4 separate
// passes -- even for moves whose positions were never evaluated.
//
// New design:
//   - Each ply has its own slot. apply_move_delta() does NOT touch any floats;
//     it just records which features the move adds/removes and marks the new
//     slot "dirty". undo_move() is just top--.
//   - Only when evaluate() is actually called do we walk back to the nearest
//     up-to-date slot and bring the dirty ones forward, each in a single fused
//     pass: child = parent + added columns - removed columns.
// The engine only evaluates in quiescence stand-pat, so many positions in the
// main search (cut off by the TT, repetition, null-move, etc.) never pay for
// an accumulator update at all.
// ---------------------------------------------------------------------------

struct FeatureDelta {
    uint8_t n_add = 0, n_rem = 0;
    int16_t add_w[2], rem_w[2];   // feature indices in the White-is-us view
    int16_t add_b[2], rem_b[2];   // feature indices in the Black-is-us view
};

struct NNUEState {
    std::vector<Accumulator> white_acc;  // fixed "White is us" view, never mirrors
    std::vector<Accumulator> black_acc;  // fixed "Black is us" view, always mirrors
    std::vector<FeatureDelta> delta;     // delta[k] turns slot k-1 into slot k
    std::vector<uint8_t> computed;       // is slot k up to date?
    int top = 0;                         // current position's slot

    NNUEState() { grow(256); }

    void grow(size_t n) {
        white_acc.resize(n); black_acc.resize(n);
        delta.resize(n); computed.resize(n, 0);
    }
};

inline NNUEState g_state;

// Feature index for a given fixed perspective ("us_is_white" = true means
// this is the white_acc view; false means the black_acc view).
inline int feature_index(Piece p, Square sq, bool us_is_white) {
    Color us = us_is_white ? Color::WHITE : Color::BLACK;
    int color_key = (p.color() == us) ? 0 : 1;
    int type_key = static_cast<int>(p.type());
    int mapped_sq = us_is_white ? sq.index() : (sq.index() ^ 56);
    return color_key * 6 * 64 + type_key * 64 + mapped_sq;
}

inline const float* w1_col(int feat) {
    return &g_weights.w1t[static_cast<size_t>(feat) * H1];
}

// Full rebuild from scratch -- call this once when a brand new position is
// set (e.g. the "position" UCI command), not during search.
inline void full_refresh(Board& board, NNUEState& state) {
    if (!g_weights.loaded) return; // no transposed weight matrix to accumulate into

    state.top = 0;
    Accumulator& w = state.white_acc[0];
    Accumulator& b = state.black_acc[0];
    w = Accumulator{};
    b = Accumulator{};

    for (int sq = 0; sq < 64; sq++) {
        Piece p = board.at(Square(sq));
        if (p == Piece::NONE) continue;
        const float* cw = w1_col(feature_index(p, Square(sq), true));
        const float* cb = w1_col(feature_index(p, Square(sq), false));
        for (int o = 0; o < H1; o++) { w.v[o] += cw[o]; b.v[o] += cb[o]; }
    }
    state.computed[0] = 1;
}

// Records the feature changes for `move`, which is about to be played on
// `board` (call this BEFORE board.makeMove(move), since it needs to read
// piece placement in the pre-move state). No accumulator work happens here.
inline void apply_move_delta(Board& board, const Move& move, NNUEState& state) {
    if (!g_weights.loaded) return; // classical_evaluate() fallback path -- no accumulator to maintain

    if (static_cast<size_t>(state.top + 2) >= state.white_acc.size())
        state.grow(state.white_acc.size() * 2);

    state.top++;
    FeatureDelta& d = state.delta[state.top];
    d.n_add = d.n_rem = 0;
    state.computed[state.top] = 0;

    auto add = [&](Piece p, Square sq) {
        d.add_w[d.n_add] = static_cast<int16_t>(feature_index(p, sq, true));
        d.add_b[d.n_add] = static_cast<int16_t>(feature_index(p, sq, false));
        d.n_add++;
    };
    auto rem = [&](Piece p, Square sq) {
        d.rem_w[d.n_rem] = static_cast<int16_t>(feature_index(p, sq, true));
        d.rem_b[d.n_rem] = static_cast<int16_t>(feature_index(p, sq, false));
        d.n_rem++;
    };

    Color stm = board.sideToMove();

    if (move.typeOf() == Move::CASTLING) {
        Piece king = board.at(move.from());
        Piece rook = board.at(move.to());
        bool king_side = move.to() > move.from();
        rem(king, move.from());
        rem(rook, move.to());
        add(king, Square::castling_king_square(king_side, stm));
        add(rook, Square::castling_rook_square(king_side, stm));

    } else if (move.typeOf() == Move::PROMOTION) {
        Piece captured = board.at(move.to());
        rem(board.at(move.from()), move.from());
        if (captured != Piece::NONE) rem(captured, move.to());
        add(Piece(move.promotionType(), stm), move.to());

    } else if (move.typeOf() == Move::ENPASSANT) {
        Piece pawn = board.at(move.from());
        Square capturedSq = move.to().ep_square();
        rem(pawn, move.from());
        rem(board.at(capturedSq), capturedSq);
        add(pawn, move.to());

    } else {
        Piece piece = board.at(move.from());
        Piece captured = board.at(move.to());
        rem(piece, move.from());
        if (captured != Piece::NONE) rem(captured, move.to());
        add(piece, move.to());
    }
}

// Call this after board.unmakeMove(move). The parent slot is still intact,
// so undoing is free.
inline void undo_move(NNUEState& state) {
    if (!g_weights.loaded) return; // matches apply_move_delta's no-op
    state.top--;
}

// child = parent + added columns - removed columns, in one pass.
inline void apply_delta(const float* __restrict parent, float* __restrict child,
                        const int16_t* add, int n_add, const int16_t* rem, int n_rem) {
    const float* a0 = w1_col(add[0]);
    const float* r0 = w1_col(rem[0]);
    if (n_add == 1 && n_rem == 1) {
        for (int o = 0; o < H1; o++) child[o] = parent[o] + a0[o] - r0[o];
    } else if (n_add == 1 && n_rem == 2) {
        const float* r1 = w1_col(rem[1]);
        for (int o = 0; o < H1; o++) child[o] = parent[o] + a0[o] - r0[o] - r1[o];
    } else { // castling: 2 added, 2 removed
        const float* a1 = w1_col(add[1]);
        const float* r1 = w1_col(rem[1]);
        for (int o = 0; o < H1; o++) child[o] = parent[o] + a0[o] + a1[o] - r0[o] - r1[o];
    }
}

// Brings state.top up to date by replaying the pending deltas from the
// nearest computed ancestor.
inline void ensure_computed(NNUEState& state) {
    int k = state.top;
    while (!state.computed[k]) k--;          // slot 0 is always computed after full_refresh
    for (k = k + 1; k <= state.top; k++) {
        const FeatureDelta& d = state.delta[k];
        apply_delta(state.white_acc[k - 1].v.data(), state.white_acc[k].v.data(),
                    d.add_w, d.n_add, d.rem_w, d.n_rem);
        apply_delta(state.black_acc[k - 1].v.data(), state.black_acc[k].v.data(),
                    d.add_b, d.n_add, d.rem_b, d.n_rem);
        state.computed[k] = 1;
    }
}

#ifndef NNUE_PERSPECTIVE
inline void linear_relu(const float* in, int in_dim, const float* w, const float* b, float* out, int out_dim, bool relu) {
    for (int o = 0; o < out_dim; o++) {
        float sum = b[o];
        const float* wrow = w + static_cast<size_t>(o) * in_dim;
        for (int i = 0; i < in_dim; i++) {
            sum += wrow[i] * in[i];
        }
        out[o] = relu ? std::max(0.0f, sum) : sum;
    }
}

// Adds the contribution of the 13 non-piece features (pad, castle, ep) --
// these are cheap enough to just recompute fresh every call, no need to
// accumulate them incrementally.
inline void add_extra_contribution(Board& board, std::array<float, H1>& h1_pre) {
    Color us = board.sideToMove();
    Color them = (us == Color::WHITE) ? Color::BLACK : Color::WHITE;

    int num_pieces = board.occ().count();

    auto add_col = [&](int feat) {
        const float* col = w1_col(feat);
        for (int o = 0; o < H1; o++) h1_pre[o] += col[o];
    };

    if (num_pieces < 32) add_col(768);

    bool us_ks = board.castlingRights().has(us, Board::CastlingRights::Side::KING_SIDE);
    bool us_qs = board.castlingRights().has(us, Board::CastlingRights::Side::QUEEN_SIDE);
    bool them_ks = board.castlingRights().has(them, Board::CastlingRights::Side::KING_SIDE);
    bool them_qs = board.castlingRights().has(them, Board::CastlingRights::Side::QUEEN_SIDE);

    if (us_ks) add_col(769);
    if (us_qs) add_col(770);
    if (them_ks) add_col(771);
    if (them_qs) add_col(772);

    Square ep = board.enpassantSq();
    if (ep != Square::NO_SQ) {
        add_col(773 + ep.file());
    }
}

// Fast path: uses the maintained accumulators. Requires state to already be
// in sync with `board` (i.e. full_refresh() was called at the start of this
// position, and every subsequent makeMove/unmakeMove was paired with
// apply_move_delta/undo_move).
inline int nnue_evaluate_incremental(Board& board, NNUEState& state) {
    ensure_computed(state);
    std::array<float, H1> h1_pre = (board.sideToMove() == Color::WHITE) ? state.white_acc[state.top].v
                                                                         : state.black_acc[state.top].v;

    add_extra_contribution(board, h1_pre);

    std::array<float, H1> h1;
    for (int o = 0; o < H1; o++) h1[o] = std::max(0.0f, h1_pre[o] + g_weights.b1[o]);

    static thread_local float h2[H2];
    static thread_local float h3[H3];
    float out[1];

    linear_relu(h1.data(), H1, g_weights.w2.data(), g_weights.b2.data(), h2, H2, true);
    linear_relu(h2, H2, g_weights.w3.data(), g_weights.b3.data(), h3, H3, true);
    linear_relu(h3, H3, g_weights.w4.data(), g_weights.b4.data(), out, 1, false);

    return static_cast<int>(std::lround(out[0]));
}

#endif  // !NNUE_PERSPECTIVE

// Slow path kept for reference / correctness-checking against the
// incremental path, and as an emergency fallback that needs no accumulator
// state at all.
// `us` = whose point of view to build the features from (default: side to move).
inline void build_features(Board& board, float* x, Color us = Color::NONE) {
    std::fill(x, x + IN_DIM, 0.0f);

    if (us == Color::NONE) us = board.sideToMove();
    Color them = (us == Color::WHITE) ? Color::BLACK : Color::WHITE;
    int num_pieces = 0;

    for (int sq = 0; sq < 64; sq++) {
        Piece p = board.at(Square(sq));
        if (p == Piece::NONE) continue;
        num_pieces++;

        int color_key = (p.color() == us) ? 0 : 1;
        int type_key = static_cast<int>(p.type());
        int mapped_sq = (us == Color::WHITE) ? sq : (sq ^ 56);

        x[color_key * 6 * 64 + type_key * 64 + mapped_sq] = 1.0f;
    }

    if (num_pieces < 32) x[768] = 1.0f;

    x[769] = board.castlingRights().has(us, Board::CastlingRights::Side::KING_SIDE) ? 1.0f : 0.0f;
    x[770] = board.castlingRights().has(us, Board::CastlingRights::Side::QUEEN_SIDE) ? 1.0f : 0.0f;
    x[771] = board.castlingRights().has(them, Board::CastlingRights::Side::KING_SIDE) ? 1.0f : 0.0f;
    x[772] = board.castlingRights().has(them, Board::CastlingRights::Side::QUEEN_SIDE) ? 1.0f : 0.0f;

    Square ep = board.enpassantSq();
    if (ep != Square::NO_SQ) x[773 + ep.file()] = 1.0f;
}

#ifndef NNUE_PERSPECTIVE
inline int nnue_evaluate_full(Board& board) {
    static thread_local float x[IN_DIM];
    static thread_local float h1[H1];
    static thread_local float h2[H2];
    static thread_local float h3[H3];
    float out[1];

    build_features(board, x);

    linear_relu(x, IN_DIM, g_weights.w1.data(), g_weights.b1.data(), h1, H1, true);
    linear_relu(h1, H1, g_weights.w2.data(), g_weights.b2.data(), h2, H2, true);
    linear_relu(h2, H2, g_weights.w3.data(), g_weights.b3.data(), h3, H3, true);
    linear_relu(h3, H3, g_weights.w4.data(), g_weights.b4.data(), out, 1, false);

    return static_cast<int>(std::lround(out[0]));
}
#else
// ---------------------------------------------------------------------------
// Perspective net evaluation.
//   h_us   = acc[side to move] + b1 + pad/castling/ep columns ("us" view)
//   h_them = acc[opponent]     + b1 + pad/castling/ep columns ("them" view)
//   eval   = b_out + sum_o screlu(h_us[o]) * w_out[o] + screlu(h_them[o]) * w_out[H1+o]
// with screlu(x) = clamp(x, 0, 1)^2. Everything after the accumulators is one
// fused, vectorisable loop over H1.
// ---------------------------------------------------------------------------
inline int castle_mask(Board& board, Color own) {
    Color opp = (own == Color::WHITE) ? Color::BLACK : Color::WHITE;
    auto cr = board.castlingRights();
    return (cr.has(own, Board::CastlingRights::Side::KING_SIDE) ? 1 : 0) |
           (cr.has(own, Board::CastlingRights::Side::QUEEN_SIDE) ? 2 : 0) |
           (cr.has(opp, Board::CastlingRights::Side::KING_SIDE) ? 4 : 0) |
           (cr.has(opp, Board::CastlingRights::Side::QUEEN_SIDE) ? 8 : 0);
}

inline int nnue_evaluate_incremental(Board& board, NNUEState& state) {
    ensure_computed(state);
    Color stm = board.sideToMove();
    Color opp = (stm == Color::WHITE) ? Color::BLACK : Color::WHITE;
    const float* acc_us   = (stm == Color::WHITE) ? state.white_acc[state.top].v.data() : state.black_acc[state.top].v.data();
    const float* acc_them = (stm == Color::WHITE) ? state.black_acc[state.top].v.data() : state.white_acc[state.top].v.data();

    const int pad = board.occ().count() < 32 ? 1 : 0;
    const float* bias_us   = &g_weights.bias_tab[(static_cast<size_t>(pad) * 16 + castle_mask(board, stm)) * H1];
    const float* bias_them = &g_weights.bias_tab[(static_cast<size_t>(pad) * 16 + castle_mask(board, opp)) * H1];

    alignas(64) static const float zeros[H1] = {};
    Square ep = board.enpassantSq();
    const float* ep_col = (ep != Square::NO_SQ) ? w1_col(773 + ep.file()) : zeros;  // file is view-independent

    const float* w_us = g_weights.w_out.data();
    const float* w_them = w_us + H1;
    float sum = 0.0f;
    for (int o = 0; o < H1; o++) {
        float a = std::min(std::max(acc_us[o] + bias_us[o] + ep_col[o], 0.0f), 1.0f);
        float b = std::min(std::max(acc_them[o] + bias_them[o] + ep_col[o], 0.0f), 1.0f);
        sum += a * a * w_us[o] + b * b * w_them[o];
    }
    return static_cast<int>(std::lround(sum + g_weights.b_out));
}

// Reference implementation straight from the definition (no accumulators,
// no lookup tables) -- used only for correctness checks.
inline int nnue_evaluate_full(Board& board) {
    static thread_local float x[IN_DIM];
    Color stm = board.sideToMove();
    Color opp = (stm == Color::WHITE) ? Color::BLACK : Color::WHITE;
    double sum = g_weights.b_out;
    for (int half = 0; half < 2; half++) {
        build_features(board, x, half == 0 ? stm : opp);
        for (int o = 0; o < H1; o++) {
            double h = g_weights.b1[o];
            const float* row = &g_weights.w1[static_cast<size_t>(o) * IN_DIM];
            for (int i = 0; i < IN_DIM; i++) if (x[i] != 0.0f) h += row[i];
            double a = std::min(std::max(h, 0.0), 1.0);
            sum += a * a * g_weights.w_out[static_cast<size_t>(half) * H1 + o];
        }
    }
    return static_cast<int>(std::lround(sum));
}
#endif  // NNUE_PERSPECTIVE

// evaluate() as called by search: uses the fast incremental path.
inline int nnue_evaluate(Board& board) {
    return nnue_evaluate_incremental(board, g_state);
}

}  // namespace nnue
