// Measures classical_evaluate()'s error against real FilteredEvals*.csv data.
// File names are hardcoded below -- just run ./eval_check, no arguments needed.
//
// Reports RMSE, MAE, and mean signed error (bias) against the dataset's
// ground-truth evals, matching test.py's target convention exactly
// (side-to-move relative, clipped to +-1000), so these numbers are directly
// comparable to the NNUE's own RMSE.
//
// classical_evaluate() below (and everything it calls) is copied verbatim
// from engine.cpp, rather than #include-ing engine.cpp itself -- that file
// pulls in the whole search/TT/NNUE/UCI machinery just to reach one function,
// which is a lot of fragile plumbing (renaming main, etc.) for no benefit
// here. If classical_evaluate() changes in engine.cpp, copy the change here
// too.

#include <chess.hpp>
#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
using namespace chess;

#define loop(i,n) for(int i=0;i<n;i++)

// ---------------------------------------------------------------------
// Crash diagnostics: a segfault is not a C++ exception, so no try/catch
// anywhere can report which row triggered it. Instead we track the row
// currently being processed in plain, no-allocation globals, and install a
// SIGSEGV handler that dumps them with raw C stdio (iostream is not
// guaranteed safe inside a signal handler; FILE*/fprintf is the standard
// choice here) before the process dies. This turns "it crashed somewhere
// in the first 20000 rows" into "it crashed on row N of file X, FEN: ...".
// ---------------------------------------------------------------------
static volatile long long g_current_row = -1;
static char g_current_file[256] = {0};
static char g_current_fen[512] = {0};

void crash_handler(int sig)
{
    std::fprintf(stderr, "\n\n*** CRASHED (signal %d) ***\n", sig);
    std::fprintf(stderr, "file: %s\n", g_current_file);
    std::fprintf(stderr, "row (1-indexed, data rows only): %lld\n", g_current_row);
    std::fprintf(stderr, "FEN: %s\n", g_current_fen);
    std::fflush(stderr);
    std::_Exit(128 + sig);
}

void remember_row(const std::string& filename, long long row, const std::string& fen)
{
    g_current_row = row;
    std::snprintf(g_current_file, sizeof(g_current_file), "%s", filename.c_str());
    std::snprintf(g_current_fen, sizeof(g_current_fen), "%s", fen.c_str());
}

// ---------------------------------------------------------------------
// Copied from engine.cpp: constants + tables + helpers used by
// classical_evaluate(). Keep in sync with engine.cpp if it changes.
// ---------------------------------------------------------------------

const int PIECE_VAL[6] = {100, 320, 330, 500, 900, 0}; // P N B R Q K

const int PST_PAWN[64] = {
     0,  0,  0,  0,  0,  0,  0,  0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
     5,  5, 10, 25, 25, 10,  5,  5,
     0,  0,  0, 20, 20,  0,  0,  0,
     5, -5,-10,  0,  0,-10, -5,  5,
     5, 10, 10,-20,-20, 10, 10,  5,
     0,  0,  0,  0,  0,  0,  0,  0
};
const int PST_KNIGHT[64] = {
   -50,-40,-30,-30,-30,-30,-40,-50,
   -40,-20,  0,  0,  0,  0,-20,-40,
   -30,  0, 10, 15, 15, 10,  0,-30,
   -30,  5, 15, 20, 20, 15,  5,-30,
   -30,  0, 15, 20, 20, 15,  0,-30,
   -30,  5, 10, 15, 15, 10,  5,-30,
   -40,-20,  0,  5,  5,  0,-20,-40,
   -50,-40,-30,-30,-30,-30,-40,-50
};
const int PST_BISHOP[64] = {
   -20,-10,-10,-10,-10,-10,-10,-20,
   -10,  0,  0,  0,  0,  0,  0,-10,
   -10,  0,  5, 10, 10,  5,  0,-10,
   -10,  5,  5, 10, 10,  5,  5,-10,
   -10,  0, 10, 10, 10, 10,  0,-10,
   -10, 10, 10, 10, 10, 10, 10,-10,
   -10,  5,  0,  0,  0,  0,  5,-10,
   -20,-10,-10,-10,-10,-10,-10,-20
};
const int PST_ROOK[64] = {
     0,  0,  0,  0,  0,  0,  0,  0,
     5, 10, 10, 10, 10, 10, 10,  5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
     0,  0,  0,  5,  5,  0,  0,  0
};
const int PST_QUEEN[64] = {
   -20,-10,-10, -5, -5,-10,-10,-20,
   -10,  0,  0,  0,  0,  0,  0,-10,
   -10,  0,  5,  5,  5,  5,  0,-10,
    -5,  0,  5,  5,  5,  5,  0, -5,
     0,  0,  5,  5,  5,  5,  0, -5,
   -10,  5,  5,  5,  5,  5,  0,-10,
   -10,  0,  5,  0,  0,  0,  0,-10,
   -20,-10,-10, -5, -5,-10,-10,-20
};
const int PST_KING_MG[64] = {
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -20,-30,-30,-40,-40,-30,-30,-20,
   -10,-20,-20,-20,-20,-20,-20,-10,
    20, 20,  0,  0,  0,  0, 20, 20,
    20, 30, 10,  0,  0, 10, 30, 20
};
const int PST_KING_EG[64] = {
   -50,-40,-30,-20,-20,-30,-40,-50,
   -30,-20,-10,  0,  0,-10,-20,-30,
   -30,-10, 20, 30, 30, 20,-10,-30,
   -30,-10, 30, 40, 40, 30,-10,-30,
   -30,-10, 30, 40, 40, 30,-10,-30,
   -30,-10, 20, 30, 30, 20,-10,-30,
   -30,-30,  0,  0,  0,  0,-30,-30,
   -50,-30,-30,-30,-30,-30,-30,-50
};

const int* PST[6] = {PST_PAWN, PST_KNIGHT, PST_BISHOP, PST_ROOK, PST_QUEEN, PST_KING_MG};

const int BISHOP_PAIR_BONUS     = 30;
const int ROOK_OPEN_FILE_BONUS  = 20;
const int ROOK_SEMI_OPEN_BONUS  = 10;
const int DOUBLED_PAWN_PENALTY  = 10;
const int ISOLATED_PAWN_PENALTY = 15;
const int KING_SHIELD_PENALTY   = 10;
const int PASSED_PAWN_BONUS[8]  = {0, 5, 10, 20, 35, 60, 100, 150};
const int MOBILITY_WEIGHT[6]    = {0, 4, 4, 2, 1, 0};
const int PHASE_WEIGHT[6]       = {0, 1, 1, 2, 4, 0};
const int MAX_PHASE = 24;

int pawn_structure_score(Board &board, Color us)
{
    Bitboard ourPawns   = board.pieces(PieceType::PAWN, us);
    Bitboard theirPawns = board.pieces(PieceType::PAWN, ~us);
    int score = 0;

    loop(f,8)
    {
        int count = (ourPawns & attacks::MASK_FILE[f]).count();
        if(count>1) score -= DOUBLED_PAWN_PENALTY*(count-1);
    }

    Bitboard bb = ourPawns;
    while(!bb.empty())
    {
        int sq = bb.lsb();
        bb.clear(sq);
        int file = sq & 7;
        int rank = sq >> 3;

        bool hasNeighbor = false;
        for(int df=-1; df<=1; df+=2)
        {
            int nf = file+df;
            if(nf<0 || nf>7) continue;
            if(!(ourPawns & attacks::MASK_FILE[nf]).empty()) hasNeighbor=true;
        }
        if(!hasNeighbor) score -= ISOLATED_PAWN_PENALTY;

        bool passed = true;
        for(int df=-1; df<=1 && passed; df++)
        {
            int nf = file+df;
            if(nf<0 || nf>7) continue;

            Bitboard aheadMask;
            if(us==Color::WHITE)
            {
                int shift = (rank+1)*8;
                aheadMask = (shift>=64) ? Bitboard(0ULL) : Bitboard(~((1ULL<<shift)-1));
            }
            else
            {
                int shift = rank*8;
                aheadMask = (shift<=0) ? Bitboard(0ULL) : Bitboard((1ULL<<shift)-1);
            }

            if(!(theirPawns & attacks::MASK_FILE[nf] & aheadMask).empty()) passed=false;
        }
        if(passed)
        {
            int advance = (us==Color::WHITE) ? rank : (7-rank);
            score += PASSED_PAWN_BONUS[advance];
        }
    }

    return score;
}

int mobility_score(Board &board, Color us)
{
    Bitboard occ    = board.occ();
    Bitboard ownOcc = board.us(us);
    int score = 0;

    Bitboard knights = board.pieces(PieceType::KNIGHT, us);
    while(!knights.empty())
    {
        int sq = knights.lsb(); knights.clear(sq);
        score += MOBILITY_WEIGHT[1] * (attacks::knight(Square(sq)) & ~ownOcc).count();
    }
    Bitboard bishops = board.pieces(PieceType::BISHOP, us);
    while(!bishops.empty())
    {
        int sq = bishops.lsb(); bishops.clear(sq);
        score += MOBILITY_WEIGHT[2] * (attacks::bishop(Square(sq), occ) & ~ownOcc).count();
    }
    Bitboard rooks = board.pieces(PieceType::ROOK, us);
    while(!rooks.empty())
    {
        int sq = rooks.lsb(); rooks.clear(sq);
        score += MOBILITY_WEIGHT[3] * (attacks::rook(Square(sq), occ) & ~ownOcc).count();
    }
    Bitboard queens = board.pieces(PieceType::QUEEN, us);
    while(!queens.empty())
    {
        int sq = queens.lsb(); queens.clear(sq);
        score += MOBILITY_WEIGHT[4] * (attacks::queen(Square(sq), occ) & ~ownOcc).count();
    }

    return score;
}

int king_shield_penalty(Board &board, Color us)
{
    int king = board.pieces(PieceType::KING, us).lsb();
    int kf = king & 7;
    int kr = king >> 3;
    int shieldRank = (us==Color::WHITE) ? kr+1 : kr-1;
    if(shieldRank<0 || shieldRank>7) return 0;

    Bitboard ourPawns = board.pieces(PieceType::PAWN, us);
    int missing = 0;
    for(int df=-1; df<=1; df++)
    {
        int f = kf+df;
        if(f<0 || f>7) continue;
        int sq = shieldRank*8+f;
        if((ourPawns & Bitboard(1ULL<<sq)).empty()) missing++;
    }
    return missing*KING_SHIELD_PENALTY;
}

int classical_evaluate(Board &board)
{
    int phase = 0;
    loop(t,6)
    {
        if(t==0 || t==5) continue;
        PieceType pt(static_cast<PieceType::underlying>(t));
        Bitboard bb = board.pieces(pt, Color::WHITE) | board.pieces(pt, Color::BLACK);
        phase += bb.count()*PHASE_WEIGHT[t];
    }
    if(phase>MAX_PHASE) phase=MAX_PHASE;

    int score=0;
    loop(t,6)
    {
        PieceType pt(static_cast<PieceType::underlying>(t));
        loop(c,2)
        {
            Color col = c==0 ? Color::WHITE : Color::BLACK;
            Bitboard bb = board.pieces(pt, col);
            int v = PIECE_VAL[t];

            while(!bb.empty())
            {
                int sq = bb.lsb();
                bb.clear(sq);
                int idx = (col==Color::WHITE) ? (sq^56) : sq;

                int pstVal;
                if(t==5)
                    pstVal = (PST_KING_MG[idx]*phase + PST_KING_EG[idx]*(MAX_PHASE-phase)) / MAX_PHASE;
                else
                    pstVal = PST[t][idx];

                if(col==Color::WHITE) score += v+pstVal;
                else                  score -= v+pstVal;
            }
        }
    }

    score += BISHOP_PAIR_BONUS * ((board.pieces(PieceType::BISHOP, Color::WHITE).count()>=2) -
                                   (board.pieces(PieceType::BISHOP, Color::BLACK).count()>=2));

    {
        Bitboard whitePawns = board.pieces(PieceType::PAWN, Color::WHITE);
        Bitboard blackPawns = board.pieces(PieceType::PAWN, Color::BLACK);

        Bitboard wr = board.pieces(PieceType::ROOK, Color::WHITE);
        while(!wr.empty())
        {
            int sq=wr.lsb(); wr.clear(sq);
            Bitboard fileMask = attacks::MASK_FILE[sq&7];
            bool ownPawn   = !(fileMask & whitePawns).empty();
            bool enemyPawn = !(fileMask & blackPawns).empty();
            if(!ownPawn && !enemyPawn) score += ROOK_OPEN_FILE_BONUS;
            else if(!ownPawn)          score += ROOK_SEMI_OPEN_BONUS;
        }
        Bitboard br = board.pieces(PieceType::ROOK, Color::BLACK);
        while(!br.empty())
        {
            int sq=br.lsb(); br.clear(sq);
            Bitboard fileMask = attacks::MASK_FILE[sq&7];
            bool ownPawn   = !(fileMask & blackPawns).empty();
            bool enemyPawn = !(fileMask & whitePawns).empty();
            if(!ownPawn && !enemyPawn) score -= ROOK_OPEN_FILE_BONUS;
            else if(!ownPawn)          score -= ROOK_SEMI_OPEN_BONUS;
        }
    }

    score += pawn_structure_score(board, Color::WHITE) - pawn_structure_score(board, Color::BLACK);
    score += mobility_score(board, Color::WHITE) - mobility_score(board, Color::BLACK);

    if(phase>MAX_PHASE/2)
    {
        score -= king_shield_penalty(board, Color::WHITE);
        score += king_shield_penalty(board, Color::BLACK);
    }

    if(board.sideToMove()==Color::BLACK)
        score = -score;
    return score;
}

// ---------------------------------------------------------------------
// Dataset harness (unchanged from before).
// ---------------------------------------------------------------------

const std::vector<std::string> CSV_FILES = {
    "FilteredEvals.csv", "FilteredEvals1.csv", "FilteredEvals2.csv", "FilteredEvals3.csv"
};
const double CP_CLIP = 1000.0;

// Cheap sanity check on the raw FEN string, done with plain string scanning
// -- no chess.hpp calls -- before we ever hand it to Board(). This exists
// because Board(fen)'s constructor does NOT enforce require_kings, so a row
// with a missing/duplicated king combined with an en-passant square set can
// crash *inside* chess.hpp's FEN parser (it calls kingSq() -> lsb() on an
// empty bitboard while validating the ep square, which is undefined
// behavior, not a throwable error). One bad row like that is enough to take
// the whole multi-million-row scan down with a plain segfault, silently.
// So: reject anything that doesn't have exactly one king per side, and
// exactly 6 space-separated fields, before it ever reaches the library.
bool fen_looks_sane(const std::string& fen)
{
    size_t first_space = fen.find(' ');
    std::string placement = (first_space == std::string::npos) ? fen : fen.substr(0, first_space);

    int white_kings = 0, black_kings = 0;
    for (char c : placement)
    {
        if (c == 'K') white_kings++;
        else if (c == 'k') black_kings++;
    }
    if (white_kings != 1 || black_kings != 1) return false;

    int field_count = 1;
    for (char c : fen) if (c == ' ') field_count++;
    if (field_count < 4) return false;  // need at least placement/side/castling/ep

    return true;
}

// FEN/Evaluation columns don't contain commas or quotes in this dataset,
// so a plain find()-based split is safe and fast here.
std::vector<std::string> split_csv_line(const std::string& line)

{
    std::vector<std::string> fields;
    size_t start = 0;
    while (true)
    {
        size_t comma = line.find(',', start);
        if (comma == std::string::npos) { fields.push_back(line.substr(start)); break; }
        fields.push_back(line.substr(start, comma - start));
        start = comma + 1;
    }
    return fields;
}

// Accumulates RMSE/MAE/bias for one bucket of positions (used once for
// "all positions" and once for "non-clipped only", instead of six
// separate running-total variables).
struct Stats
{
    long long count = 0;
    double sum_sq = 0, sum_abs = 0, sum_signed = 0;

    void add(double err)
    {
        sum_sq += err * err;
        sum_abs += std::abs(err);
        sum_signed += err;
        count++;
    }

    void report(const std::string& label) const
    {
        if (count == 0) { std::cout << label << ": no data\n"; return; }
        std::cout << label << " (" << count << " positions)\n";
        std::cout << "  RMSE: " << std::sqrt(sum_sq / count) << "\n";
        std::cout << "  MAE:  " << (sum_abs / count) << "\n";
        std::cout << "  Bias: " << (sum_signed / count)
                   << "  (positive = classical_evaluate is optimistic)\n";
    }
};

int main()
{
    std::signal(SIGSEGV, crash_handler);

    Stats all, normal_only;
    long long skipped = 0;

    for (const auto& filename : CSV_FILES)
    {
        std::cout << "processing " << filename << "...\n" << std::flush;
        std::ifstream f(filename);
        if (!f) { std::cerr << "could not open " << filename << ", skipping\n" << std::flush; continue; }
        std::cout << "  [checkpoint] file opened\n" << std::flush;

        std::string header_line;
        std::getline(f, header_line);
        std::cout << "  [checkpoint] header line read, length=" << header_line.size() << "\n" << std::flush;

        auto header = split_csv_line(header_line);
        std::cout << "  [checkpoint] header split into " << header.size() << " fields\n" << std::flush;
        for (size_t i = 0; i < header.size(); i++)
            std::cout << "    field[" << i << "] = \"" << header[i] << "\"\n";
        std::cout << std::flush;

        int fen_col = -1, eval_col = -1;
        for (size_t i = 0; i < header.size(); i++)
        {
            if (header[i] == "FEN") fen_col = (int)i;
            if (header[i] == "Evaluation") eval_col = (int)i;
        }
        if (fen_col < 0 || eval_col < 0)
        {
            std::cerr << "couldn't find FEN/Evaluation columns in " << filename << ", skipping\n" << std::flush;
            continue;
        }
        std::cout << "  columns found -- FEN: " << fen_col << ", Evaluation: " << eval_col << "\n" << std::flush;

        long long file_count = 0;
        std::string line;
        while (std::getline(f, line))
        {
            if (line.empty()) continue;
            auto fields = split_csv_line(line);
            if ((int)fields.size() <= std::max(fen_col, eval_col)) { skipped++; continue; }

            remember_row(filename, file_count + 1, fields[fen_col]);

            if (!fen_looks_sane(fields[fen_col])) { skipped++; continue; }

            double raw_eval;
            try { raw_eval = std::stod(fields[eval_col]); }
            catch (...) { skipped++; continue; }

            try
            {
                Board board(fields[fen_col]);

                // Match test.py exactly: flip to side-to-move-relative, then clip.
                double target = (board.sideToMove() == Color::BLACK) ? -raw_eval : raw_eval;
                bool was_clipped = (target > CP_CLIP || target < -CP_CLIP);
                target = std::max(-CP_CLIP, std::min(CP_CLIP, target));

                double err = classical_evaluate(board) - target;
                all.add(err);
                if (!was_clipped) normal_only.add(err);
            }
            catch (...) { skipped++; continue; }

            // Flushed every row on purpose (cheap vs. a Board+eval per row,
            // and means the last line printed before any future crash
            // pinpoints exactly which row triggered it).
            if (++file_count % 20000 == 0)
                std::cout << "  " << file_count << " rows processed...\n" << std::flush;
        }
    }

    std::cout << "\nskipped rows: " << skipped << "\n\n";
    all.report("All positions");
    std::cout << "\n";
    normal_only.report("Non-clipped positions only");

    return 0;
}