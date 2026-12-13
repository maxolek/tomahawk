#ifndef SEARCHER_H
#define SEARCHER_H

#include "search_limits.h"
#include "helpers.h"
#include "search_stats.h"
#include "timer.h"
#include "nnue.h"
#include "tt.h"
#include "movegen.h"

class Engine;
class NNUE;
class MoveGenerator;

// ---- search constants ----
struct SearchParams {
    // pruning
    int   DELTA_PRUNE_THRESHOLD             = 1'000;
    int   SEE_PRUNE_THRESHOLD               = -50;
    int   REVERSE_FUTILITY_PRUNE_THRESHOLD  = 150;
    int   FUTILITY_PRUNE_MARGIN             = 100;
    int   FUTILITY_PRUNE_MOVE_THRESHOLD     = 5;
    // aspiration windows
    int   ASPIRATION_WINDOW      = 50;
    int   ASPIRATION_START_DEPTH = 6;
    int   ASPIRATION_DEPTH_SCALE = 10;
    float ASPIRATION_RESEARCH_SCALE = 2.0f;
    // positional
    int   DRAW_EVAL              = 0;
    int   CONTEMPT               = 0;
    // reductions
    //int   R_IID                  = 0.5f;     // internal iterative deepening (float = divide, int = subtract)
    int   IID_DEPTH_THRESHOLD    = 6;       // iid start depth (>=6  is standard)
    int   R_NMP                  = 3;      // null-move pruning
    float R_LMR_CONST            = 0.99f;  // late move reductions 
    float R_LMR_DENOM            = 3.14f;  //   = const + [log(depth) * log(move_order)] / denom
    int   LMR_MOVE_ORDER_THRESHOLD = 3; // minimum move order # to start using LMR
    int   LMR_DEPTH_THRESHOLD    = 3; // max search depth where LMR doesnt trigger
};

// ---- move ordering priorities ----
struct MoveScores {
    int TT_BASE       =  10'000'000;
    int PV_BASE       =   9'000'000;
    int PROMO_BASE    =   8'500'000;
    int GOOD_CAP_BASE =   8'000'000;
    int KILLER_BASE   =   7'000'000;
    int QUIET_BASE    =           0;
    int BAD_CAP_BASE  =  -1'000'000;
};

struct RootMoveScores {
    // Previous iteration information dominates
    int PV_BASE        = 10'000'000;
    int TT_BASE        =  9'000'000;
    // Tactical tiebreakers (else return eval)
    int PROMO_BASE     = 200;
    int GOOD_CAP_BASE  = 100;
    int BAD_CAP_BASE   = -100;
    // Quiet moves use previous scores/history as tiebreakers
    int QUIET_BASE     = 0;
};

constexpr int pieceValues[6] = {100, 300, 330, 500, 900, 10000}; 
/*
constexpr int CORRECTION_HISTORY_SIZE = 16384; // power of 2
constexpr int CORRECTION_HISTORY_GRAIN = 256;
constexpr int CORRECTION_HISTORY_LIMIT = CORRECTION_HISTORY_GRAIN * 32;
constexpr int PAWN_HISTORY_SIZE = 512; // power of 2

inline int pawn_structure(const Board& b) { return b.pawn_key & (PAWN_HISTORY_SIZE - 1); }
inline int correction_pawn_structure(const Board& b) { return b.pawn_key & (CORRECTION_HISTORY_SIZE - 1); }

// exponential moving average
inline void update_correction_history(const Board& b, int static_eval, int search_eval,
                              const int depth, const int16_t table[2][CORRECTION_HISTORY_SIZE]) {
    int16_t& entry = table[b.move_color][correction_pawn_structure(b)];
    const int scaled_diff = (search_eval - static_eval) * CORRECTION_HISTORY_GRAIN;
    const int new_weight = std::min(depth*depth + 2*depth + 1, 128);

    entry = (entry*(CORRECTION_HISTORY_LIMIT - new_weight) + scaled_diff*new_weight) / CORRECTION_HISTORY_LIMIT;
    entry =  std::clamp(entry, -CORRECTION_HISTORY_LIMIT, CORRECTION_HISTORY_LIMIT);
}
inline int adjust_eval_with_correction_history(const Board& b, const int static_eval
                                                const int16_t table[2][CORRECTION_HISTORY_SIZE]) {
    const int16_t entry = table[b.move_color][correction_pawn_structure(b)];
    return std::clamp(static_eval + entry / CORRECTION_HISTORY_GRAIN, -MATE_SCORE+1, MATE_SCORE-1);
}

// history gravity
inline void update_correction_history(const Board& b, int static_eval, int search_eval,
                                        const int depth, const int table[2][CORRECTION_HISTORY]) {
    int16_t& entry = table[b.move_color][correction_pawn_structure(b)];
    const int bonus = std::clamp((search_eval - static_eval) * depth/8,
                                -CORRECTION_HISTORY_LIMIT/4, CORRECTION_HISTORY_LIMIT/4);
    entry = static_cast<int16_t>(entry + bonus - entry*std::abs(bonus)/CORRECTION_HISTORY_LIMIT);                                  
}
inline int adjust_eval_with_correction_history(const Board& b, int static_eval, 
                                            const int table[2][CORRECTION_HISTORY_SIZE]) {
    int cv = table[b.move_color][correction_pawn_structure(b)];
    return std::clamp(static_eval + 66*cv/512, -31743, 31743); // stockfish tuned values                                 
}
*/

class Searcher {
public:
    // ------------------------------- VARS -------------------------------
    long long repetition_taint_hits = 0;

    // Object-owned state
    //Engine& engine;
    MoveGenerator& movegen; // = engine.movegen
    Board& board; //= engine.search_board;
    NNUE& nnue; // = engine.nnue;
    AccumulatorStack& acc; // = engine.nnue->acc_state (this threads NNUE state)
    TranspositionTable& tt; // = engine.tt

    // nodes searched by this searcher in the current search (drives root move ordering)
    // engine sums them over threads for reporting
    uint64_t nodes = 0;
    // the main thread reports and logs; helper threads only feed the shared TT
    bool is_main = true;

    SearchParams params;
    RootMoveScores root_scores;
    MoveScores move_scores;

    // iteration-local eval table
    uint64_t node_count_table[1 << 16];   // keyed by Move.Value()
    void store_last_node_counts(const SearchResult& res); // fill node_count_table
    uint64_t get_node_count(Move m) const; // retrieve from table

    bool stop = false;

    Move killerMoves[MAX_DEPTH][2] = {};
    int historyHeuristic[12][64] = {};
    //int16_t pawnCorrectionHistory[2][CORRECTION_HISTORY_SIZE] = {};

    std::vector<Move> best_line;
    std::vector<Move> best_quiescence_line;

    // ------------------------------- FUNCS -------------------------------

    Searcher(Board& b, MoveGenerator& mg, NNUE& nn, AccumulatorStack& stack, TranspositionTable& _tt) 
        : movegen(mg),
          board(b),
          nnue(nn),
          acc(stack),
          tt(_tt) {}

    // ------------------------------- Main Search -------------------------------
    SearchResult iterativeDeepening(
        Move first_moves[MAX_MOVES],
        int move_count,
        SearchLimits limits
    );
    
    SearchResult search(
        RootMove root_moves[MAX_MOVES],
        int move_count,
        int depth,
        SearchLimits& limits,
        std::vector<Move>& previousPV,
        int previousEval
    );

    // --------------------------- Negamax & Quiescence --------------------------
    int negamax(
        int depth,
        int alpha,
        int beta,
        PV& pv,
        std::vector<Move>& previousPV,
        SearchLimits& limits,
        int ply,
        bool can_nmp,
        bool& tainted
    );

    int quiescence(
        int alpha,
        int beta,
        PV& pv,
        SearchLimits& limits,
        int ply,
        int depth,
        int search_depth,
        bool& tainted
    );

    // ------------------------------- Ordering & Scoring -------------------------------
    int rootMoveScore(
        const Move& move, 
        const Move& ttMove, 
        const Move& pvMove
    );
    
    int moveScore(
        const Move& move,
        const Board& board,
        int ply,
        const Move& ttMove,
        const std::vector<Move>& previousPV
    );

    void orderedMoves(
        Move moves[MAX_MOVES],
        int count,
        const Board& board,
        int ply,
        const Move ttMove,
        const std::vector<Move>& previousPV
    );

    int generateAndOrderMoves(
        Move moves[MAX_MOVES],
        int ply,
        const Move ttMove,
        const std::vector<Move>& previousPV
    );

    // ------------------------------- PV / pruning / helpers -------------------------------
    void updatePV(
        std::vector<Move>& pv, 
        const Move& move, 
        const std::vector<Move>& childPV
    );

    bool shouldPrune(
        Move& move,
        int standPat,
        int alpha,
        int search_depth,
        int ply
    );

    // ------------------------------- Static Exchange Evaluation (SEE) -------------------------------

    int SEE(
        const Board& board,
        const Move& move
    );

    U64 attackersTo(
        const Board& board,
        int square,
        bool white,
        U64 occ
    );


    // -------------------------------- Search Reduction Parameters ----------------------------
    int R_lmr(
        int depth, 
        int move_order
    );

   
    // ----- nnue helpers -----
    // NNUE score of the current position (side to move's perspective)
    int evaluate_position();
#ifdef VERIFY_NNUE
    // verification builds: compare incremental accumulators with a full rebuild
    void verify_accumulators(const Move& move);
#endif
    bool update_kings(const bool& is_king_move, const Move& move);
    // prefetch_tt: the child will probe the TT (it is a negamax node with depth > 0)
    void perform_move(Board& board, const Move& move, const bool update_kings, const bool prefetch_tt = false);
    void perform_unmove(Board& board, const Move& move, const bool update_kings);

private:
    void extractTTLine(PV& pv);
};

#endif // SEARCHER_H
