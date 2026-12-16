#include <searcher.h>
#include <limits>
#include <cstring>
#include <cassert>
#include <algorithm>
#include <iostream>

// search statistics, one record per thread (declared in search_stats.h)
thread_local SearchStats g_stats{};

// ============================================================================
// Construction / small helpers
// ============================================================================

void Searcher::updatePV(std::vector<Move>& pv, const Move& move, const std::vector<Move>& childPV) {
    pv.clear();
    pv.push_back(move);
    pv.insert(pv.end(), childPV.begin(), childPV.end());
}

void Searcher::extractTTLine(PV& pv) {
    pv.clear();
    Move line[PV::MAX_LEN];
    int line_length = 0;

    while (line_length < PV::MAX_LEN) {
        if (board.currentGameState.fiftyMoveCounter >= 100 || board.isThreefold())
            break;

        const TTEntry entry = tt.probe(board.zobrist_hash);
        if (entry.key != board.zobrist_hash || entry.depth <= 0)
            break;

        const Move tt_move(entry.bestMove);
        if (tt_move.IsNull())
            break;

        // A matching full Zobrist key identifies the position; stored TT moves
        // came from legal move generation, so don't regenerate moves to validate.
        line[line_length++] = tt_move;
        board.MakeMove(tt_move);
    }

    for (int i = line_length - 1; i >= 0; --i)
        board.UnmakeMove(line[i]);
    for (int i = 0; i < line_length; ++i)
        pv.moves[pv.length++] = line[i].Value();
}

// leaf node pruning
bool Searcher::shouldPrune(Move& move, int standPat, int alpha, [[maybe_unused]] int search_depth, [[maybe_unused]] int ply) {
    const int captured = board.getCapturedPiece(move.TargetSquare());
    const bool is_promo = move.IsPromotion();
    const bool in_check = board.is_in_check;

    
    if (captured != -1 
        && !is_promo
        && !in_check
    ) {
        // see pruning (bad captures ... excl promo and checks)
        int seeGain = SEE(board, move);
        if (seeGain < params.SEE_PRUNE_THRESHOLD) {
            #if defined(DEV) || defined(STATS)
                STATS_SEE_PRUNE(search_depth, ply);
            #endif
            return true;
        }

        // delta purning (quiet moves that wont raise alpha anyway)
        if (standPat + params.DELTA_PRUNE_THRESHOLD < alpha) {
            #if defined(DEV) || defined(STATS)
                STATS_DELTA_PRUNE(search_depth, ply);
            #endif
            return true;
        }
    }

    return false;
}

// ============================================================================
// Static Exchange Evaluation (SEE) 
// ============================================================================

int Searcher::SEE(const Board& boardRef, const Move& move) {
    #if defined(DEV) || defined(TIMING)
        ScopedTimer timer(T_SEE);
    #endif

    int sq = move.TargetSquare();
    int from = move.StartSquare();

    int moverPt12 = boardRef.sqToPiece[from];
    int capturedPt12 = boardRef.sqToPiece[sq];

    if (moverPt12 == -1 || capturedPt12 == -1) return 0; // sanity: only captures

    auto pieceType  = [](int pt12){ return pt12 % 6; };
    auto pieceColor = [](int pt12){ return pt12 / 6; };
    auto valOf      = [&](int pt){ return pieceValues[pt]; };

    int moverColor = pieceColor(moverPt12);

    // Gain stack
    int gain[64];
    int d = 0;
    gain[d++] = valOf(pieceType(capturedPt12));

    // Side to move for recapture
    int stm = 1 - moverColor;

    // Used attackers mask
    U64 used = (1ULL << from);

    // Track current target piece
    int targetPt12 = moverPt12;

    // Compute attackers for a side
    auto computeAttackers = [&](int side) -> U64 {
        U64 attackers = 0ULL;
        U64 occ = boardRef.colorBitboards[0] | boardRef.colorBitboards[1];
        U64 color_bb = boardRef.colorBitboards[side];

        for (int pt = 0; pt < 6; ++pt) {
            U64 bb = boardRef.pieceBitboards[pt] & color_bb & ~used;
            while (bb) {
                int sqFrom = getLSB(bb);
                bb &= bb - 1;

                if (sqFrom < 0 || sqFrom >= 64) continue; 
                int pt12 = boardRef.sqToPiece[sqFrom];
                if (pt12 == -1) continue;

                switch (pt) {
                    case pawn:
                        if (PrecomputedMoveData::fullPawnAttacks[sq][1 - side] & (1ULL << sqFrom))
                            attackers |= 1ULL << sqFrom;
                        break;
                    case knight:
                        if (PrecomputedMoveData::blankKnightAttacks[sqFrom] & (1ULL << sq))
                            attackers |= 1ULL << sqFrom;
                        break;
                    case bishop:
                        if (Magics::bishopAttacks(sqFrom, occ) & (1ULL << sq))
                            attackers |= 1ULL << sqFrom;
                        break;
                    case rook:
                        if (Magics::rookAttacks(sqFrom, occ) & (1ULL << sq))
                            attackers |= 1ULL << sqFrom;
                        break;
                    case queen:
                        if ((Magics::bishopAttacks(sqFrom, occ) | Magics::rookAttacks(sqFrom, occ)) & (1ULL << sq))
                            attackers |= 1ULL << sqFrom;
                        break;
                    case king:
                        if (PrecomputedMoveData::blankKingAttacks[sqFrom] & (1ULL << sq))
                            attackers |= 1ULL << sqFrom;
                        break;
                }
            }
        }

        return attackers;
    };

    U64 attackers[2] = {computeAttackers(0), computeAttackers(1)};

    auto pickLVA = [&](int side, int& fromOut) -> bool {
        U64 cand = attackers[side] & ~used;
        if (!cand) return false;

        int bestSq = -1;
        int bestVal = INT_MAX;
        while (cand) {
            int sqFrom = getLSB(cand);
            cand &= cand - 1;
            if (sqFrom < 0 || sqFrom >= 64) continue;

            int pt12 = boardRef.sqToPiece[sqFrom];
            if (pt12 == -1) continue;

            int v = valOf(pieceType(pt12));
            if (v < bestVal) { bestVal = v; bestSq = sqFrom; }
        }

        if (bestSq == -1) return false;
        fromOut = bestSq;
        return true;
    };

    while (true) {
        int fromAtt = -1;
        if (!pickLVA(stm, fromAtt)) break;

        int attackerPt12 = boardRef.sqToPiece[fromAtt];
        if (attackerPt12 == -1) break;

        int victimVal   = valOf(pieceType(targetPt12));

        gain[d] = victimVal - gain[d-1]; // recapture
        ++d;

        used |= 1ULL << fromAtt;
        targetPt12 = attackerPt12;

        // recompute attackers for next side
        attackers[0] = computeAttackers(0);
        attackers[1] = computeAttackers(1);

        stm ^= 1; // switch side
    }

    // Backtrack for conservative score
    while (--d > 0) gain[d-1] = -std::max(gain[d], -gain[d-1]);

    return gain[0];
}


U64 Searcher::attackersTo(const Board& boardRef, int sq, bool white, U64 occ) {
    U64 attackers = 0ULL;
    U64 color = white ? boardRef.colorBitboards[0] : boardRef.colorBitboards[1];

    // Pawns
    U64 pawns = boardRef.pieceBitboards[pawn] & color;
    if (white) {
        // Which white pawns can capture on sq? Check squares one rank below
        // Use precomputed pawn attacks from white pawns
        attackers |= pawns & PrecomputedMoveData::fullPawnAttacks[sq][0]; // 0 = white pawns
    } else {
        attackers |= pawns & PrecomputedMoveData::fullPawnAttacks[sq][1]; // 1 = black pawns
    }

    // Knights
    attackers |= (color & boardRef.pieceBitboards[knight]) & PrecomputedMoveData::blankKnightAttacks[sq];

    // Kings
    attackers |= (color & boardRef.pieceBitboards[king]) & PrecomputedMoveData::blankKingAttacks[sq];

    // Sliders
    U64 bishop_sliders = (color & boardRef.pieceBitboards[bishop]) | (color & boardRef.pieceBitboards[queen]);
    U64 rook_sliders   = (color & boardRef.pieceBitboards[rook])   | (color & boardRef.pieceBitboards[queen]);

    attackers |= bishop_sliders & Magics::bishopAttacks(sq, occ);
    attackers |= rook_sliders   & Magics::rookAttacks(sq, occ);

    return attackers;
}

// ============================================================================
// ROOT EVAL STORAGE
// ============================================================================

void Searcher::store_last_node_counts(const SearchResult& res) {
    // clear table
    std::fill(std::begin(node_count_table), std::end(node_count_table), 0);

    // write moves/evals from last depth
    for (int i = 0; i < res.root_count; ++i) {
        node_count_table[res.root_moves[i].move.Value()] = res.root_moves[i].nodes;
    }
}

inline uint64_t Searcher::get_node_count(Move m) const {
    return node_count_table[m.Value()];
}


// ============================================================================
// MOVE ORDERING
// ============================================================================

int Searcher::rootMoveScore(const Move& move, const Move& ttMove, const Move& pvMove) {
    int64_t score = 0;

    if (Move::SameMove(move, pvMove))
        score += root_scores.PV_BASE;

    if (Move::SameMove(move, ttMove))
        score += root_scores.TT_BASE;

    // Keep the ordering score representable even after very large searches.
    score += static_cast<int>(std::min<uint64_t>(get_node_count(move), INT_MAX));

    if (move.IsPromotion())
        score += root_scores.PROMO_BASE;

    int see_score = SEE(board, move);
    if (see_score > 0)
        score += root_scores.GOOD_CAP_BASE;
    else 
        score += root_scores.BAD_CAP_BASE;

    return static_cast<int>(std::min<int64_t>(score, INT_MAX));
}

int Searcher::moveScore(const Move& move, const Board& boardRef,
                        int ply, const Move& ttMove, const std::vector<Move>& previousPV) {
    int seeScore;
    int oppValue;

    // TT + PV
    if (Move::SameMove(ttMove, move)) return move_scores.TT_BASE;
    if (ply < (int)previousPV.size() && Move::SameMove(move, previousPV[(size_t)ply])) return move_scores.PV_BASE;

    // promotions
    if (move.IsPromotion()) {
        int promoBonus = 0;
        switch (move.PromotionPieceType()) {
            case queen:  promoBonus = 900; break;
            case knight: promoBonus = 300; break;
            case rook:   promoBonus = 100; break;
            case bishop: promoBonus = 100; break;
        }
        if (boardRef.getCapturedPiece(move.TargetSquare()) != -1) {
            oppValue = boardRef.getMovedPiece(move.TargetSquare());
            return move_scores.PROMO_BASE + promoBonus + oppValue;
        }
        return move_scores.PROMO_BASE + promoBonus;
    }

    // captures (scored via SEE or MVVLVA)
    int captured = boardRef.getCapturedPiece(move.TargetSquare());
    if (captured != -1) {
        // SEE
        seeScore = SEE(boardRef, move);
        return seeScore >= 0 ? move_scores.GOOD_CAP_BASE + seeScore : move_scores.BAD_CAP_BASE + seeScore;
        // MVVLVA
        //int attacker = board.getMovedPiece(move.StartSquare());
        //int victim = board.getMovedPiece(move.TargetSquare());
        //return 100000 + 10 * victim - attacker;
    }

    // killer moves
    if (Move::SameMove(killerMoves[ply][0], move)) return move_scores.KILLER_BASE;
    if (Move::SameMove(killerMoves[ply][1], move)) return move_scores.KILLER_BASE - 1;

    // quiet moves (history heuristic)
    int piece = boardRef.getMovedPiece(move.StartSquare());
    int sidePiece = boardRef.is_white_move ? piece : piece + 6;

    return move_scores.QUIET_BASE + historyHeuristic[sidePiece][move.TargetSquare()] / 16;
}

/*
int Searcher::qmoveScore(const Move& move, const Board& boardRef,
                        const Move& ttMove, const bool inCheck) {
    // 1. promotions
    // 2. captures (SEE)
    // when in check
    // 3. block (LVA)
    // 4. king evasions
    int seeScore;

    // ** TT move first always **
    if (Move::SameMove(ttMove, move)) return move_scores.TT_BASE;

    // promotions
    if (move.IsPromotion()) {
        int promoBonus = 0;
        switch (move.PromotionPieceType()) {
            case queen:  promoBonus = 900; break;
            case knight: promoBonus = 300; break;
            case rook:   promoBonus = 100; break;
            case bishop: promoBonus = 100; break;
        }
        if (boardRef.getCapturedPiece(move.TargetSquare()) != -1) 
            return move_scores.PROMO_BASE + move_scores.GOOD_CAP_BASE + promoBonus;
        return move_scores.PROMO_BASE + promoBonus;
    }

    // captures (scored via SEE or MVVLVA)
    int captured = boardRef.getCapturedPiece(move.TargetSquare());
    if (captured != -1) {
        // SEE
        seeScore = SEE(boardRef, move);
        return seeScore >= 0 ? move_scores.GOOD_CAP_BASE + seeScore : move_scores.BAD_CAP_BASE + seeScore;
        // MVVLVA
        //int attacker = board.getMovedPiece(move.StartSquare());
        //int victim = board.getMovedPiece(move.TargetSquare());
        //return 100000 + 10 * victim - attacker;
    }

    // block (LVA)
    // handles evasions since king value is an extrema
    int blocker = boardRef.getMovedPiece(move.StartSquare());
    return move_scores.QUIET_BASE - pieceValues[blocker];
}
*/

void Searcher::orderedMoves(Move moves[MAX_MOVES], int count,
                            const Board& boardRef, int ply, 
                            const Move ttMove, const std::vector<Move>& previousPV) {
    
    #if defined(DEV) || defined(TIMING)
        ScopedTimer timer(T_SCORE_ORDER);
    #endif
    // sorting
    std::pair<int, Move> scored[MAX_MOVES];
    for (int i = 0; i < count; ++i)
        scored[i] = {moveScore(moves[i], boardRef, ply, ttMove, previousPV), moves[i]};

    std::sort(scored, scored + count,
              [](const auto& a, const auto& b) { return a.first > b.first; });

    for (int i = 0; i < count; ++i) moves[i] = scored[i].second;
}

int Searcher::generateAndOrderMoves(Move moves[MAX_MOVES], int ply, const Move ttMove, const std::vector<Move>& previousPV) {
    int count = movegen.generateMoves(board, false); // the bool flag for captures-only or not — adapt if signature differs
    std::copy_n(movegen.moves, count, moves);

    orderedMoves(moves, count, board, ply, ttMove, previousPV);
    
    return count;
}

// ============================================================================
// NNUE evaluation / verification
// ============================================================================

// NNUE score of the current position from the side to move's perspective.
inline int Searcher::evaluate_position() {
    const U64 occ = board.colorBitboards[0] | board.colorBitboards[1];
#ifdef SMALL_NET
    const int eval = nnue.eval_screlu_simd(acc, board.is_white_move, occ);
#else
    const int eval = nnue.eval_simd(acc, board.is_white_move, occ);
#endif

#ifdef VERIFY_NNUE
#ifdef SMALL_NET
    const int reference = nnue.eval_screlu(acc, board.is_white_move, occ);
#else
    const int reference = nnue.evaluate(acc, board.is_white_move, occ);
#endif
    if (eval != reference) {
        std::cout << "info string NNUE VERIFY FAILED: eval " << eval << " != reference " << reference
                  << " fen " << board.getBoardFEN() << std::endl;
        std::_Exit(3);
    }
#endif

    return eval;
}

#ifdef VERIFY_NNUE
// Verification builds: the incrementally updated accumulators must equal a full
// rebuild after every move made in search.
void Searcher::verify_accumulators(const Move& move) {
    const AccumulatorStack::Pair incremental = acc.entries[static_cast<size_t>(acc.ply)];
    nnue.build_halfka_accumulators(acc, board);
    const AccumulatorStack::Pair& full = acc.entries[static_cast<size_t>(acc.ply)];
    if (std::memcmp(incremental.acc[0].vals, full.acc[0].vals, sizeof(full.acc[0].vals)) != 0 ||
        std::memcmp(incremental.acc[1].vals, full.acc[1].vals, sizeof(full.acc[1].vals)) != 0) {
        std::cout << "info string NNUE VERIFY FAILED: accumulator mismatch after " << move.uci()
                  << " fen " << board.getBoardFEN() << std::endl;
        std::_Exit(3);
    }
}
#endif

// ============================================================================
// QUIESCENCE SEARCH
// ============================================================================

int Searcher::quiescence(int alpha, int beta, PV& pv, SearchLimits& limits, int ply, int depth, int search_depth, bool& tainted) {
    pv.clear();
    g_stats.max_seldepth = std::max(g_stats.max_seldepth, ply);
    if (limits.poll_out_of_time()) return alpha;
    #if defined(DEV) || defined(STATS)
        STATS_QNODE(search_depth, ply); 
    #endif 
    nodes++;
    tainted = false;

    // draw detection
    if (board.isThreefold() || board.currentGameState.fiftyMoveCounter >= 100) {
        //tt.store(board.zobrist_hash, depth, ply, 0, EXACT, Move::NullMove());
        //repetition_taint_hits++;
        return params.DRAW_EVAL;
    }


    // --- TT probe ---
    /*
    TTEntry* ttEntry = tt.probe(board.zobrist_hash);
    if (ttEntry && ttEntry.key == board.zobrist_hash) {
        STATS_TT_HIT(search_depth, ply);
        int ttScore = ttEntry.eval;

        if (ttEntry.flag == EXACT) return ttEntry.eval;
        else if (ttEntry.flag == UPPERBOUND && ttEntry.eval <= alpha) return ttScore;
        else if (ttEntry.flag == LOWERBOUND && ttEntry.eval >= beta)  return ttScore;

        //if (alpha >= beta) return ttEntry.eval;
    }
    */

    // Use incremental NNUE output (accumulators must be kept in sync)
    //boardallGameMoves.back().PrintMove();
    const bool in_check = board.is_in_check;
    int standPat = in_check ? -MATE_SCORE : evaluate_position();
    //int updatedPat = apply_correction_history(board, standPat);
    //int standPat = nnue.eval_screlu_simd(board.is_white_move, (board.colorBitboards[0] | board.colorBitboards[1]));
    //int standPat = nnue.evaluate(board.is_white_move, (board.colorBitboards[0] | board.colorBitboards[1]));
    if (!in_check) {
        if (standPat >= beta) return standPat;
        if (standPat > alpha) alpha = standPat;
    }

    //return standPat;

    // generate only captures/promotions 
    int count = movegen.generateMoves(board, true);
    Move moves[MAX_MOVES];
    if (count == 0) {
        if (board.is_in_check) { return -MATE_SCORE + ply; }
        return standPat;
    }
    std::copy_n(movegen.moves, count, moves);

    int bestEval = in_check ? -MATE_SCORE : standPat;
    Move bestMove = Move::NullMove();
    bool is_king_move = false;
    bool build_accums = false;
    bool child_tainted = false;

    for (int i = 0; i < count; i++) {
        if (limits.poll_out_of_time()) break;

        Move m = moves[i];
        if (shouldPrune(m, standPat, alpha, search_depth, ply)) continue;
        is_king_move = board.getMovedPiece(m.StartSquare()) == king;
        build_accums = update_kings(is_king_move, m);

        // Apply NNUE incremental update then board move
        perform_move(board, m, build_accums);

        int score; PV childPV;
        score = -quiescence(-beta, -alpha, childPV, limits, ply+1, depth, search_depth, child_tainted);

        // Undo board & NNUE (capture before must be reconstructed from states)
        perform_unmove(board, m, build_accums);

        if (score >= beta) {
            pv.set(m, childPV);
            #if defined(DEV) || defined(STATS)
                STATS_FAILHIGH(search_depth, ply, i);
            #endif
            return score; 
        }
        if (score > bestEval) {
            bestEval = score;
            bestMove = m;
            alpha = std::max(alpha, score);
            pv.set(m, childPV);
            tainted = child_tainted;
        }
    }

    // store best capture or draw
    //tt.store(board.zobrist_hash, depth, ply, bestEval, EXACT, bestMove);
    //STATS_TT_STORE(search_depth, search_depth);

    return bestEval;
}

// ============================================================================
// NEGAMAX SEARCH
// ============================================================================

int Searcher::negamax(int depth, int alpha, int beta, PV& pv,
                      std::vector<Move>& previousPV, SearchLimits& limits, int ply, 
                      bool can_nmp, bool& tainted) {
    pv.clear();
    g_stats.max_seldepth = std::max(g_stats.max_seldepth, ply);
    if (limits.poll_out_of_time()) return alpha;
    #if defined(DEV) || defined(STATS)
        STATS_NODE(depth+ply, ply); // track node per depth
    #endif
    nodes++;
    int  f_prune = 0; // flag for futility pruning
    bool is_king_move = false;
    bool build_accums = false;
    tainted = false;

    // --- end of search conditions ---

    if (board.isThreefold() || board.currentGameState.fiftyMoveCounter >= 100) {
        //tt.store(board.zobrist_hash, depth, ply, 0, EXACT, Move::NullMove());
        //repetition_taint_hits++;
        tainted = true;
        return params.DRAW_EVAL;
    }

    if (depth <= 0) {
        return quiescence(alpha, beta, pv, limits, ply, depth, ply, tainted);
    }

    // --- TT probe ---

    int alphaOrig = alpha;
    TTEntry ttEntry = tt.probe(board.zobrist_hash);
    Move ttMove = Move::NullMove();

    if (ttEntry.key == board.zobrist_hash) {
        #if defined(DEV) || defined(STATS)
            STATS_TT_HIT(depth+ply, ply);
        #endif
        // grab move for move ordering
        ttMove = ttEntry.bestMove;

        // return score if tt-move's search depth is >= than current search depth
        if (ttEntry.depth >= depth) {
            #if defined(DEV) || defined(STATS)
                STATS_TT_RETURN(depth+ply, ply);
            #endif 

            int ttScore = ttEntry.eval;
            if (ttEntry.flag == EXACT) {
                extractTTLine(pv);
                return ttScore;
            }
            else if (ttEntry.flag == UPPERBOUND && ttScore <= alpha) {
                extractTTLine(pv);
                return ttScore;
            }
            else if (ttEntry.flag == LOWERBOUND && ttScore >= beta) {
                extractTTLine(pv);
                return ttScore;
            }
        }
    } 

    // static eval only feeds RFP, NMP, and futility pruning 
    // all of which are disabled in check, so compute after TT cutoff and skip when in check
    const int static_eval = board.is_in_check ? -MATE_SCORE : evaluate_position();
    //const int updated_eval = apply_correction_history(board, static_eval);

    // --- internal iterative deepening ---
    // no usable TT move, PV node, enough depth to bother
    // run reduced search to replace TT move
    /*
    if (ttMove.IsNull() && depth >= params.IID_DEPTH_THRESHOLD) {
        #if defined(DEV) || defined(STATS)
            STATS_IID(depth+ply, ply);
        #endif 
        PV iidPV;

        // no flip in negamax func call cause we are not making a move yet (+ dont save eval)
        // currently, scaled reduction
        negamax(depth * params.R_IID, alpha, beta, iidPV, previousPV, limits, ply, can_nmp);
        
        ttEntry = tt.probe(board.zobrist_hash);
        if (ttEntry && ttEntry.key == board.zobrist_hash) {
            ttMove = ttEntry.bestMove;
        }
    }
    */

    // ---------------------------------------------------
    // reverse futility pruning (aka static null move pruning)
    // ---------------------------------------------------
    // at pre-frontier nodes (2nd-parent of leaf node)
    // skip the move loop if static eval > beta+margin
    // similar to NMP but no search, just a fail-high
    if (
        depth < 3
        && !(beta-alpha>1)
        && !board.is_in_check
        && beta < MATE_SCORE - 100
    ) {
        int eval_margin = depth * params.REVERSE_FUTILITY_PRUNE_THRESHOLD;

        if (static_eval - eval_margin >= beta) {
            #if defined(DEV) || defined(STATS)
                STATS_RFP(depth+ply, ply);
            #endif 
            // padded score prevents overestimating unexpected tactical replies
            return static_eval - eval_margin; 
        }
    }

    // -----------------------------
    // Null Move Pruning
    // -----------------------------
    // making a move is almost always better than passing
    // so we pass the move (null move) and perform a null-window search with reduced depth around beta
    // if the null move fails high then we can assume the best move will also fail high
    // certain position restrictions must be used for the assumptions to hold
    if ( 
        // depth condition
        (depth - params.R_NMP > 0)
        &&
        // 2x null-moves not allowed
        can_nmp
        && 
        // board conditions (not in-check .. not pawn-endgame)
        !(
            board.is_in_check 
            || board.pawn_endgame 
        )
        && 
        // static eval > beta (use cached if available)
        (static_eval > beta)
    ) {
        #if defined(DEV) || defined(TIMING)
            ScopedTimer timer(T_NMP_SEARCH);
            STATS_NMP(depth+ply, ply);
        #endif
        PV emptyPV;
        bool nmp_tainted = false;

        // null moves just change the side to move (and last-move cache)
        board.MakeNullMove();
        tt.prefetch(board.zobrist_hash);
        int null_score = -negamax(depth - params.R_NMP, -beta, -(beta - 1), emptyPV, previousPV, limits, ply + 1, false, nmp_tainted);
        board.UnmakeNullMove();

        // null window around beta so if if null move fails high 
        // then so should the real move with a full window search
        if (null_score >= beta) {
            #if defined(DEV) || defined(STATS)
                STATS_NMP_FAILHIGH(depth+ply, ply);
            #endif
            return null_score;
        }
    }

    // --- search ---

    Move moves[MAX_MOVES];
    int count = generateAndOrderMoves(moves, ply, ttMove, previousPV);
    if (count == 0) return board.is_in_check ? -(MATE_SCORE - ply) : 0;

    int bestEval = -MATE_SCORE;
    Move bestMove = Move::NullMove();

    int _lmr_R = 0;

    Move m; int score; PV childPV; PV emptyPV;
    bool gives_check, is_capture;
    bool child_tainted = false;

    // current board state info
    bool in_check = board.is_in_check;

    /*
    FUTILITY PRUNING  
        not in check
        not searching for a checkmate 
        eval is below (alpha - margin)
    it might  mean that searching non-tactical moves at  low depths    
    is futile, so we set a flag allowing this pruning               
     */
    if (depth <= 3
        && !(beta-alpha > 1)
        && !in_check
        && abs(alpha) < 9000
        && (static_eval + (depth * params.FUTILITY_PRUNE_MARGIN) <= alpha)
    )
        f_prune = 1;
    

    // --- move loop ---

    for (int i = 0; i < count; i++) {
        if (limits.poll_out_of_time()) break;

        m = moves[i];

        // future board state info
        gives_check = board.givesCheck(m);
        is_capture = board.getCapturedPiece(m.TargetSquare()) != -1;
        is_king_move = board.getMovedPiece(m.StartSquare()) == king;
        build_accums = update_kings(is_king_move, m);
        
        score = 0; childPV.clear(); emptyPV.clear();

        // ------------------------------------
        // Futility Pruning (aka late move pruning)
        // ------------------------------------
        if (f_prune                          // Applied at leaf and pre-leaf 
            && i > params.FUTILITY_PRUNE_MOVE_THRESHOLD  // Only applied to late moves
            && !is_capture                      // Never prune captures
            && !m.IsPromotion()                 // Never prune promotions
            && !gives_check             // Never prune moves that give check
        ) {
            #if defined(DEV) || defined(STATS)
                STATS_FUTILITY_PRUNE(depth+ply, ply);
            #endif
            continue; // Skip searching this unpromising quiet move!
        }

        // -----------------------------
        // Late Move Reduction
        // -----------------------------
        // if a move is late in the move ordering and non-tactical then we can reduce its search depth
        // if the reduced search returns > alpha then we can re-search it with full depth
        // since we expect it not to raise alpha due to our good move ordering we expect these researches to be rare
        // integration with PVS: use PVS+LMR concurrently
        //    if the move returns > alpha then do full-search (depth+window)
        if (
            // positional conditions apply
            !is_capture
            && !m.IsPromotion()
            && !in_check
        ) {
            // obsidian log formula
            _lmr_R = R_lmr(depth, i);
        } else {
            _lmr_R = 0;
        }

        //score = -negamax(depth - 1 - _lmr_R, -beta, -alpha, childPV, previousPV, limits, ply + 1, true);
        //if (_lmr_R > 0 && score > alpha) {
        //    childPV = {}; // dont let teh reduced-search line leak into the full-depth result
        //    score = -negamax(depth - 1, -beta, -alpha, childPV, previousPV, limits, ply+1, true);
        //}

        // Apply NNUE/update & board
        perform_move(board, m, build_accums, depth >= 2);

        // -----------------------------
        // principal variation search 
        // -----------------------------
        // run a null-window search around alpha
        // after generating a PV move (and thus alpha=eval) from a full-window search
        // if a move fails high then we can re-search it with a full window 
        // else it fails low and is not going to be a better move than what has been found
        // null window searches are cheap and so the re-searches are worth the speedup
        if (i == 0) {
            score = -negamax(depth - 1, -beta, -alpha, childPV, previousPV, limits, ply + 1, true, child_tainted);
        } else {
            // null-window search
            // lmr =0 OR >0
            score = -negamax(depth - 1 - _lmr_R, -(alpha+1), -alpha, emptyPV, previousPV, limits, ply + 1, true, child_tainted);

            // if lmr_r > 0 then re-search with null-window at full depth
            // if score > alpha from this re-search,
            // then full-window gets triggered below with lmr_R == 0
            // if re-search not triggered then neither will trigger as first null-window failed low
            if (_lmr_R > 0 && score > alpha) {
                #if defined(DEV) || defined(STATS)
                    STATS_PVS_RESEARCH(depth+ply, ply, 0);
                #endif
                emptyPV.clear();
                score = -negamax(depth - 1, -(alpha+1), -alpha, emptyPV, previousPV, limits, ply + 1, true, child_tainted);
            }

            // if lmr_R == 0 then search with null window
            // if score > alpha then research with full window
            if (score > alpha && beta-alpha > 1) {
                // beta-alpha > 1 prevents reduandant research of non-PV nodes
                // if beta = alpha+1, then score > alpha --> score >= beta --> no need for re-search
                #if defined(DEV) || defined(STATS)
                    STATS_PVS_RESEARCH(depth+ply, ply, 1);
                #endif
                emptyPV.clear();
                score = -negamax(depth - 1, -beta, -alpha, childPV, previousPV, limits, ply + 1, true, child_tainted);
            }
        }


        perform_unmove(board, m, build_accums);

        if (score > bestEval) {
            bestEval = score;
            bestMove = m;
            pv.set(m, childPV);
            tainted = child_tainted;
        }

        alpha = std::max(alpha, bestEval);
        if (alpha >= beta) {
            // a stopped child returns a bound, not a score: do not learn from it
            if (limits.stopped) return bestEval;

            #if defined(DEV) || defined(STATS)
                STATS_FAILHIGH(depth+ply, ply, i);
            #endif

            if (!Move::SameMove(killerMoves[ply][0], m) && !m.IsPromotion() &&
                !(1ULL << m.TargetSquare() & board.colorBitboards[1 - board.move_color])) {
                killerMoves[ply][1] = killerMoves[ply][0];
                killerMoves[ply][0] = m;
            }
            int piece = board.getMovedPiece(m.StartSquare());
            historyHeuristic[board.is_white_move ? piece : piece + 6][m.TargetSquare()] += depth * depth;
            break;
        }
    }

    // An aborted search (time out, or a helper thread stopped by the main thread)
    // has not established this value; keep it out of the shared TT.
    if (limits.stopped) return bestEval;

    // --- tt-store ---

    //if (!tainted) {
        BoundType flag = EXACT;
        if (bestEval <= alphaOrig) { 
            flag = UPPERBOUND; 
            #if defined(DEV) || defined(STATS)
                STATS_FAILLOW(depth+ply, ply); 
            #endif
        }
        else if (bestEval >= beta) { 
            flag = LOWERBOUND; 
        }
        tt.store(board.zobrist_hash, depth, ply, bestEval, flag, bestMove);
    //}
    //STATS_TT_STORE(depth+ply, ply);

    // --- correction history ---
    /*
    if (
        !in_check // not in-check
        && (Move::SameMove(bestMove, Move::NullMove()) // no bestMove -OR- bestMove is not a capture
            || board.getCapturedPiece(bestMove.TargetSquare()) < 0)
        && !(bestEval >= beta && bestEval <= static_eval) // not (lowerBound score and below static_eval)
        && !(bestEval <= alpha && bestEval >= static_eval) // not (upperBound score and above static_eval)
    )
        update_correction_history(board, static_eval, bestEval, depth);
    */

    return bestEval;
}

// ============================================================================
// ROOT SEARCH
// ============================================================================

SearchResult Searcher::search(RootMove root_moves[MAX_MOVES], int count, int depth, SearchLimits& limits, std::vector<Move>& previousPV, int previousEval) {
    int eval;
    int ply = 0; // root moves are depth=0, ply+1 in arg call makes made moves depth=1
    SearchResult result;
    int _lmr_R = 0;
    uint64_t nodes_before = 0;
    bool exact = false;
    bool is_king_move = false;
    bool build_accums = false;
    bool _false = false;

    // current board state info
    bool in_check = board.is_in_check;
    bool is_capture;

    // --- aspiration search ---
    const bool use_aspiration = (depth >= params.ASPIRATION_START_DEPTH) && !previousPV.empty();
    int delta = params.ASPIRATION_WINDOW;
    int alpha = -MATE_SCORE;
    int beta = MATE_SCORE;
    
    if (use_aspiration) {
        delta = std::max(delta, params.ASPIRATION_WINDOW + depth * params.ASPIRATION_DEPTH_SCALE);
        alpha = previousEval - delta;
        beta  = previousEval + delta;
    }

    #if defined(DEV) || defined(STATS)
        STATS_NODE(depth, ply);
    #endif
    nodes++; 

    // root move loop for both aspiration + regular search
    while (true) {
        SearchResult iter_result;
        int aspAlpha = alpha;
        int aspBeta = beta;

        // explore (our) root moves
        for (int i = 0; i < count; ++i) {
            if (limits.out_of_time()) break;
            Move m = root_moves[i].move;
            if (Move::SameMove(m, Move::NullMove())) continue;

            // root move stat tracking
            exact = false;
            nodes_before = nodes;
            #if defined(DEV) || defined(STATS)
                auto move_start = std::chrono::steady_clock::now();
            #endif

            // move type for nnue updates
            is_king_move = board.getMovedPiece(m.StartSquare()) == king;
            build_accums = update_kings(is_king_move, m);

            perform_move(board, m, build_accums, depth >= 2);
  
            PV childPV; PV emptyPV; // must be declared per root_move

            // --- LMR ---
            is_capture = board.getCapturedPiece(m.TargetSquare()) != -1;

            if (
                // positional conditions apply
                !is_capture
                && !m.IsPromotion()
                && !in_check
            ) {
                // obsidian log formula
                _lmr_R = R_lmr(depth, i);
            } else {
                _lmr_R = 0;
            }
            
            //eval = -negamax(depth - 1 - _lmr_R, -beta, -alpha, childPV, previousPV, limits, ply + 1, true);
            //if (_lmr_R > 0 && eval > alpha) { // research at full depth if move raises alpha
            //    childPV = {};   // don't let the reduced-search line leak into the full-depth result
            //    eval = -negamax(depth - 1, -beta, -alpha, childPV, previousPV, limits, ply+1, true);
            //}

            // --- PVS ---
            if (i == 0) {
                eval = -negamax(depth - 1, -beta, -alpha, childPV, previousPV, limits, ply + 1, true, _false);
                exact = true;
            } else {
                // null-window search
                // lmr =0 OR >0
                eval = -negamax(depth - 1 - _lmr_R, -(alpha+1), -alpha, emptyPV, previousPV, limits, ply + 1, true, _false);

                // if lmr_r > 0 then re-search with null-window at full depth
                // if score > alpha from this re-search,
                // then full-window gets triggered below with lmr_R == 0
                // if re-search not triggered then neither will trigger as first null-window failed low
                if (_lmr_R > 0 && eval > alpha) {
                    #if defined(DEV) || defined(STATS)
                        STATS_PVS_RESEARCH(depth+ply, ply, 0); // lmr
                    #endif
                    emptyPV.clear();
                    eval = -negamax(depth - 1, -(alpha+1), -alpha, emptyPV, previousPV, limits, ply + 1, true, _false);
                }

                // if lmr_R == 0 then search with null window
                // if score > alpha then research with full window
                if (eval > alpha && beta-alpha > 1) {
                    // beta-alpha > 1 prevents reduandant research of non-PV nodes
                    // if beta = alpha+1, then score > alpha --> score >= beta --> no need for re-search
                    #if defined(DEV) || defined(STATS)
                        STATS_PVS_RESEARCH(depth+ply, ply, 2); // root full
                    #endif
                    emptyPV.clear();
                    eval = -negamax(depth - 1, -beta, -alpha, childPV, previousPV, limits, ply + 1, true, _false);
                    exact = true;
                }
            }
            
            perform_unmove(board, m, build_accums);

            #if defined(DEV) || defined(STATS)
                auto move_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - move_start).count();
                iter_result.root_moves[i].time_ms = move_ms;
            #endif

            // time out is propagated up the tree, so eval and move cannot be trusted
            if (limits.out_of_time() && i > 0) break;

            iter_result.root_moves[i].move = m;
            iter_result.root_moves[i].eval = eval;
            iter_result.root_moves[i].exact = exact;
            iter_result.root_moves[i].nodes = nodes - nodes_before;
            iter_result.root_count++;

            alpha = std::max(alpha, eval);
            if (i == 0 || eval > iter_result.eval) {
                iter_result.eval = eval;
                iter_result.bestMove = m;
                iter_result.best_line.set(m, childPV); 
            }
        }

        // aspiration check
        if (!limits.should_stop(depth, (int)nodes) && use_aspiration) {
            if (iter_result.eval <= aspAlpha) {
                #if defined(DEV) || defined(STATS)
                    STATS_ASPIRATION_FAILLOW(depth);
                #endif
                alpha = aspAlpha - delta;
                beta = aspBeta;
                delta = static_cast<int>(static_cast<float>(delta) * params.ASPIRATION_RESEARCH_SCALE);
                continue;
            } else if (iter_result.eval >= aspBeta) {
                #if defined(DEV) || defined(STATS)
                    STATS_ASPIRATION_FAILHIGH(depth);
                #endif
                beta = aspBeta + delta;
                alpha = aspAlpha;
                delta = static_cast<int>(static_cast<float>(delta) * params.ASPIRATION_RESEARCH_SCALE);
                continue;
            }
        } 

        result = iter_result;
        break;
    }

    return result;
}

SearchResult Searcher::iterativeDeepening(Move first_moves[MAX_MOVES], int move_count, SearchLimits limits) {
    SearchResult last_result;
    SearchResult result;

    // nodes from prior iteration INIT
    std::fill(std::begin(node_count_table), std::end(node_count_table), 0);

    // Initialize root moves before the loop so start_depth > 1 has a valid move list
    TTEntry ttEntry = tt.probe(board.zobrist_hash);
    Move ttMove = Move::NullMove();
    if (ttEntry.key == board.zobrist_hash) {
        #if defined(DEV) || defined(STATS)
            STATS_TT_HIT(limits.start_depth, 0);
        #endif
        ttMove = ttEntry.bestMove;
    }
    orderedMoves(first_moves, move_count, board, 0, ttMove, {});

    for (int i = 0; i < move_count; ++i) {
        last_result.root_moves[i].move = first_moves[i];
    }

    int depth = limits.start_depth;
    nodes = 0;

    // Build NNUE accumulators for root position
    //nnue.build_accumulators(board);
    nnue.reset_stack(acc, board);
    
    // --- iterative deepening loop ---
    while (!limits.should_stop(depth, (int)nodes)) {
        #if defined(DEV) || defined(STATS)
            auto depth_start = std::chrono::steady_clock::now();
        #endif
        g_stats.max_depth = depth;

        // --- move ordering ---
        if (depth > limits.start_depth) {
            Move pvMove = last_result.bestMove;
            RootMove* root_moves = last_result.root_moves;

            // Force PV move to the front.
            auto pv_it = std::find_if(root_moves, root_moves + move_count,
                                    [&](const RootMove& rm) { return Move::SameMove(rm.move, pvMove); });
            if (pv_it != root_moves + move_count) {
                std::iter_swap(root_moves, pv_it);
            }

            // Sort the rest:
            // - exact scores (PV re-searches / fail-highs) rank by score
            // - fail-low bounds (unresolved) fall back to node count as effort proxy
            std::sort(root_moves + 1, root_moves + move_count,
                [](const RootMove& a, const RootMove& b) {
                    if (a.exact != b.exact)
                        return a.exact > b.exact;
                    if (a.exact && b.exact && a.eval != b.eval)
                        return a.eval > b.eval;
                    return a.nodes > b.nodes;
                });
        }

        // --- search ---
        std::vector<Move> previousPV = last_result.best_line.to_vector();
        result = search(last_result.root_moves, move_count, depth, limits,
                            previousPV, last_result.eval);


        // --- store results ---
        if (!Move::SameMove(result.bestMove, Move::NullMove())) {
            last_result = result;
            store_last_node_counts(result);
            g_stats.max_completed_depth = depth; 
        }

        // --- logging --- 
        #if defined(DEV) || defined(STATS)
            auto depth_end = std::chrono::steady_clock::now();
            //g_stats.max_completed_depth = depth;
            g_stats.it_depth_eval[depth] = result.eval; // stm perspective (+.5 white = -.5 black and vice versa)
            g_stats.it_depth_move[depth] = result.bestMove;
            g_stats.it_depth_time_ms[depth] = std::chrono::duration_cast<std::chrono::milliseconds>(depth_end - depth_start).count();

            // log per-root-move timing data (main search thread only)
            if (is_main) logRootMoves(result, depth);
        #endif

        if (std::abs(result.eval) >= MATE_SCORE - 10) break;
        depth++;
        // if only 1 legal move, perform depth 2 search then play move
        // depth 2 to get fair eval with recaptures, etc. (very fast)
        // but quit early since we know what were going to play anyway
        // still want fair eval for continuation metrics, etc.
        if ((move_count == 1) && (depth == 3)) break;
    }

    // after the search call in your UCI "go" handler, before printing bestmove:
    //std::cout << "info string rep taint hits: " << repetition_taint_hits << std::endl;
    //repetition_taint_hits = 0;

    return last_result;
}

// -----------------------
// LMR reduction formula
// -----------------------
// log formula: constant + [log(depth) * log(move_order)] / denominator
int Searcher::R_lmr(int depth, int move_order) {
    if (move_order <= params.LMR_MOVE_ORDER_THRESHOLD) return 0; // no reduction for first 3 moves
    if (depth <= params.LMR_DEPTH_THRESHOLD) return 0;      // no reduction for shallow depths

    // logarithmic reduction formula
    float log_depth = std::log(static_cast<float>(depth));
    float log_order = std::log(static_cast<float>(move_order));
    // unlikely to exceed 4 without heavy parameter tuning (or very deep search)
    int reduction = static_cast<int>(params.R_LMR_CONST + (log_depth * log_order) / params.R_LMR_DENOM);
    
    return std::min(reduction, depth-2);
}

// --------------------------------
//  Correction Histories
// --------------------------------

void Searcher::update_correction_history(const Board& b, int static_eval, int search_eval, const int depth) {
    int pawn_hash       = correction_pawn_hash(b);
    //int minor_hash      = correction_minor_hash(b);
    //int major_hash      = correction_major_hash(b);
    //int w_nonpawn_hash  = correction_nonpawn_hash(b, 0);
    //int b_nonpawn_hash  = correction_nonpawn_hash(b, 1);
    
    // history gravity
    const int bonus = std::clamp((search_eval - static_eval) * depth/8,
                                -CORRECTION_HISTORY_LIMIT/4, CORRECTION_HISTORY_LIMIT/4);
    //const int piece_weight = 144; // stockfish values (major copied from minor)
    //const int nonpawn_weight = 179;
    /* exponential moving average
        // update
        const int scaled_diff = (search_eval - static_eval) * CORRECTION_HISTORY_GRAIN;
        const int new_weight = std::min(depth*depth + 2*depth + 1, 128);

        entry = (entry*(CORRECTION_HISTORY_LIMIT - new_weight) + scaled_diff*new_weight) / CORRECTION_HISTORY_LIMIT;
        entry =  std::clamp(entry, -CORRECTION_HISTORY_LIMIT, CORRECTION_HISTORY_LIMIT);
        
        // apply
        const int16_t entry = table[b.move_color][correction_pawn_hash(b)];
        return std::clamp(static_eval + entry / CORRECTION_HISTORY_GRAIN, -MATE_SCORE+1, MATE_SCORE-1);
    */

    int16_t& pawn_entry = pawnCorrectionHistory[b.move_color][pawn_hash];
    //int16_t& minor_entry = minorCorrectionHistory[b.move_color][minor_hash];
    //int16_t& major_entry = majorCorrectionHistory[b.move_color][major_hash];
    //int16_t& w_np_entry = nonPawnWhiteCorrectionHistory[b.move_color][w_nonpawn_hash];
    //int16_t& b_np_entry = nonPawnBlackCorrectionHistory[b.move_color][b_nonpawn_hash];
    
    pawn_entry = static_cast<int16_t>(pawn_entry + bonus - pawn_entry*std::abs(bonus)/CORRECTION_HISTORY_LIMIT);                                  
    //minor_entry = static_cast<int16_t>(minor_entry + bonus*piece_weight/128 - minor_entry*std::abs(bonus)/CORRECTION_HISTORY_LIMIT);                                  
    //major_entry = static_cast<int16_t>(major_entry + bonus*piece_weight/128 - major_entry*std::abs(bonus)/CORRECTION_HISTORY_LIMIT);                                  
    //w_np_entry = static_cast<int16_t>(w_np_entry + bonus*nonpawn_weight/128 - w_np_entry*std::abs(bonus)/CORRECTION_HISTORY_LIMIT);                                  
    //b_np_entry = static_cast<int16_t>(b_np_entry + bonus*nonpawn_weight/128 - b_np_entry*std::abs(bonus)/CORRECTION_HISTORY_LIMIT);                                  
}

int Searcher::apply_correction_history(const Board& b, int static_eval) {
    const int pawn_hash       = correction_pawn_hash(b);
    //const int minor_hash      = correction_minor_hash(b);
    //const int major_hash      = correction_major_hash(b);
    //const int w_nonpawn_hash  = correction_nonpawn_hash(b, 0);
    //const int b_nonpawn_hash  = correction_nonpawn_hash(b, 1);

    const int pawn_cv   = pawnCorrectionHistory[b.move_color][pawn_hash];
    //const int minor_cv  = pawnCorrectionHistory[b.move_color][minor_hash];
    //const int major_cv  = pawnCorrectionHistory[b.move_color][major_hash];
    //const int w_np_cv   = pawnCorrectionHistory[b.move_color][w_nonpawn_hash];
    //const int b_np_cv   = pawnCorrectionHistory[b.move_color][b_nonpawn_hash];

    return std::clamp(
                static_eval + 
                ( // stolen from stockfish (major is copied from minor)
                    14120 * pawn_cv //+
                    //9650  * minor_cv +
                    //9650  * major_cv +
                    //12401 * (w_np_cv + b_np_cv)
                ) / 131072,
            -31743,
            31743);
}

// ----- nnue helpers -----

bool Searcher::update_kings(const bool& is_king_move, const Move& move) {
    if (!is_king_move)
        return false;

    // castling also moves a rook, which the incremental update does not cover
    if (move.MoveFlag() == Move::castleFlag)
        return true;

    // A king only sets the input bucket and mirror of its own side's perspective:
    // white uses the raw square, black the vertically flipped one. (Rebuilding and
    // updating produce identical accumulators, so this only decides the cheaper path.)
    const int flip = board.is_white_move ? 0 : 56;
    const int old_sq = move.StartSquare() ^ flip;
    const int new_sq = move.TargetSquare() ^ flip;

    return mirrored_bucket(old_sq) != mirrored_bucket(new_sq) ||
           mirrored_flip(old_sq)   != mirrored_flip(new_sq);
}

void Searcher::perform_move(Board& boardRef, const Move& move, const bool update_kings, const bool prefetch_tt) {
    // incremental update from the pre-move board; a king crossing into another
    // bucket/mirror refreshes its own perspective from the post-move board.
    // The child's TT entry is requested before the accumulator work so the
    // memory access overlaps it.
    if (!update_kings) {
        const NNUE::AccumulatorDelta delta = nnue.move_delta(boardRef, move);
        boardRef.MakeMove(move);
        if (prefetch_tt) tt.prefetch(boardRef.zobrist_hash);
        nnue.push_delta(acc, delta);
    }
    else {
        boardRef.MakeMove(move);
        if (prefetch_tt) tt.prefetch(boardRef.zobrist_hash);
        nnue.push_king_move(acc, boardRef, move);
    }
#ifdef VERIFY_NNUE
    verify_accumulators(move);
#endif
}
void Searcher::perform_unmove(Board& boardRef, const Move& move, [[maybe_unused]] const bool update_kings) {
    // the previous ply's accumulators are still on the stack
    acc.pop();
    boardRef.UnmakeMove(move);
}
