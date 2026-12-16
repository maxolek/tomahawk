#pragma once

#include <engine.h>
#include <algorithm>
#include <cstdlib>
#include <set>
#include <tuple>
#include <vector>

#include <fstream>
#include <iostream>
#include <string>

void Engine::nnueEvalTest() {
    nnue.build_halfka_accumulators(search_board);

#ifdef SMALL_NET
    const int eval = nnue.eval_screlu(
        search_board.is_white_move, (search_board.colorBitboards[0] | search_board.colorBitboards[1]));
    const int simd_eval = nnue.eval_screlu_simd(
        search_board.is_white_move, (search_board.colorBitboards[0] | search_board.colorBitboards[1]));
#else
    const int eval = nnue.evaluate(
        search_board.is_white_move, (search_board.colorBitboards[0] | search_board.colorBitboards[1]));
    const int simd_eval = nnue.eval_simd(
        search_board.is_white_move, (search_board.colorBitboards[0] | search_board.colorBitboards[1]));
#endif

    int corrected_value = searcher->apply_correction_history(search_board, eval);

    std::cout << "=== NNUE Evaluation ===\n";
    std::cout << "NNUE Eval: " << eval << " centipawns\n";
    std::cout << "SIMD Eval: " << simd_eval << " centipawns\n";
    std::cout << "Corrected: " << corrected_value << " centipawns\n";
    std::cout << "score "      << simd_eval << "\n"; // current truth (may switch to corrected but corrected doesnt exist for null searches)

}

void Engine::nnueSIMDTest() {
    int errors = 0;

#if defined(SMALL_NET) && defined(__AVXVNNI__)
    alignas(32) int16_t values[L1_SIZE];
    alignas(32) int8_t weights[L1_SIZE];
    constexpr int16_t activation_cases[] = {
        -32768, -1, 0, 1, 127, 254, 255, 256, 32767
    };
    for (int i = 0; i < L1_SIZE; ++i) {
        values[i] = activation_cases[i % 9];
        weights[i] = static_cast<int8_t>((i * 37) % 256 - 128);
    }

    int64_t expected = 0;
    for (int i = 0; i < L1_SIZE; ++i)
        expected += screlu<int64_t>(values[i], QA) * weights[i];

    const int64_t avx2_sum = dot_screlu_fused_avx2(values, weights);
    const int64_t vnni_sum = dot_screlu_fused_avxvnni(values, weights);
    if (avx2_sum != expected || vnni_sum != expected) {
        ++errors;
        std::cerr << "Small-net SCReLU dot mismatch: scalar=" << expected
                  << " avx2=" << avx2_sum << " avxvnni=" << vnni_sum << "\n";
    } else
        std::cout << "Small-net SCReLU AVX2/AVX-VNNI exactness: passed\n";
#endif

    std::ifstream file("../san-jacinto/bin/test_positions/perft.epd");

    if (!file) {
        std::cerr << "Could not open perft positions file\n";
        return;
    }

    std::string line;
    int position = 0;

#ifndef SMALL_NET
    alignas(32) int16_t stm[L1_SIZE], ntm[L1_SIZE];
    int32_t scalar_pairs[L1_SIZE], simd_pairs[L1_SIZE];
    for (int i = 0; i < L1_SIZE; ++i) {
        stm[i] = static_cast<int16_t>(i % 256);
        ntm[i] = static_cast<int16_t>(255 - i % 256);
    }
    stm[0] = stm[L1_SIZE / 2] = 255;
    ntm[0] = ntm[L1_SIZE / 2] = 255;
    for (int i = 0; i < L1_SIZE / 2; ++i) {
        scalar_pairs[i] =
            (static_cast<int32_t>(stm[i]) * stm[i + L1_SIZE / 2]) >> QP_SHIFT;
        scalar_pairs[i + L1_SIZE / 2] =
            (static_cast<int32_t>(ntm[i]) * ntm[i + L1_SIZE / 2]) >> QP_SHIFT;
    }
    pairwise_mul_qp_shift_simd(stm, ntm, simd_pairs);
    if (scalar_pairs[0] != QP) {
        ++errors;
        std::cerr << "QP-shift scale mismatch: expected " << QP
                  << ", got " << scalar_pairs[0] << "\n";
    }
    for (int i = 0; i < L1_SIZE; ++i) {
        if (scalar_pairs[i] != simd_pairs[i]) {
            ++errors;
            std::cerr << "QP-shift pairwise SIMD mismatch @" << i
                      << " scalar=" << scalar_pairs[i]
                      << " simd=" << simd_pairs[i] << "\n";
        }
    }

#if defined(__AVX2__)
    alignas(32) int16_t l1_us[L1_SIZE], l1_them[L1_SIZE];
    alignas(64) int16_t l1_weights[L1_SIZE / 2][2 * L2_SIZE];
    alignas(32) int32_t l1_sums[L2_SIZE];
#if defined(__AVXVNNI__)
    alignas(64) int8_t l1_quads[L1_SIZE / 4][L2_SIZE][4];
    alignas(32) int32_t l1_vnni_sums[L2_SIZE];
#endif
    for (int i = 0; i < L1_SIZE; ++i) {
        l1_us[i] = static_cast<int16_t>((i * 37) % 401 - 80);
        l1_them[i] = static_cast<int16_t>((i * 53) % 401 - 80);
    }
    for (int k = 0; k < L1_SIZE / 2; ++k)
        for (int o = 0; o < 2 * L2_SIZE; ++o)
            l1_weights[k][o] = static_cast<int16_t>((k * 17 + o * 29) % 256 - 128);

#if defined(__AVXVNNI__)
    for (int k = 0; k < L1_SIZE / 4; ++k) {
        for (int o = 0; o < L2_SIZE; ++o) {
            l1_quads[k][o][0] = static_cast<int8_t>(l1_weights[2 * k][2 * o]);
            l1_quads[k][o][1] = static_cast<int8_t>(l1_weights[2 * k][2 * o + 1]);
            l1_quads[k][o][2] = static_cast<int8_t>(l1_weights[2 * k + 1][2 * o]);
            l1_quads[k][o][3] = static_cast<int8_t>(l1_weights[2 * k + 1][2 * o + 1]);
        }
    }
#endif

    for (bool qp_shift : {false, true}) {
        const int16_t feature_qa = qp_shift ? QA : LEGACY_QA;
        l1_sparse_avx2(
            l1_us, l1_them, l1_weights, l1_sums, feature_qa, qp_shift
        );

#if defined(__AVXVNNI__)
        if (qp_shift) {
            l1_dense_avxvnni(l1_us, l1_them, l1_quads, l1_vnni_sums);
        }
#endif

        for (int o = 0; o < L2_SIZE; ++o) {
            int64_t expected = 0;
            for (int perspective = 0; perspective < 2; ++perspective) {
                const int16_t* acc = perspective ? l1_them : l1_us;
                const int pair_base = perspective * (L1_SIZE / 4);
                for (int pair = 0; pair < L1_SIZE / 4; ++pair) {
                    const int i = pair * 2;
                    const int32_t p0 =
                        std::clamp<int32_t>(acc[i], 0, feature_qa)
                        * std::clamp<int32_t>(acc[i + L1_SIZE / 2], 0, feature_qa);
                    const int32_t p1 =
                        std::clamp<int32_t>(acc[i + 1], 0, feature_qa)
                        * std::clamp<int32_t>(acc[i + 1 + L1_SIZE / 2], 0, feature_qa);
                    expected += (qp_shift ? p0 >> QP_SHIFT : p0)
                        * l1_weights[pair_base + pair][2 * o];
                    expected += (qp_shift ? p1 >> QP_SHIFT : p1)
                        * l1_weights[pair_base + pair][2 * o + 1];
                }
            }
            if (expected != l1_sums[o]) {
                ++errors;
                std::cerr << "L1 dot SIMD mismatch @" << o
                          << " scalar=" << expected
                          << " simd=" << l1_sums[o]
                          << " qp_shift=" << qp_shift << "\n";
            }
#if defined(__AVXVNNI__)
            if (qp_shift && expected != l1_vnni_sums[o]) {
                ++errors;
                std::cerr << "L1 dot AVX-VNNI mismatch @" << o
                          << " scalar=" << expected
                          << " vnni=" << l1_vnni_sums[o] << "\n";
            }
#endif
        }
    }
#endif

    alignas(64) int64_t l2_weights[L2_SIZE][L3_SIZE];
    alignas(32) int32_t l2_inputs[L2_SIZE];
    alignas(32) int64_t l2_expected[L3_SIZE];
    alignas(32) int64_t l2_simd[L3_SIZE];
    for (int i = 0; i < L2_SIZE; ++i) {
        l2_inputs[i] = (i % 3 == 0) ? -17
            : (i % 3 == 1) ? QP * QB + i
            : i * 129 - 300;
        for (int o = 0; o < L3_SIZE; ++o)
            l2_weights[i][o] = (i * 37 + o * 13) % 255 - 127;
    }

    for (int o = 0; o < L3_SIZE; ++o) {
        int64_t sum = 0;
        for (int i = 0; i < L2_SIZE; ++i) {
            const int32_t clipped = std::clamp(l2_inputs[i], 0, QP * QB);
            sum += int64_t(clipped) * clipped * l2_weights[i][o];
        }
        l2_expected[o] = sum;
    }
    l2_screlu_simd(l2_inputs, l2_weights, l2_simd, QP * QB);
    for (int o = 0; o < L3_SIZE; ++o) {
        if (l2_expected[o] != l2_simd[o]) {
            ++errors;
            std::cerr << "Fused generic L2 mismatch @" << o
                      << " scalar=" << l2_expected[o]
                      << " simd=" << l2_simd[o] << "\n";
        }
    }

#if defined(__AVX2__)
    l2_screlu_avx2(l2_inputs, l2_weights, l2_simd, QP * QB);
    for (int o = 0; o < L3_SIZE; ++o) {
        if (l2_expected[o] != l2_simd[o]) {
            ++errors;
            std::cerr << "Fused AVX2 L2 mismatch @" << o
                      << " scalar=" << l2_expected[o]
                      << " simd=" << l2_simd[o] << "\n";
        }
    }
#endif
#endif

    while (std::getline(file, line)) {
        if (line.empty())
            continue;

        const std::string fen = line.substr(0, line.find(';'));
        Board board(fen);
        ++position;

        nnue.build_halfka_accumulators(board);
#ifdef SMALL_NET
        const int scalar = nnue.eval_screlu(
            board.is_white_move, (board.colorBitboards[0] | board.colorBitboards[1]));
        const int simd = nnue.eval_screlu_simd(
            board.is_white_move, (board.colorBitboards[0] | board.colorBitboards[1]));
#else
        const int scalar = nnue.evaluate(
            board.is_white_move, (board.colorBitboards[0] | board.colorBitboards[1]));
        const int simd = nnue.eval_simd(
            board.is_white_move, (board.colorBitboards[0] | board.colorBitboards[1]));
#endif

        if (scalar != simd) {
            ++errors;
            std::cerr << "\n[SIMD MISMATCH]"
                      << "\nPosition: " << position
                      << "\nFEN:      " << fen
                      << "\nScalar:   " << scalar
                      << "\nSIMD:     " << simd
                      << "\n";
        }
    }

    std::cout << "\nSIMD NNUE TEST COMPLETE\n"
              << "Positions: " << position
              << "\nErrors:    " << errors
              << "\n";
}

#if defined(DEBUG) && !defined(SMALL_NET)

// ============================================================
// Debug helpers
// ============================================================

void NNUE::debug_simd(const Board& b) {
    build_halfka_accumulators(b);
    U64 occ = b.colorBitboards[0] | b.colorBitboards[1];
    const int bucket = output_bucket(occ);

    Accumulator* us   = b.is_white_move ? &acc_stm() : &acc_ntm();
    Accumulator* them = b.is_white_move ? &acc_ntm() : &acc_stm();

    // ============================================================
    // Stage 1: L1 activation (crelu)
    // ============================================================
    int32_t stm_act_s[L1_SIZE], ntm_act_s[L1_SIZE];
    alignas(32) int16_t stm_act_v[L1_SIZE], ntm_act_v[L1_SIZE];
    for (int i = 0; i < L1_SIZE; i++) {
        stm_act_s[i] = crelu<int32_t>(us->vals[i], feature_transformer_qa);
        ntm_act_s[i] = crelu<int32_t>(them->vals[i], feature_transformer_qa);
    }
    activate_crelu(us->vals,   stm_act_v, L1_SIZE, feature_transformer_qa);
    activate_crelu(them->vals, ntm_act_v, L1_SIZE, feature_transformer_qa);

    int mm_act1 = 0;
    for (int i = 0; i < L1_SIZE; i++) {
        if (stm_act_s[i] != (int32_t)stm_act_v[i] || ntm_act_s[i] != (int32_t)ntm_act_v[i]) {
            if (mm_act1 < 10)
                std::cerr << "L1 activation mismatch @" << i
                          << " stm scalar=" << stm_act_s[i] << " simd=" << stm_act_v[i]
                          << " ntm scalar=" << ntm_act_s[i] << " simd=" << ntm_act_v[i] << "\n";
            mm_act1++;
        }
    }
    std::cerr << "L1 activation mismatches: " << mm_act1 << " / " << L1_SIZE << "\n";

    // ============================================================
    // Stage 2: L1 pairwise multiply (+ concat)
    // ============================================================
    int32_t l1_pair_s[L1_SIZE];
    alignas(32) int32_t l1_pair_v[L1_SIZE];
    if (qp_shift_format) {
        pairwise_mul_qp_shift(stm_act_s, ntm_act_s, l1_pair_s);
        pairwise_mul_qp_shift_simd(stm_act_v, ntm_act_v, l1_pair_v);
    } else {
        pairwise_mul(stm_act_s, ntm_act_s, l1_pair_s);
        pairwise_mul_simd(stm_act_v, ntm_act_v, l1_pair_v);
    }

    int mm_pair = 0;
    for (int i = 0; i < L1_SIZE; i++) {
        if (l1_pair_s[i] != l1_pair_v[i]) {
            if (mm_pair < 10)
                std::cerr << "L1 pairwise_mul mismatch @" << i
                          << " scalar=" << l1_pair_s[i] << " simd=" << l1_pair_v[i] << "\n";
            mm_pair++;
        }
    }
    std::cerr << "L1 pairwise_mul mismatches: " << mm_pair << " / " << L1_SIZE << "\n";

    // ============================================================
    // Stage 3: L1 . L2 (dot product with l1w, dequant + bias)
    // ============================================================
    int32_t l2_in_s[L2_SIZE], l2_in_v[L2_SIZE];
    for (int o = 0; o < L2_SIZE; o++) {
        const int8_t* w = l1w[bucket * L2_SIZE + o];
        const int32_t bias = l1b[bucket * L2_SIZE + o];

        int64_t sum_s = 0;
        for (int i = 0; i < L1_SIZE; i++)
            sum_s += (int64_t)l1_pair_s[i] * (int64_t)w[i];
        if (!qp_shift_format)
            sum_s /= LEGACY_QA;
        sum_s += bias;
        l2_in_s[o] = (int32_t)sum_s;

        int64_t sum_v = dot_i32_i8_widen(l1_pair_v, w, L1_SIZE);
        if (!qp_shift_format)
            sum_v /= LEGACY_QA;
        sum_v += bias;
        l2_in_v[o] = (int32_t)sum_v;
    }

    int mm_l2in = 0;
    for (int i = 0; i < L2_SIZE; i++) {
        if (l2_in_s[i] != l2_in_v[i]) {
            std::cerr << "L1.L2 dot mismatch @" << i
                       << " scalar=" << l2_in_s[i] << " simd=" << l2_in_v[i] << "\n";
            mm_l2in++;
        }
    }
    std::cerr << "L1.L2 dot mismatches: " << mm_l2in << " / " << L2_SIZE << "\n";

    // ============================================================
    // Stage 4: L2 activation (screlu)
    // ============================================================
    int32_t l2_act_s[L2_SIZE];
    alignas(32) int32_t l2_act_v[L2_SIZE];
    for (int i = 0; i < L2_SIZE; i++)
        l2_act_s[i] = screlu(l2_in_s[i], QP * QB);
    activate_screlu32(l2_in_v, l2_act_v, L2_SIZE, QP * QB);

    int mm_act2 = 0;
    for (int i = 0; i < L2_SIZE; i++) {
        if (l2_act_s[i] != l2_act_v[i]) {
            std::cerr << "L2 activation mismatch @" << i
                       << " scalar=" << l2_act_s[i] << " simd=" << l2_act_v[i] << "\n";
            mm_act2++;
        }
    }
    std::cerr << "L2 activation mismatches: " << mm_act2 << " / " << L2_SIZE << "\n";

    // ============================================================
    // Stage 5: L2 . L3 (dot product with l2w, dequant + bias)
    // ============================================================
    int64_t l3_in_s[L3_SIZE];
    int32_t l3_in_v[L3_SIZE];
    for (int o = 0; o < L3_SIZE; o++) {
        const int8_t* w = l2w[bucket * L3_SIZE + o];
        const int32_t bias = l2b[bucket * L3_SIZE + o];

        int64_t sum_s = 0;
        for (int i = 0; i < L2_SIZE; i++)
            sum_s += (int64_t)l2_act_s[i] * (int64_t)w[i];
        sum_s /= (int64_t)(QP * QB);
        sum_s += bias;
        l3_in_s[o] = sum_s;

        int64_t sum_v = dot_i32_i8_widen(l2_act_v, w, L2_SIZE);
        sum_v /= (QP * QB);
        sum_v += bias;
        l3_in_v[o] = (int32_t)sum_v;
    }

    int mm_l3in = 0;
    for (int i = 0; i < L3_SIZE; i++) {
        if (l3_in_s[i] != (int64_t)l3_in_v[i]) {
            std::cerr << "L2.L3 dot mismatch @" << i
                       << " scalar=" << l3_in_s[i] << " simd=" << l3_in_v[i] << "\n";
            mm_l3in++;
        }
    }
    std::cerr << "L2.L3 dot mismatches: " << mm_l3in << " / " << L3_SIZE << "\n";

    // ============================================================
    // Stage 6: L3 activation (screlu, 64-bit)
    // ============================================================
    int64_t l3_act_s[L3_SIZE];
    alignas(32) int64_t l3_act_v[L3_SIZE];
    for (int i = 0; i < L3_SIZE; i++)
        l3_act_s[i] = screlu(l3_in_s[i], (int64_t)(QP * QB * QC));
    activate_screlu64(l3_in_v, l3_act_v, L3_SIZE, QP * QB * QC);

    int mm_act3 = 0;
    for (int i = 0; i < L3_SIZE; i++) {
        if (l3_act_s[i] != l3_act_v[i]) {
            std::cerr << "L3 activation mismatch @" << i
                       << " scalar=" << l3_act_s[i] << " simd=" << l3_act_v[i] << "\n";
            mm_act3++;
        }
    }
    std::cerr << "L3 activation mismatches: " << mm_act3 << " / " << L3_SIZE << "\n";

    // ============================================================
    // Stage 7: L3 . output (dot product with l3w, dequant + bias + scale)
    // ============================================================
    int64_t out_s = 0;
    for (int i = 0; i < L3_SIZE; i++)
        out_s += (int64_t)l3_act_s[i] * (int64_t)l3w[bucket][i];
    out_s /= (int64_t)(QP * QB * QC);
    out_s += l3b[bucket];
    out_s *= SCALE;
    out_s /= (int64_t)(QP * QB * QC * QC);

    int64_t out_v = dot_i64_i8(l3_act_v, l3w[bucket], L3_SIZE);
    out_v /= (int64_t)(QP * QB * QC);
    out_v += (int64_t)l3b[bucket];
    out_v *= SCALE;
    out_v /= (int64_t)(QP * QB * QC * QC);

    std::cerr << "final output: scalar=" << out_s << " simd=" << out_v
               << (out_s != out_v ? "  <-- MISMATCH" : "") << "\n";

    // ============================================================
    // Summary
    // ============================================================
    int total = mm_act1 + mm_pair + mm_l2in + mm_act2 + mm_l3in + mm_act3 + (out_s != out_v ? 1 : 0);
    std::cerr << "=== debug_simd summary: " << total << " total mismatches across all stages ===\n";
}

void NNUE::debug_acc_full(const Accumulator& acc, const std::string& name) const {
    int32_t sum = 0, minv = acc.vals[0], maxv = acc.vals[0];
    for (int i = 0; i < L1_SIZE; ++i) {
        sum += acc.vals[i];
        if (acc.vals[i] < minv) minv = acc.vals[i];
        if (acc.vals[i] > maxv) maxv = acc.vals[i];
    }
    std::cout << "[DEBUG] Acc " << name << " sum=" << sum
              << " min=" << minv << " max=" << maxv << " first8=[";
    for (int i = 0; i < 8; ++i) std::cout << acc.vals[i] << (i < 7 ? "," : "");
    std::cout << "]\n";
}

// Utility: Compare two accumulators and print differing feature indices and values

static void decode_halfka_feature(int f, bool ntm) {
    int bucket = f / 768;
    int rel = f % 768;

    int rank = bucket / 4;
    int file = bucket % 4;

    // We don't know the original king file from the bucket alone.
    // The canonical bucket represents files a-d, with e-h folded
    // onto them.
    //
    // Therefore this decoder reports the canonical king square.
    int canonical_king_sq = rank * 8 + file;

    int color_block = rel >= 384 ? 1 : 0;

    int x = rel % 384;
    int piece = x / 64;
    int sq = x % 64;

    if (ntm) {
        color_block ^= 1;
        sq ^= 56;
    }

    std::cerr
        << "feature=" << f
        << " bucket=" << bucket
        << " canonical_king_sq=" << canonical_king_sq
        << " piece=" << piece
        << " sq=" << sq
        << " color=" << color_block
        << "\n";
}

static void debug_diff_features_full(const Accumulator& incr,
                                     const Accumulator& full,
                                     const char* label) {
    std::set<int> incr_set(
        incr.active_features.begin(),
        incr.active_features.end());

    std::set<int> full_set(
        full.active_features.begin(),
        full.active_features.end());

    std::cerr << "   --- Feature Differences (" << label << ") ---\n";

    for (int f : incr_set) {
        if (full_set.find(f) == full_set.end())
            std::cerr << "      ONLY IN INCR: " << f << "\n";
    }

    for (int f : full_set) {
        if (incr_set.find(f) == incr_set.end())
            std::cerr << "      ONLY IN FULL: " << f << "\n";
    }

    decode_halfka_feature(46413, false);
    decode_halfka_feature(46069, true);

    std::cerr << "      incr feature count = " << incr_set.size() << "\n";
    std::cerr << "      full feature count = " << full_set.size() << "\n";
}


// ============================================================
// DEBUG AFTER MAKE
// ============================================================
void NNUE::debug_check_incr_vs_full_after_make(
    const Board& before, const Move& mv, bool is_king_move)
{
    Board b_after = before;
    b_after.MakeMove(mv);

    // Remember the real production accumulator values.
    Accumulator real_stm = acc_stm();
    Accumulator real_ntm = acc_ntm();

    // Simulate production incremental MAKE directly on the
    // production accumulators, then snapshot the result.
    if (is_king_move)
        build_halfka_accumulators(b_after);
    else
        on_make_move_halfka(before, mv);

    Accumulator acc_stm_incr = acc_stm();
    Accumulator acc_ntm_incr = acc_ntm();

    // Independent full rebuild, unchanged from before
    Accumulator acc_stm_full, acc_ntm_full;
    int w_king_sq = b_after.kingSquare(true);
    int b_king_sq = b_after.kingSquare(false);
    acc_stm_full.init_bias(l0b);
    acc_ntm_full.init_bias(l0b);

    U64 bb = b_after.colorBitboards[0] | b_after.colorBitboards[1];
    while (bb) {
        int sq = getLSB(bb); bb &= bb - 1;
        int pc = b_after.getMovedPiece(sq);
        int pc_c = b_after.getSideAt(sq);
        const int base_stm = stm_base(w_king_sq), base_ntm = ntm_base(b_king_sq);
        const int flip_stm = stm_flip(w_king_sq), flip_ntm = ntm_flip(b_king_sq);
        acc_stm_full.add_feature(feature_index_stm_halfka(sq, pc, pc_c, base_stm, flip_stm), l0w);
        acc_ntm_full.add_feature(feature_index_ntm_halfka(sq, pc, pc_c, base_ntm, flip_ntm), l0w);
    }

    acc_stm() = acc_stm_incr;
    acc_ntm() = acc_ntm_incr;
    int incr_eval = evaluate(b_after.is_white_move, b_after.colorBitboards[0] | b_after.colorBitboards[1]);

    acc_stm() = acc_stm_full;
    acc_ntm() = acc_ntm_full;
    int full_eval = evaluate(b_after.is_white_move, b_after.colorBitboards[0] | b_after.colorBitboards[1]);

    // Restore production state before any abort()
    acc_stm() = real_stm;
    acc_ntm() = real_ntm;

    // ------------------------------------------------------------
    // Compare
    // ------------------------------------------------------------

    if (abs(full_eval - incr_eval) > 0) {

        std::cerr
            << "\n[NNUE DEBUG] MISMATCH AFTER UNMAKE: "
            << mv.uci()
            << " full=" << full_eval
            << " incr=" << incr_eval
            << "\n";

        debug_diff_features_full(
            acc_stm_incr,
            acc_stm_full,
            "STM"
        );

        debug_diff_features_full(
            acc_ntm_incr,
            acc_ntm_full,
            "NTM"
        );

        abort();
    }
}

// ============================================================
// DEBUG AFTER UNMAKE
// ============================================================
void NNUE::debug_check_incr_vs_full_after_unmake(
    const Board& board_with_move,
    const Move& mv,
    bool is_king_move)
{
    // Production state on entry:
    //   board  = POST-MOVE
    //   acc    = POST-MOVE
    //
    // This function must leave the production state completely
    // untouched.

    Board b_before = board_with_move;
    b_before.UnmakeMove(mv);

    // Save the real production accumulator values.
    Accumulator acc_stm_real = acc_stm();
    Accumulator acc_ntm_real = acc_ntm();

    // ------------------------------------------------------------
    // Simulate production incremental UNMAKE directly on the
    // production accumulators â€” there's no pointer indirection
    // to redirect to a scratch copy anymore, so we mutate
    // acc_stm()/acc_ntm() in place and snapshot the result.
    // ------------------------------------------------------------

    if (is_king_move) {
        // Production:
        //   board.UnmakeMove()
        //   build_halfka_accumulators(before)

        build_halfka_accumulators(b_before);
    } else {
        // Production:
        //   on_unmake_move_halfka(post_board, mv)
        //   board.UnmakeMove()

        on_unmake_move_halfka(board_with_move, mv);
    }

    // Snapshot the incrementally-produced result before acc_stm()/
    // acc_ntm() get overwritten again below for the full rebuild.
    Accumulator acc_stm_incr = acc_stm();
    Accumulator acc_ntm_incr = acc_ntm();

    // ------------------------------------------------------------
    // Build completely independent full PRE-MOVE accumulators
    // ------------------------------------------------------------

    Accumulator acc_stm_full;
    Accumulator acc_ntm_full;

    int w_king_sq = b_before.kingSquare(true);
    int b_king_sq = b_before.kingSquare(false);

    acc_stm_full.init_bias(l0b);
    acc_ntm_full.init_bias(l0b);

    U64 bb = b_before.colorBitboards[0] |
             b_before.colorBitboards[1];

    while (bb) {
        int sq = getLSB(bb);
        bb &= bb - 1;

        int pc    = b_before.getMovedPiece(sq);
        int color = b_before.getSideAt(sq);

        const int base_stm = stm_base(w_king_sq);
        const int base_ntm = ntm_base(b_king_sq);
        const int flip_stm = stm_flip(w_king_sq);
        const int flip_ntm = ntm_flip(b_king_sq);

        acc_stm_full.add_feature(
            feature_index_stm_halfka(
                sq, pc, color, base_stm, flip_stm),
            l0w
        );

        acc_ntm_full.add_feature(
            feature_index_ntm_halfka(
                sq, pc, color, base_ntm, flip_ntm),
            l0w
        );
    }

    // ------------------------------------------------------------
    // Evaluate simulated incremental result
    // ------------------------------------------------------------

    acc_stm() = acc_stm_incr;
    acc_ntm() = acc_ntm_incr;
    int incr_eval = evaluate(b_before.is_white_move, b_before.colorBitboards[0] | b_before.colorBitboards[1]);

    acc_stm() = acc_stm_full;
    acc_ntm() = acc_ntm_full;
    int full_eval = evaluate(b_before.is_white_move, b_before.colorBitboards[0] | b_before.colorBitboards[1]);

    // Restore production state before any abort()
    acc_stm() = acc_stm_real;
    acc_ntm() = acc_ntm_real;

    // ------------------------------------------------------------
    // Compare
    // ------------------------------------------------------------

    if (abs(full_eval - incr_eval) > 0) {

        std::cerr
            << "\n[NNUE DEBUG] MISMATCH AFTER UNMAKE: "
            << mv.uci()
            << " full=" << full_eval
            << " incr=" << incr_eval
            << "\n";

        debug_diff_features_full(
            acc_stm_incr,
            acc_stm_full,
            "STM"
        );

        debug_diff_features_full(
            acc_ntm_incr,
            acc_ntm_full,
            "NTM"
        );

        abort();
    }
}

void NNUE::debug_expected_changes(const Board &before,
                            const Move &m,
                            const Board &after) {

    auto stm_before = before.move_color;
    auto stm_after  = after.move_color;

    int movingPiece = before.getMovedPiece(m.StartSquare());
    int capturedPiece = before.getCapturedPiece(m.TargetSquare());

    int w_king_sq = before.kingSquare(true);
    int b_king_sq = before.kingSquare(false);

    const int base_stm = stm_base(w_king_sq);
    const int base_ntm = ntm_base(b_king_sq);
    const int flip_stm = stm_flip(w_king_sq);
    const int flip_ntm = ntm_flip(b_king_sq);

    std::cerr << "\n[EXPECTED NNUE CHANGES]\n";

    // Remove from old STM (source)
    std::cerr << "Remove moved (STM old): "
              << feature_index_stm_halfka(m.StartSquare(), movingPiece, stm_before, base_stm, flip_stm) << "\n";

    // Add into old STM (target)
    std::cerr << "Add moved (STM old): "
              << feature_index_stm_halfka(m.TargetSquare(), movingPiece, stm_before, base_stm, flip_stm) << "\n";

    if (capturedPiece != -1) {
        std::cerr << "Remove captured (NTM old): "
                  << feature_index_ntm_halfka(m.TargetSquare(), capturedPiece, stm_before ^ 1, base_ntm, flip_ntm) << "\n";
    }

    // NEW STM perspective (flipped)
    std::cerr << "Re-add moved under new POV (NTM old side): "
              << feature_index_ntm_halfka(m.TargetSquare(), movingPiece, stm_after, base_ntm, flip_ntm) << "\n\n";
}

bool NNUE::check_active_features_consistency(const Accumulator& incr,
                                             const Accumulator& full,
                                             const char* name,
                                             bool abort_on_mismatch) {

    // Convert unordered_set to sorted vector
    std::vector<int> incr_vec(incr.active_features.begin(), incr.active_features.end());
    std::vector<int> full_vec(full.active_features.begin(), full.active_features.end());
    std::sort(incr_vec.begin(), incr_vec.end());
    std::sort(full_vec.begin(), full_vec.end());

    if (incr_vec != full_vec) {
        std::cerr << "[NNUE FEATURE MISMATCH] Accumulator: " << name << "\n";

        std::set<int> incr_set(incr_vec.begin(), incr_vec.end());
        std::set<int> full_set(full_vec.begin(), full_vec.end());

        std::vector<int> only_in_incr, only_in_full;
        std::set_difference(incr_set.begin(), incr_set.end(),
                            full_set.begin(), full_set.end(),
                            std::back_inserter(only_in_incr));
        std::set_difference(full_set.begin(), full_set.end(),
                            incr_set.begin(), incr_set.end(),
                            std::back_inserter(only_in_full));

        // Decode features based on name (STM vs NTM)
        auto decode_feature = [&](int f) {
            int color, piece, sq;
            if (std::string(name) == "STM") {
                color = (f >= 384) ? 1 : 0;
                int idx_rel = (f >= 384) ? f - 384 : f;
                piece = idx_rel / 64;
                sq = idx_rel % 64;
            } else { // NTM
                color = (f < 384) ? 1 : 0;
                int idx_rel = (f < 384) ? f : f - 384;
                piece = idx_rel / 64;
                sq = idx_rel % 64;
                sq ^= 56;  // flip square for NTM perspective
            }
            return std::make_tuple(piece, sq, color);
        };

        auto print_decoded = [&](const std::vector<int>& vec) {
            for (int f : vec) {
                auto [piece, sq, color] = decode_feature(f);
                char file = static_cast<char>('a' + (sq % 8));
                char rank = static_cast<char>('1' + (sq / 8));
                std::cerr << "  idx=" << f
                          << " piece=" << piece
                          << " color=" << (color ? "black" : "white")
                          << " square=" << file << rank
                          << "\n";
            }
        };

        if (!only_in_incr.empty()) {
            std::cerr << "  Features only in incremental build:\n";
            print_decoded(only_in_incr);
        }

        if (!only_in_full.empty()) {
            std::cerr << "  Features only in full build:\n";
            print_decoded(only_in_full);
        }

        std::cerr << "  Total incremental: " << incr_vec.size()
                  << ", total full: " << full_vec.size() << "\n";

        if (abort_on_mismatch) abort();

        return false;
    }

    return true;
}


// Usage example inside NNUE class:
// Call after make/unmake move
void NNUE::debug_check_features_after_move(const Board& b) {
    NNUE nnue_full = *this;
    nnue_full.build_halfka_accumulators(b);

    bool stm_correct; bool ntm_correct;

    stm_correct = check_active_features_consistency(acc_stm(), nnue_full.acc_stm(), "STM", false);
    ntm_correct = check_active_features_consistency(acc_ntm(), nnue_full.acc_ntm(), "NTM", false);

    if (!stm_correct || !ntm_correct) {
        b.allGameMoves.back().PrintMove();
        std::cout << "white pieces" << std::endl; print_bitboard(b.colorBitboards[0]); 
        std::cout << "black pieces" << std::endl; print_bitboard(b.colorBitboards[1]); 
        abort();
    }
}

#endif
