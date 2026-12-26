#pragma once

#include <array>
#include <cstdint>

namespace mitsuba::z_indexing {

// ZHash selects one of the 24 permutations of quadrants 0..3, in lexicographic
// order. Use 32-bit entries so all variants can gather from the same layout.
inline constexpr std::array<uint32_t, 24 * 4> zhash_permutations = {
    0, 1, 2, 3,
    0, 1, 3, 2,
    0, 2, 1, 3,
    0, 2, 3, 1,
    0, 3, 1, 2,
    0, 3, 2, 1,
    1, 0, 2, 3,
    1, 0, 3, 2,
    1, 2, 0, 3,
    1, 2, 3, 0,
    1, 3, 0, 2,
    1, 3, 2, 0,
    2, 0, 1, 3,
    2, 0, 3, 1,
    2, 1, 0, 3,
    2, 1, 3, 0,
    2, 3, 0, 1,
    2, 3, 1, 0,
    3, 0, 1, 2,
    3, 0, 2, 1,
    3, 1, 0, 2,
    3, 1, 2, 0,
    3, 2, 0, 1,
    3, 2, 1, 0,
};

// Q-ART (Ahmed, 2025, doi:10.2312/cgvc.20251215), SZ-Z reference parameters.
// Each row holds four (next symbol, XOR contribution) pairs, one per input
// quadrant q = x + 2y. The contribution combines the symbol's XOR word with
// its binary matrix product Mq in bits 31..30: word ^ (Mq << 30).
using QARTTransitionTable = std::array<uint32_t, 256 * 4 * 2>;
extern const QARTTransitionTable qart_transitions;

} // namespace mitsuba::z_indexing
