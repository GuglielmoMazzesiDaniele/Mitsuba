#pragma once

#include <mitsuba/core/random.h>
#include <drjit/array_traverse.h>
#include <drjit/dynamic.h>
#include <array>
#include <cstdint>

namespace mitsuba::scrambling {

/// Binary ART-Owen scrambling (Ahmed, Pharr and Wonka, 2023, Algorithm 2).
/// Each dimension has its own set of scrambling words and shares the grammar.
template <typename UInt32>
class ARTOwen {
    using Buffer = DynamicBuffer<UInt32>;
    static constexpr uint32_t symbol_count = 16;

    // Thue-Morse production rule. Each pair gives the children for bits 0
    // and 1.
    static constexpr std::array<uint32_t, 2 * symbol_count> children = {
        0, 3,  1, 2,  4,  7,  5,  6,  8, 11,  9, 10,  8, 13,  9, 12,
        0, 3,  1, 2,  4, 15,  5, 14,  4, 15,  5, 14,  8, 13,  9, 12
    };

public:
    ARTOwen(uint32_t dimensions, const UInt32 &seed)
        : m_dimensions(dimensions),
          m_children(dr::load<Buffer>(children.data(), children.size())) {
        set_seed(seed);
    }

    void set_seed(const UInt32 &seed) {
        // Allow different render seeds to reuse the same compiled kernel.
        Buffer key(seed);
        dr::make_opaque(key);

        // One deterministic word per (dimension, symbol) for the entire render.
        Buffer slots = dr::arange<Buffer>(m_dimensions * symbol_count);
        m_data = sample_tea_32(key, slots).first;

        // Compute the table once, avoiding repeated generation at each gather.
        dr::eval(m_data);
    }

    /// Only the leading bit_count bits of the result are requested.
    UInt32 scramble(UInt32 coordinate, UInt32 dimension, uint32_t bit_count) const {
        UInt32 offset = dimension * symbol_count;
        UInt32 result = coordinate, symbol = 0;
        for (uint32_t level = 0; level < bit_count; ++level) {
            // A symbol affects the current bit and all less significant bits.
            UInt32 word = dr::gather<UInt32>(m_data, offset + symbol);
            result ^= word >> level;

            // Follow the original coordinate, even when the output bit flipped.
            UInt32 bit = (coordinate >> (31 - level)) & 1u;
            symbol = dr::gather<UInt32>(m_children, 2u * symbol + bit);
        }
        return result;
    }

    DRJIT_TRAVERSE(ARTOwen, m_children, m_data)

private:
    uint32_t m_dimensions;
    Buffer m_children;
    Buffer m_data;
};

} // namespace mitsuba::scrambling
