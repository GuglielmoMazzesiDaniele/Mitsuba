#pragma once

#include <cstdint>
#include <vector>

namespace mitsuba::sz {

struct GeneratorParameters {
    uint32_t starting_q = 1;
    uint32_t levels = 3;
    uint32_t resolution = 4;
    uint64_t seed = 16;
    bool ensemble = true;
    uint32_t max_attempts = 1'000'000;
};

/// Each integer stores a row. Bit c is the entry in column c.
using BinaryMatrix = std::vector<uint32_t>;
using GeneratorMatrices = std::vector<BinaryMatrix>;

struct PackedGenerators {
    uint32_t dimension_count;
    uint32_t column_count;
    /// Dimension-major columns, with row zero in bit column_count - 1.
    std::vector<uint32_t> columns;
};

/// Return packed rows of the Pascal and nested generator matrices.
GeneratorMatrices build_sz_sequence(const GeneratorParameters &parameters);

/// Build packed columns, using the precomputed table for the default sequence.
PackedGenerators build_packed_generators(const GeneratorParameters &parameters);

} // namespace mitsuba::sz
