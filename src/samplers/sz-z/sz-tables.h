#pragma once

#include <array>
#include <cstdint>

// Precomputed from the project's Python SZ constructor.
// starting_q=1, levels=3, resolution=8, seed=16, ensemble=true
// Each word packs the first 32 rows of one column of the 64 x 64 generator.
// Row zero is the most significant output bit. Column zero selects index bit zero.

namespace mitsuba::sz {

inline constexpr uint32_t default_starting_q = 1;
inline constexpr uint32_t default_levels = 3;
inline constexpr uint32_t default_resolution = 8;
inline constexpr uint32_t default_generator_seed = 16;
inline constexpr bool default_ensemble = true;

inline constexpr uint32_t default_dimension_count = 256;
inline constexpr uint32_t default_columns_per_generator = 64;

using GeneratorTable =
    std::array<uint32_t, default_dimension_count * default_columns_per_generator>;
extern const GeneratorTable default_generators;

} // namespace mitsuba::sz
