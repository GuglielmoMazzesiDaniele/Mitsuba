#pragma once

#include <cstdint>
#include <optional>
#include <vector>

namespace mitsuba::sz {

// Each integer stores one row. Bit c is the entry in column c.
using BinaryMatrix = std::vector<uint32_t>;

// Multiply equally sized square binary matrices of order at most 32.
BinaryMatrix gf2_matmul(const BinaryMatrix & A, const BinaryMatrix & B);

// Invert a square binary matrix of order at most 32, or return no value if singular.
std::optional<BinaryMatrix> gf2_inverse(const BinaryMatrix &matrix);

}
