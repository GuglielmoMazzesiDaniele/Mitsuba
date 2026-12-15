#include "construction.h"

#include <cstddef>

namespace mitsuba::sz {

BinaryMatrix gf2_matmul(const BinaryMatrix &A, const BinaryMatrix &B) {
    BinaryMatrix C(A.size(), 0);

    // Compute each output row by XORing the selected rows of B.
    for (std::size_t row = 0; row < A.size(); ++row) {
        for (std::size_t column = 0; column < B.size(); ++column) {
            if (((A[row] >> column) & 1u) != 0u)
                C[row] ^= B[column];
        }
    }

    return C;
}

std::optional<BinaryMatrix> gf2_inverse(const BinaryMatrix &matrix) {
    const std::size_t width = matrix.size();
    BinaryMatrix left = matrix;
    BinaryMatrix right(width, 0);

    // Represent the augmented matrix [A | I] using two sets of packed rows.
    for (std::size_t row = 0; row < width; ++row)
        right[row] = 1u << row;

    for (std::size_t column = 0; column < width; ++column) {
        // Find a pivot with a one in the current column.
        std::size_t pivot = column;
        while (pivot < width && ((left[pivot] >> column) & 1u) == 0u)
            ++pivot;

        if (pivot == width)
            return std::nullopt;

        // Apply each row operation to both sides of the augmented matrix.
        std::swap(left[column], left[pivot]);
        std::swap(right[column], right[pivot]);

        for (std::size_t row = 0; row < width; ++row) {
            if (row != column && ((left[row] >> column) & 1u) != 0u) {
                left[row] ^= left[column];
                right[row] ^= right[column];
            }
        }
    }

    return right;
}

}
