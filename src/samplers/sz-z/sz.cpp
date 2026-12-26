#include "sz.h"
#include "sz-tables.h"

#include <array>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

namespace mitsuba::sz {
namespace {

using Alphabet = std::vector<BinaryMatrix>;

// The Python builder uses NumPy's SeedSequence and PCG64. Reproduce its
// integer draws so a generator_seed selects the same alphabet in both ports.
class AlphabetRng {
public:
    explicit AlphabetRng(uint64_t seed) {
        std::array<uint32_t, 4> pool{ uint32_t(seed), uint32_t(seed >> 32), 0, 0 };
        uint32_t mixer = 0x43b0d7e5u;
        auto hash = [&mixer](uint32_t value, uint32_t multiplier) {
            value ^= mixer;
            mixer *= multiplier;
            value *= mixer;
            return value ^ (value >> 16);
        };

        for (uint32_t &word : pool)
            word = hash(word, 0x931e8875u);
        for (size_t i = 0; i < pool.size(); ++i) {
            for (size_t j = 0; j < pool.size(); ++j) {
                if (i == j)
                    continue;
                uint32_t value = 0xca01f9ddu * pool[j] -
                                 0x4973f715u * hash(pool[i], 0x931e8875u);
                pool[j] = value ^ (value >> 16);
            }
        }

        mixer = 0x8b51f9ddu;
        std::array<uint64_t, 4> words;
        for (size_t i = 0; i < words.size(); ++i) {
            uint32_t low = hash(pool[(2 * i) % pool.size()], 0x58f38dedu);
            uint32_t high = hash(pool[(2 * i + 1) % pool.size()], 0x58f38dedu);
            words[i] = (uint64_t(high) << 32) | low;
        }

        m_increment_low = (words[3] << 1) | 1u;
        m_increment_high = (words[2] << 1) | (words[3] >> 63);
        m_state_low = words[1] + m_increment_low;
        m_state_high = words[0] + m_increment_high + (m_state_low < words[1]);
        advance();
    }

    uint64_t next_uint64() {
        advance();
        uint64_t value = m_state_high ^ m_state_low;
        uint32_t shift = uint32_t(m_state_high >> 58);
        return (value >> shift) | (value << ((64u - shift) & 63u));
    }

    uint32_t next_uint32() {
        if (m_buffered_high) {
            uint32_t value = *m_buffered_high;
            m_buffered_high.reset();
            return value;
        }
        uint64_t value = next_uint64();
        m_buffered_high = uint32_t(value >> 32);
        return uint32_t(value);
    }

    uint32_t inclusive(uint32_t maximum) {
        uint32_t mask = 1;
        while (mask < maximum)
            mask = (mask << 1) | 1u;

        uint32_t value;
        do {
            value = next_uint32() & mask;
        } while (value > maximum);
        return value;
    }

private:
    void advance() {
        // Advance the PCG XSL RR 128/64 state using two 64-bit words.
        constexpr uint64_t multiplier_high = 0x2360ed051fc65da4ull;
        constexpr uint64_t multiplier_low = 0x4385df649fccf645ull;
        uint64_t a0 = uint32_t(m_state_low), a1 = m_state_low >> 32,
                 b0 = uint32_t(multiplier_low), b1 = multiplier_low >> 32;
        uint64_t middle = a0 * b1 + ((a0 * b0) >> 32);
        uint64_t carry = (a1 * b0 + uint32_t(middle)) >> 32;
        uint64_t product_low = m_state_low * multiplier_low;
        uint64_t product_high = a1 * b1 + (middle >> 32) + carry +
                                m_state_high * multiplier_low +
                                m_state_low * multiplier_high;

        m_state_low = product_low + m_increment_low;
        m_state_high = product_high + m_increment_high + (m_state_low < product_low);
    }

    uint64_t m_state_low, m_state_high;
    uint64_t m_increment_low, m_increment_high;
    std::optional<uint32_t> m_buffered_high;
};

bool uses_default_generators(const GeneratorParameters &parameters) {
    return parameters.starting_q == default_starting_q &&
           parameters.levels == default_levels &&
           parameters.resolution == default_resolution &&
           parameters.seed == default_generator_seed &&
           parameters.ensemble == default_ensemble;
}

void validate_parameters(const GeneratorParameters &parameters) {
    uint32_t q = parameters.starting_q;
    if (q == 0 || q > 32)
        throw std::invalid_argument("SZ starting_q must be between 1 and 32.");

    for (uint32_t level = 0; level < parameters.levels; ++level) {
        if (q > 16)
            throw std::invalid_argument("SZ nesting would exceed the 32-bit matrix width.");
        q *= 2;
    }

    if (parameters.resolution == 0 || parameters.resolution > 32 / q)
        throw std::invalid_argument("SZ resolution must produce a matrix width between 1 and 32.");

    // Dr.Jit gathers columns using a 32-bit index into the flattened table.
    uint64_t column_count = (uint64_t(1) << q) * q * parameters.resolution;
    if (column_count > std::numeric_limits<uint32_t>::max())
        throw std::invalid_argument("SZ generator table is too large for 32-bit column indexing.");

}

BinaryMatrix identity(uint32_t width) {
    BinaryMatrix matrix(width);
    for (uint32_t row = 0; row < width; ++row)
        matrix[row] = 1u << row;
    return matrix;
}

// Multiplying a binary row by B selects and XORs its corresponding rows.
uint32_t multiply_row(uint32_t row, const uint32_t *rows) {
    uint32_t result = 0;
    for (uint32_t column = 0; row != 0; ++column, row >>= 1)
        if (row & 1u)
            result ^= rows[column];
    return result;
}

BinaryMatrix gf2_matmul(const BinaryMatrix &A, const BinaryMatrix &B) {
    BinaryMatrix C(A.size());
    for (size_t row = 0; row < A.size(); ++row)
        C[row] = multiply_row(A[row], B.data());
    return C;
}

BinaryMatrix gf2_add(const BinaryMatrix &A, const BinaryMatrix &B) {
    BinaryMatrix C(A.size());
    for (size_t row = 0; row < A.size(); ++row)
        C[row] = A[row] ^ B[row];
    return C;
}

std::optional<BinaryMatrix> gf2_inverse(const BinaryMatrix &matrix) {
    uint32_t width = uint32_t(matrix.size());
    BinaryMatrix left = matrix, right = identity(width);

    for (uint32_t column = 0; column < width; ++column) {
        uint32_t pivot = column, bit = 1u << column;
        while (pivot < width && (left[pivot] & bit) == 0)
            ++pivot;
        if (pivot == width)
            return std::nullopt;

        // Apply the row operations to both halves of [A | I].
        std::swap(left[column], left[pivot]);
        std::swap(right[column], right[pivot]);
        for (uint32_t row = 0; row < width; ++row) {
            if (row != column && (left[row] & bit)) {
                left[row] ^= left[column];
                right[row] ^= right[column];
            }
        }
    }
    return right;
}

Alphabet alpha_search(uint32_t q, uint32_t max_attempts, AlphabetRng &rng) {
    BinaryMatrix zero(q), one = identity(q);
    uint32_t size = 1u << q;

    for (uint32_t attempt = 0; attempt < max_attempts; ++attempt) {
        BinaryMatrix lower = one, upper = one;
        uint32_t buffer = 0, remaining = 0;
        for (uint32_t row = 0; row < q; ++row) {
            uint32_t bits = 0;
            for (uint32_t column = 0; column < q; ++column) {
                // NumPy's bounded uint8 draw in [0, 2) takes one bit per byte.
                if (remaining == 0) {
                    buffer = rng.next_uint32();
                    remaining = 4;
                }
                bits |= ((buffer >> 7) & 1u) << column;
                buffer >>= 8;
                --remaining;
            }
            lower[row] |= bits & ((1u << row) - 1);
            upper[row] |= bits & (~0u << (row + 1));
        }

        // A row permutation of L*U preserves invertibility.
        BinaryMatrix alpha = gf2_matmul(lower, upper);
        for (uint32_t row = q - 1; row > 0; --row)
            std::swap(alpha[row], alpha[rng.inclusive(row)]);

        // A primitive alphabet contains zero and all size - 1 distinct powers.
        Alphabet symbols;
        symbols.reserve(size);
        symbols.push_back(zero);
        std::vector<bool> occupied(size, false);
        occupied[0] = true;

        BinaryMatrix power = one;
        while (symbols.size() < size && !occupied[power[0]]) {
            occupied[power[0]] = true;
            symbols.push_back(power);
            power = gf2_matmul(power, alpha);
        }
        if (symbols.size() == size && power == one)
            return symbols;
    }
    throw std::runtime_error("SZ AlphaSearch exhausted max_attempts.");
}

void sort_nested_alphabet(Alphabet &symbols, uint32_t band_size) {
    std::vector<uint32_t> slots(symbols.size());
    for (uint32_t i = 0; i < symbols.size(); ++i)
        slots[symbols[i][0]] = i;

    // Each second half is the first half translated by its first symbol.
    for (; band_size < symbols.size(); band_size *= 2) {
        uint32_t offset = symbols[band_size][0];
        for (uint32_t i = 1; i < band_size; ++i) {
            uint32_t destination = band_size + i;
            uint32_t key = offset ^ symbols[i][0], displaced = symbols[destination][0];
            std::swap(symbols[destination], symbols[slots[key]]);
            slots[displaced] = slots[key];
            slots[key] = destination;
        }
    }
}

std::optional<Alphabet> expand_embedded_alphabet(const Alphabet &embedded,
                                                 const BinaryMatrix &candidate) {
    size_t expected_size = size_t(1) << candidate.size();
    Alphabet symbols = embedded;
    symbols.reserve(expected_size);
    std::vector<int32_t> slots(expected_size, -1);
    for (size_t i = 0; i < symbols.size(); ++i)
        slots[symbols[i][0]] = int32_t(i);

    auto insert = [&](BinaryMatrix symbol) {
        int32_t &slot = slots[symbol[0]];
        if (slot >= 0)
            return symbols[slot] == symbol;
        slot = int32_t(symbols.size());
        symbols.push_back(std::move(symbol));
        return true;
    };

    if (!insert(candidate))
        return std::nullopt;

    // The candidate has already been checked to generate a field over the
    // embedded alphabet. Once every slot is filled, the field is complete.
    for (size_t i = embedded.size(); i < symbols.size() && symbols.size() < expected_size; ++i) {
        const BinaryMatrix &symbol = symbols[i];
        auto inverse = gf2_inverse(symbol);
        if (!inverse || !insert(std::move(*inverse)) ||
            !insert(gf2_matmul(symbol, symbol)))
            return std::nullopt;

        for (size_t j = 1; j < i && symbols.size() < expected_size; ++j) {
            if (!insert(gf2_add(symbol, symbols[j])) ||
                !insert(gf2_matmul(symbol, symbols[j])))
                return std::nullopt;
        }
    }

    if (symbols.size() == expected_size)
        return symbols;
    return std::nullopt;
}

bool defines_quadratic_extension(const BinaryMatrix &a, const BinaryMatrix &b,
                                 const BinaryMatrix &c) {
    // The candidate [[a, b], [c, 0]] has polynomial x² + a*x + b*c.
    // For nonzero a, it is irreducible exactly when Tr(b*c / a²) = 1.
    const BinaryMatrix inverse_a = *gf2_inverse(a);
    BinaryMatrix term = gf2_matmul(gf2_matmul(b, c),
                                   gf2_matmul(inverse_a, inverse_a));
    BinaryMatrix trace = term;
    for (size_t i = 1; i < a.size(); ++i) {
        term = gf2_matmul(term, term);
        trace = gf2_add(trace, term);
    }
    return trace[0] == 1u;
}

Alphabet enlarge_alphabet(const Alphabet &small, uint32_t max_attempts,
                          AlphabetRng &rng) {
    uint32_t q = uint32_t(small.front().size()), size = uint32_t(small.size());
    Alphabet embedded;
    embedded.reserve(size);
    for (const BinaryMatrix &symbol : small) {
        // Embed the squared symbol on both diagonal blocks (Eq. 31).
        BinaryMatrix square = gf2_matmul(symbol, symbol), larger(2 * q);
        for (uint32_t row = 0; row < q; ++row) {
            larger[row] = square[row];
            larger[row + q] = square[row] << q;
        }
        embedded.push_back(std::move(larger));
    }

    uint32_t mask = size - 1;
    for (uint32_t attempt = 0; attempt < max_attempts; ++attempt) {
        uint64_t draw = rng.next_uint64();
        uint32_t a = uint32_t(draw) & mask,
                 b = uint32_t(draw >> q) & mask,
                 c = uint32_t(draw >> (2 * q)) & mask;
        if (a == 0 || b == 0 || c == 0)
            continue;
        if (!defines_quadratic_extension(small[a], small[b], small[c]))
            continue;

        BinaryMatrix candidate(2 * q);
        for (uint32_t row = 0; row < q; ++row) {
            candidate[row] = small[a][row] | (small[b][row] << q);
            candidate[row + q] = small[c][row];
        }

        auto alphabet = expand_embedded_alphabet(embedded, candidate);
        if (alphabet) {
            sort_nested_alphabet(*alphabet, size);
            return std::move(*alphabet);
        }
    }
    throw std::runtime_error("SZ alphabet enlargement exhausted max_attempts.");
}

BinaryMatrix pascal_generator(const BinaryMatrix &symbol, uint32_t resolution) {
    uint32_t q = uint32_t(symbol.size());
    BinaryMatrix generator(q * resolution);

    BinaryMatrix power = identity(q);
    for (uint32_t exponent = 0; exponent < resolution; ++exponent) {
        for (uint32_t i = 0; i + exponent < resolution; ++i) {
            uint32_t j = i + exponent;
            // Lucas's theorem gives binomial(j, i) modulo two.
            if ((i & j) != i)
                continue;
            for (uint32_t row = 0; row < q; ++row)
                generator[i * q + row] |= power[row] << (j * q);
        }
        if (exponent + 1 < resolution)
            power = gf2_matmul(power, symbol);
    }
    return generator;
}

void restore_nested_generators(GeneratorMatrices &generators,
                               const Alphabet &alphabet, bool ensemble) {
    uint32_t q = uint32_t(alphabet.front().size()),
             width = uint32_t(generators.front().size()),
             band_size = uint32_t(alphabet.size()),
             band_end = ensemble ? uint32_t(generators.size()) : band_size;
    for (uint32_t dim = 0; dim < band_end; ++dim) {
        BinaryMatrix &generator = generators[dim];
        const BinaryMatrix &symbol = alphabet[dim % band_size];
        // Left multiply by Eq. 32. Each upper half receives a linear
        // combination of the lower half of the same block.
        for (uint32_t start = 0; start < width; start += 2 * q)
            for (uint32_t row = 0; row < q; ++row)
                generator[start + row] ^=
                    multiply_row(symbol[row], generator.data() + start + q);
    }
}

} // namespace

GeneratorMatrices build_sz_sequence(const GeneratorParameters &parameters) {
    validate_parameters(parameters);
    AlphabetRng rng(parameters.seed);
    Alphabet alphabet = alpha_search(parameters.starting_q,
                                     parameters.max_attempts, rng);
    sort_nested_alphabet(alphabet, 2);

    std::vector<Alphabet> nested_alphabets;
    for (uint32_t level = 0; level < parameters.levels; ++level) {
        nested_alphabets.push_back(std::move(alphabet));
        alphabet = enlarge_alphabet(nested_alphabets.back(),
                                    parameters.max_attempts, rng);
    }

    GeneratorMatrices generators;
    generators.reserve(alphabet.size());
    for (const BinaryMatrix &symbol : alphabet)
        generators.push_back(pascal_generator(symbol, parameters.resolution));

    for (auto level = nested_alphabets.rbegin(); level != nested_alphabets.rend(); ++level)
        restore_nested_generators(generators, *level, parameters.ensemble);

    return generators;
}

PackedGenerators build_packed_generators(const GeneratorParameters &parameters) {
    if (uses_default_generators(parameters)) {
        return { default_dimension_count, default_columns_per_generator,
                 { default_generators.begin(), default_generators.end() } };
    }

    GeneratorMatrices generators = build_sz_sequence(parameters);
    uint32_t dimensions = uint32_t(generators.size()),
             width = uint32_t(generators.front().size());
    PackedGenerators packed{ dimensions, width, {} };
    packed.columns.reserve(size_t(dimensions) * width);
    for (const BinaryMatrix &generator : generators) {
        for (uint32_t column = 0; column < width; ++column) {
            uint32_t word = 0;
            for (uint32_t row = 0; row < width; ++row)
                word |= ((generator[row] >> column) & 1u) << (width - 1 - row);
            packed.columns.push_back(word);
        }
    }
    return packed;
}

} // namespace mitsuba::sz
