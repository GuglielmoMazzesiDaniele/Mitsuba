#pragma once

#include <mitsuba/core/logger.h>
#include <mitsuba/core/math.h>
#include <mitsuba/core/vector.h>
#include <drjit/morton.h>
#include <string_view>

namespace mitsuba::sz {

/// Map full-grid pixel coordinates to ranks, independently of the sample count.
class PixelOrder {
public:
    explicit PixelOrder(const std::string_view name) {
        if (name == "raster")
            m_mode = Mode::Raster;
        else if (name == "morton")
            m_mode = Mode::Morton;
        else if (name == "zhash")
            m_mode = Mode::ZHash;
        else
            Throw("Unknown pixel_order '%s'. Expected 'raster', 'morton' or 'zhash'.", name);
    }

    const char *name() const {
        if (m_mode == Mode::Raster)
            return "raster";
        return m_mode == Mode::Morton ? "morton" : "zhash";
    }

    template <typename Pixel>
    auto rank(const Pixel &pixel, const Vector<uint32_t, 2> &size) const {
        using UInt32 = dr::uint32_array_t<dr::value_t<Pixel>>;
        using UInt64 = dr::uint64_array_t<UInt32>;
        UInt32 x(pixel.x()), y(pixel.y());

        if (m_mode == Mode::Raster)
            return dr::mul_wide(y, size.x()) + UInt64(x);

        // A 32-bit Morton code holds 16 bits per axis, regardless of SPP.
        int depth = (int) math::log2i_ceil(dr::max(size));
        if (depth <= 16) {
            UInt32 code = dr::morton_encode(dr::Array<UInt32, 2>(x, y));
            return UInt64(m_mode == Mode::ZHash ? zhash(code, depth) : code);
        }

        UInt64 code = dr::morton_encode(dr::Array<UInt64, 2>(UInt64(x), UInt64(y)));
        return m_mode == Mode::ZHash ? zhash(code, depth) : code;
    }

    uint64_t max_rank(const Vector<uint32_t, 2> &size) const {
        if (m_mode != Mode::ZHash)
            return rank(size - 1u, size);

        // A shuffled rectangle can reach its maximum away from the last pixel.
        // At each level, take the highest-ranked child intersecting the film.
        int depth = (int) math::log2i_ceil(dr::max(size));
        uint32_t prefix = 0, x = 0, y = 0;
        uint64_t result = 0;
        for (int level = depth - 1; level >= 0; --level) {
            uint32_t best = 0, child = 0;
            for (uint32_t digit = 0; digit < 4; ++digit) {
                uint32_t cx = x | ((digit & 1u) << level);
                uint32_t cy = y | ((digit >> 1) << level);
                if (cx >= size.x() || cy >= size.y())
                    continue;
                uint32_t value = permute(prefix, digit);
                if (value > best) {
                    best = value;
                    child = digit;
                }
            }
            x |= (child & 1u) << level;
            y |= (child >> 1) << level;
            prefix = (prefix << 2) | child;
            result = (result << 2) | best;
        }
        return result;
    }

private:
    // Ahmed and Wonka (2020), Sec. 4.1, Eq. (8). As in the SZ-Z supplement,
    // use d = 0 so every dimension of an SZ point shares the same pixel rank.
    template <typename UInt32>
    static UInt32 permute(UInt32 prefix, UInt32 digit) {
        // Multiply by the golden ratio in 24-bit fixed point, keeping the fraction.
        UInt32 fraction = (prefix * 0x9e377au) & 0x00ffffffu;
        UInt32 index = (fraction * 24u) >> 24;

        // Decode the lexicographic permutation without a device lookup table.
        // Choose among 4, then 3, then 2 remaining values. Reinsert the skipped
        // values in reverse order to recover the rank of the requested digit.
        UInt32 first = index / 6u;
        UInt32 second = (index - first * 6u) >> 1;
        UInt32 rank = (digit ^ index) & 1u;
        rank = dr::select(digit == 1u, second,
                          dr::select(rank >= second, rank + 1u, rank));
        return dr::select(digit == 0u, first,
                          dr::select(rank >= first, rank + 1u, rank));
    }

    template <typename UInt>
    static UInt zhash(UInt code, int depth) {
        using UInt32 = dr::uint32_array_t<UInt>;
        // The empty prefix selects the identity. Omitting leading zeros
        // preserves PBRT's ranks for depths up to 16.
        if (depth <= 1)
            return code;
        UInt result = code >> (2 * (depth - 1));
        for (int level = depth - 2; level >= 0; --level) {
            // Hash the original Morton prefix. Only its low 24 bits matter.
            UInt32 path = UInt32(code >> (2 * level));
            UInt32 digit = permute(path >> 2, path & 3u);
            result = (result << 2) | UInt(digit);
        }
        return result;
    }

    enum class Mode { Raster, Morton, ZHash };
    Mode m_mode;
};

} // namespace mitsuba::sz
