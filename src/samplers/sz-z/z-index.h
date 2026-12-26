#pragma once

#include <mitsuba/core/logger.h>
#include <mitsuba/core/math.h>
#include <mitsuba/core/vector.h>
#include <drjit/array_traverse.h>
#include <drjit/morton.h>
#include <cstdint>
#include <string_view>

#include "z-index-tables.h"

namespace mitsuba::z_indexing {

/// Pixel ranks are independent of SPP. The order and depth are uniform across
/// the render, while the coordinates and the quadtree path vary per lane.
template <typename UInt32>
class PixelOrder {
    enum class Mode { Raster, Morton, ZHash, QART };
    using Buffer = DynamicBuffer<UInt32>;

public:
    explicit PixelOrder(std::string_view name) {
        if (name == "raster") {
            m_mode = Mode::Raster;
        } else if (name == "morton") {
            m_mode = Mode::Morton;
        } else if (name == "zhash") {
            m_mode = Mode::ZHash;
            m_table = dr::load<Buffer>(zhash_permutations.data(), zhash_permutations.size());
        } else if (name == "qart") {
            m_mode = Mode::QART;
            m_table = dr::load<Buffer>(qart_transitions.data(), qart_transitions.size());
        } else {
            Throw("Unknown pixel_order '%s'. Expected 'raster', 'morton', 'zhash' or 'qart'.", name);
        }
    }

    const char *name() const {
        switch (m_mode) {
            case Mode::Raster: return "raster";
            case Mode::Morton: return "morton";
            case Mode::ZHash:  return "zhash";
            case Mode::QART:   return "qart";
        }
        return "unknown";
    }

    /// Configure once per render using the full grid, including filter borders.
    void set_grid_size(const Vector<uint32_t, 2> &size) {
        if (!size.x() || !size.y())
            Throw("SZ requires a nonempty sampling grid.");
        if (dr::max(size) > 65536u)
            Throw("SZ supports at most 65536 pixels per axis including the filter border.");

        m_width = size.x();
        m_depth = math::log2i_ceil(dr::max(size));

        // Raster and Morton reach their maximum at the bottom right corner.
        // Shuffling can place any pixel anywhere in the enclosing square.
        if (m_mode == Mode::Raster)
            m_max_rank = uint32_t(uint64_t(size.x()) * size.y() - 1);
        else if (m_mode == Mode::Morton)
            m_max_rank = dr::morton_encode(size - 1u);
        else
            m_max_rank = uint32_t((uint64_t(1) << (2 * m_depth)) - 1);
    }

    uint32_t max_rank() const { return m_max_rank; }

    UInt32 rank(UInt32 x, UInt32 y) const {
        if (!m_width)
            Throw("Call set_render_context() before set_pixel_context().");
        if (m_mode == Mode::Raster)
            return y * m_width + x;

        UInt32 morton = dr::morton_encode(dr::Array<UInt32, 2>(x, y));
        if (m_mode == Mode::ZHash)
            return zhash(morton);
        if (m_mode == Mode::QART)
            return qart(morton);
        return morton;
    }

    DRJIT_TRAVERSE(PixelOrder, m_table)

private:
    // Ahmed and Wonka (2020), Eq. (8), with d = 0 for all SZ dimensions.
    UInt32 zhash(UInt32 morton) const {
        UInt32 result = 0;
        for (uint32_t level = m_depth; level > 0; --level) {
            uint32_t shift = 2 * (level - 1);
            UInt32 path = morton >> shift;
            UInt32 parent = path >> 2;
            UInt32 quadrant = path & 3u;

            // Hash the original parent prefix using 24-bit fixed-point arithmetic.
            UInt32 fraction = (parent * 0x9e377au) & 0x00ffffffu;
            UInt32 permutation_index = (fraction * 24u) >> 24;
            UInt32 digit = dr::gather<UInt32>(m_table, 4u * permutation_index + quadrant);
            result |= digit << shift;
        }
        return result;
    }

    UInt32 qart(UInt32 morton) const {
        using Transition = dr::Array<UInt32, 2>;
        UInt32 result = 0, symbol = 0;
        for (uint32_t level = m_depth; level > 0; --level) {
            uint32_t remaining_bits = 2 * level;
            UInt32 quadrant = (morton >> (remaining_bits - 2)) & 3u;
            UInt32 index = 4u * symbol + quadrant;
            Transition entry = dr::gather<Transition>(m_table, index);

            // Follow the original quadrant. Apply the transformed digit and
            // all its contributions to the remaining lower digits at once.
            symbol = entry[0];
            UInt32 contribution = entry[1];
            result ^= contribution >> (32 - remaining_bits);
        }
        return result;
    }

    Mode m_mode;
    Buffer m_table;
    uint32_t m_width = 0;
    uint32_t m_depth = 0;
    uint32_t m_max_rank = 0;
};

} // namespace mitsuba::z_indexing
