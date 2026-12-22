#pragma once

#include <mitsuba/core/logger.h>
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
        else
            Throw("Unknown pixel_order '%s'. Expected 'raster' or 'morton'.", name);
    }

    [[nodiscard]] const char *name() const {
        return m_mode == Mode::Raster ? "raster" : "morton";
    }

    template <typename Pixel>
    [[nodiscard]] auto rank(const Pixel &pixel, const Vector<uint32_t, 2> &size) const {
        using UInt64 = dr::uint64_array_t<dr::value_t<Pixel>>;
        UInt64 x(pixel.x()), y(pixel.y());

        // Interleave after widening so x and y each contribute up to 32 bits.
        // x occupies the even bits and y the odd bits.
        if (m_mode == Mode::Morton)
            return dr::morton_encode(dr::Array<UInt64, 2>(x, y));

        return y * size.x() + x;
    }

    [[nodiscard]] uint64_t max_rank(const Vector<uint32_t, 2> &size) const {
        // Both orders increase along each axis. Morton ranks can have gaps.
        return rank(size - 1u, size);
    }

private:
    enum class Mode { Raster, Morton };
    Mode m_mode;
};

} // namespace mitsuba::sz
