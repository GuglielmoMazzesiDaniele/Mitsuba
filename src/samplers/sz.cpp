#include <mitsuba/core/properties.h>
#include <mitsuba/core/spectrum.h>
#include <mitsuba/render/sampler.h>
#include <drjit/array_traverse.h>
#include <drjit/if_stmt.h>
#include <drjit/random.h>
#include <drjit/while_loop.h>
#include <algorithm>
#include <limits>

#include "sz/sz-tables.h"
#include "sz/z-index.h"

NAMESPACE_BEGIN(mitsuba)

/**!

.. _sampler-sz:

SZ sampler (:monosp:`sz`)
-------------------------

The SZ sampler evaluates a digital sequence using 256 precomputed binary
generator matrices. Each matrix maps a 64-bit index to a 32-bit coordinate.

.. pluginparameters::

 * - sample_count
   - |int|
   - Number of samples per pixel (Default: 4)

 * - pixel_order
   - |string|
   - Choose :monosp:`raster`, :monosp:`morton` or :monosp:`zhash` (default).
     Raster order assigns ranks row by row. Morton order interleaves the
     bits of the pixel coordinates. ZHash permutes the four children of
     each Morton node using its original prefix, preserving consecutive
     ranks within aligned square tiles.

Each pixel receives :monosp:`sample_count` consecutive points starting at
its rank in the full sampling grid multiplied by :monosp:`sample_count`.
Cropping and splitting a render into passes preserve these assignments.
All three orders are deterministic. Changing the seed repeats the same points.

Coordinates are generated in single precision. Starting at dimension 256
(zero-based), the sampler uses Philox4x32 with the global point index and
dimension as counters.

If the film size and sample count together require an index wider than
64 bits, the sampler raises an exception. Set a valid configuration before
reusing the sampler.

*/

template <typename Float, typename Spectrum>
class SZSampler final : public Sampler<Float, Spectrum> {
public:
    MI_IMPORT_BASE(Sampler, m_sample_count,
                   m_samples_per_wavefront, m_wavefront_size,
                   m_dimension_index, m_sample_index, seeded)
    MI_IMPORT_TYPES()

    SZSampler(const Properties &props)
        : Base(props),
          m_columns(dr::load<ColumnBuffer>(sz::default_generators.data(),
                                           sz::default_generators.size())),
          m_pixel_order(props.get<std::string_view>("pixel_order", "zhash")) {
        set_sample_count(m_sample_count);
    }

    void seed(UInt32 seed, uint32_t wavefront_size) override {
        const uint32_t previous_size = m_wavefront_size;
        Base::seed(seed, wavefront_size);

        const uint32_t sample_stride = m_samples_per_wavefront;
        if (m_wavefront_size % sample_stride != 0)
            Throw("SZ sampler requires a whole number of pixels in the wavefront.");

        // Scalar rendering seeds every pixel. Consecutive single-lane seeds
        // have the same rank bound, and the film and SPP setters handle changes.
        if (previous_size != 1 || m_wavefront_size != 1)
            establish_precision();

        // Group standalone lanes into pixels until the camera supplies coordinates.
        UInt32 lane = dr::arange<UInt32>(m_wavefront_size);
        m_first_index = first_index(UInt64(lane / sample_stride), lane % sample_stride);
    }

    ref<Sampler<Float, Spectrum>> fork() override {
        auto *sampler = new SZSampler(*this);
        sampler->m_wavefront_size = 0;
        sampler->m_dimension_index = 0;
        sampler->m_sample_index = 0;
        sampler->m_first_index = 0;
        return sampler;
    }

    ref<Sampler<Float, Spectrum>> clone() override {
        return new SZSampler(*this);
    }

    Float next_1d(Mask active = true) override {
        Assert(seeded());

        // The lane's initial offset is already included in m_first_index.
        UInt32 low, high = 0;
        if (m_64_bits_index) {
            UInt64 index = m_first_index
                         + dr::mul_wide(m_sample_index, m_samples_per_wavefront);
            low = UInt32(index);
            high = UInt32(index >> 32u);
        } else {
            low = UInt32(m_first_index) + m_sample_index * m_samples_per_wavefront;
        }

        UInt32 dim = m_dimension_index++;
        UInt32 coordinate = dr::if_stmt(
            std::make_tuple(low, high, dim), dim < sz::default_dimension_count,
            [this, active](UInt32 lo, UInt32 hi, UInt32 d) {
                UInt32 column = d * sz::default_columns_per_generator;
                UInt32 value = evaluate_word(lo, column, active);
                // Over GF(2) the two halves of the matrix contribute via XOR.
                if (m_64_bits_index)
                    value ^= evaluate_word(hi, column + 32u, active);
                return value;
            },
            [active](UInt32 lo, UInt32 hi, UInt32 d) {
                dr::Philox4x32<UInt32> rng(UInt64(0), lo, hi, d);
                return dr::select(active, rng.next_uint32x4()[0], 0u);
            },
            "sz_dimension");

        // The 24 leading bits map exactly to the single-precision grid in [0, 1).
        return Float(Float32(coordinate >> 8u) * 0x1p-24f);
    }

    Point2f next_2d(Mask active = true) override {
        m_dimension_index += m_dimension_index & 1u;
        Float x = next_1d(active);
        Float y = next_1d(active);
        return Point2f(x, y);
    }

    void schedule_state() override {
        Base::schedule_state();
        dr::schedule(m_first_index);
    }

    void traverse_cb(void *payload, const drjit::TraverseVisitor &cb) override {
        if (cb.role == drjit::TraverseRole::Freeze) {
            Base::traverse_cb(payload, cb);
            drjit::traverse_fn(m_first_index, payload, cb, "m_first_index");
            drjit::traverse_fn(m_columns, payload, cb, "m_columns");
        } else {
            // The path loop mutates the dimension counter in each active lane.
            drjit::traverse_fn(m_dimension_index, payload, cb, "m_dimension_index");
        }
    }

    std::string to_string() const override {
        return tfm::format("SZSampler[sample_count=%u, pixel_order=%s, "
                           "dimensions=%u, columns=%u]",
                           m_sample_count, m_pixel_order.name(),
                           sz::default_dimension_count, sz::default_columns_per_generator);
    }

    void set_sample_count(uint32_t spp) override {
        if (!spp)
            Throw("SZ requires a positive sample count.");

        Base::set_sample_count(spp);
        establish_precision();
    }

    void set_sample_context(const Point2i &pixel, const UInt32 &sample_index) override {
        Assert(seeded());
        if (!m_film_size.x())
            Throw("Call set_film_size() before set_sample_context().");

        m_first_index = first_index(m_pixel_order.rank(pixel, m_film_size), sample_index);
    }

    void set_film_size(const ScalarVector2u &size) override {
        if (!size.x() || !size.y())
            Throw("SZ requires a nonempty sampling grid.");

        m_film_size = size;
        establish_precision();
    }

    MI_DECLARE_CLASS(SZSampler)

private:
    SZSampler(const SZSampler &sampler)
        : Base(sampler),
          m_columns(sampler.m_columns),
          m_pixel_order(sampler.m_pixel_order),
          m_film_size(sampler.m_film_size),
          m_64_bits_rank(sampler.m_64_bits_rank),
          m_64_bits_index(sampler.m_64_bits_index),
          m_first_index(sampler.m_first_index) {}

    void establish_precision() {
        // A cropped wavefront can cover only a small part of the full film.
        const uint64_t pixels = m_wavefront_size / m_samples_per_wavefront;
        uint64_t max_rank = pixels ? pixels - 1 : 0;
        if (m_film_size.x())
            max_rank = std::max(max_rank, m_pixel_order.max_rank(m_film_size));

        // Include the last offset of the last pass. Exactly 2^64 samples fit.
        constexpr uint64_t limit = std::numeric_limits<uint64_t>::max();
        const uint64_t last_offset = m_sample_count - 1u;
        if (max_rank > (limit - last_offset) / m_sample_count)
            Throw("The SZ sampling grid exceeds the 64-bit index range.");

        m_64_bits_rank = max_rank > UINT32_MAX;
        m_64_bits_index = max_rank * m_sample_count + last_offset > UINT32_MAX;
    }

    UInt64 first_index(UInt64 rank, UInt32 sample_index) const {
        if (m_64_bits_rank)
            return rank * m_sample_count + UInt64(sample_index);
        if (m_64_bits_index)
            return dr::mul_wide(UInt32(rank), m_sample_count) + UInt64(sample_index);
        return UInt64(UInt32(rank) * m_sample_count + sample_index);
    }

    UInt32 evaluate_word(UInt32 bits, UInt32 first_column, Mask active) const {
        bits = dr::select(active, bits, 0u);
        UInt32 coordinate = dr::zeros<UInt32>(dr::width(bits));

        std::tie(bits, coordinate, first_column) = dr::while_loop(
            std::make_tuple(bits, coordinate, first_column),
            [](const UInt32 &bits, const UInt32 &, const UInt32 &) {
                return bits != 0u;
            },
            [this](UInt32 &bits, UInt32 &coordinate, const UInt32 &base) {
                // Visit the lowest set bit, then clear it to skip zero columns.
                UInt32 column = base + dr::tzcnt(bits);
                coordinate ^= dr::gather<UInt32>(m_columns, column, bits != 0u);
                bits &= bits - 1u;
            },
            "sz_sample");
        return coordinate;
    }

    using ColumnBuffer = DynamicBuffer<UInt32>;

    ColumnBuffer m_columns;
    sz::PixelOrder m_pixel_order;
    ScalarVector2u m_film_size = ScalarVector2u(0);
    bool m_64_bits_rank        = false;
    bool m_64_bits_index       = false;
    UInt64 m_first_index       = 0;
};

MI_EXPORT_PLUGIN(SZSampler)
NAMESPACE_END(mitsuba)
