#include <mitsuba/core/properties.h>
#include <mitsuba/core/spectrum.h>
#include <mitsuba/render/sampler.h>
#include <drjit/array_traverse.h>
#include <drjit/if_stmt.h>
#include <drjit/random.h>
#include <drjit/while_loop.h>
#include <algorithm>
#include <optional>

#include "scrambling/art_owen.h"
#include "sz-z/sz-tables.h"
#include "sz-z/z-index.h"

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

 * - scramble
   - |bool|
   - Apply binary ART-Owen scrambling to the SZ coordinates (Default: False).
     Each dimension uses the same tree across all pixels and passes.

 * - seed
   - |int|
   - Offset added to the render seed when scrambling is enabled (Default: 0).
     Standalone sampling uses a render seed of zero until the render
     context is set.

 * - pixel_order
   - |string|
   - Choose :monosp:`raster`, :monosp:`morton`, :monosp:`zhash`
     or :monosp:`qart` (default). Raster order assigns ranks row by row.
     Morton order interleaves the coordinate bits. ZHash and Q-ART shuffle
     the four children of each Morton node, preserving consecutive ranks
     within aligned square tiles. ZHash uses the original Morton prefix.
     Q-ART uses a fixed matrix per symbol and XOR bits inherited from
     ancestor nodes.

Each pixel receives :monosp:`sample_count` consecutive points starting at
its rank in the full sampling grid multiplied by :monosp:`sample_count`.
Cropping and splitting a render into passes preserve these assignments.
All four pixel orders are deterministic. When scrambling is disabled,
changing the seed repeats the same points.

Each axis of the full sampling grid, including the reconstruction filter
border, may contain up to 65536 pixels. Pixel ranks occupy 32 bits.
ZHash and Q-ART traverse the smallest power-of-two square enclosing the
grid. The sampler uses 64-bit point indices when the rank bound and sample
count require more than 32 bits.

Coordinates are generated in single precision. Starting at dimension 256
(zero-based), the sampler uses Philox4x32 with the global point index and
dimension as counters. The fallback is independent of scrambling.

*/

template <typename Float, typename Spectrum>
class SZSampler final : public Sampler<Float, Spectrum> {
public:
    MI_IMPORT_BASE(Sampler, m_sample_count, m_base_seed,
                   m_samples_per_wavefront, m_wavefront_size,
                   m_dimension_index, m_sample_index, seeded)
    MI_IMPORT_TYPES()

    SZSampler(const Properties &props)
        : Base(props),
          m_columns(dr::load<ColumnBuffer>(sz::default_generators.data(),
                                           sz::default_generators.size())),
          m_pixel_order(props.get<std::string_view>("pixel_order", "qart")) {
        set_sample_count(m_sample_count);
        // Standalone sampling starts with render seed zero.
        if (props.get<bool>("scramble", true))
            m_scrambler.emplace(sz::default_dimension_count, UInt32(m_base_seed));
    }

    void seed(UInt32 seed, uint32_t wavefront_size) override {
        const uint32_t previous_size = m_wavefront_size;
        Base::seed(seed, wavefront_size);

        const uint32_t sample_stride = m_samples_per_wavefront;
        if (m_wavefront_size % sample_stride != 0)
            Throw("SZ sampler requires a whole number of pixels in the wavefront.");

        // Repeated single-lane seeds have the same rank bound. Changes to
        // the render context or SPP already update the index precision.
        if (previous_size != 1 || m_wavefront_size != 1)
            establish_precision();

        // Group standalone lanes into pixels until the camera supplies coordinates.
        UInt32 lane = dr::arange<UInt32>(m_wavefront_size);
        m_first_index = first_index(lane / sample_stride, lane % sample_stride);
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
                // Only the leading 24 bits survive conversion to Float32.
                if (m_scrambler)
                    return dr::select(active, m_scrambler->scramble(value, d, 24), 0u);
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
            drjit::traverse_fn(m_pixel_order, payload, cb, "m_pixel_order");
            if (m_scrambler)
                drjit::traverse_fn(*m_scrambler, payload, cb, "m_scrambler");
        } else {
            // The path loop mutates the dimension counter in each active lane.
            drjit::traverse_fn(m_dimension_index, payload, cb, "m_dimension_index");
        }
    }

    std::string to_string() const override {
        return tfm::format("SZSampler[sample_count=%u, pixel_order=%s, "
                           "scramble=%s, dimensions=%u, columns=%u]",
                           m_sample_count, m_pixel_order.name(),
                           m_scrambler ? "true" : "false",
                           sz::default_dimension_count, sz::default_columns_per_generator);
    }

    void set_sample_count(uint32_t spp) override {
        if (!spp)
            Throw("SZ requires a positive sample count.");

        Base::set_sample_count(spp);
        establish_precision();
    }

    void set_render_context(const ScalarVector2u &size, const UInt32 &seed) override {
        m_pixel_order.set_grid_size(size);
        if (m_scrambler)
            m_scrambler->set_seed(m_base_seed + seed);
        establish_precision();
    }

    void set_pixel_context(const Point2i &pixel, const UInt32 &sample_index) override {
        Assert(seeded());
        UInt32 rank = m_pixel_order.rank(UInt32(pixel.x()), UInt32(pixel.y()));
        m_first_index = first_index(rank, sample_index);
    }

    MI_DECLARE_CLASS(SZSampler)

private:
    SZSampler(const SZSampler &sampler)
        : Base(sampler),
          m_columns(sampler.m_columns),
          m_pixel_order(sampler.m_pixel_order),
          m_scrambler(sampler.m_scrambler),
          m_64_bits_index(sampler.m_64_bits_index),
          m_first_index(sampler.m_first_index) {}

    void establish_precision() {
        // Standalone lanes and a cropped render can have different rank bounds.
        uint32_t pixels = m_wavefront_size / m_samples_per_wavefront;
        uint32_t max_rank = std::max(m_pixel_order.max_rank(), pixels ? pixels - 1u : 0u);

        // Include all offsets in the last pixel. Exactly 2^32 indices still fit.
        uint64_t point_count = (uint64_t(max_rank) + 1) * m_sample_count;
        m_64_bits_index = point_count > (uint64_t(1) << 32);
    }

    UInt64 first_index(UInt32 rank, UInt32 sample_index) const {
        if (m_64_bits_index)
            return dr::mul_wide(rank, m_sample_count) + UInt64(sample_index);
        return UInt64(rank * m_sample_count + sample_index);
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
    z_indexing::PixelOrder<UInt32> m_pixel_order;
    std::optional<scrambling::ARTOwen<UInt32>> m_scrambler;
    bool m_64_bits_index = false;
    UInt64 m_first_index = 0;
};

MI_EXPORT_PLUGIN(SZSampler)
NAMESPACE_END(mitsuba)
