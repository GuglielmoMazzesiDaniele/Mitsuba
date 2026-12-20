#include <mitsuba/core/properties.h>
#include <mitsuba/core/spectrum.h>
#include <mitsuba/render/sampler.h>
#include <drjit/array_traverse.h>
#include <drjit/while_loop.h>

#include "sz/sz-tables.h"

NAMESPACE_BEGIN(mitsuba)

/**!

.. _sampler-sz:

SZ sampler (:monosp:`sz`)
-------------------------

The SZ sampler evaluates a digital sequence using packed binary generator
matrices. It uses a fixed table of 256 precomputed generators.

.. pluginparameters::

 * - sample_count
   - |int|
   - Number of samples per pixel (Default: 4)

 * - seed
   - |int|
   - Offset in blocks of ``sample_count`` sequence points (Default: 0)

The sampler reserves a block of consecutive points per pixel in a single
unscrambled sequence. The sum of the sampler and integrator seeds selects
the first block. Coordinates are generated in single precision in every
variant. Dimensions cycle when the sampler reaches the end of the table.

*/

template <typename Float, typename Spectrum>
class SZSampler final : public Sampler<Float, Spectrum> {
public:
    MI_IMPORT_BASE(Sampler, m_sample_count, m_base_seed,
                   m_samples_per_wavefront, m_wavefront_size,
                   m_dimension_index, m_sample_index,
                   current_sample_index, seeded)
    MI_IMPORT_TYPES()

    SZSampler(const Properties &props)
        : Base(props),
          m_columns(dr::load<ColumnBuffer>(sz::default_generators.data(),
                                           sz::default_generators.size())) {}

    void seed(UInt32 seed, uint32_t wavefront_size) override {
        Base::seed(seed, wavefront_size);

        uint32_t spp_per_pass = m_samples_per_wavefront;
        if (spp_per_pass == 0 || m_wavefront_size % spp_per_pass != 0)
            Throw("SZ sampler requires a whole number of pixels in the wavefront.");

        uint64_t pixels = m_wavefront_size / spp_per_pass;
        if (pixels * m_sample_count > index_capacity)
            Throw("The render requires more indices than the fixed SZ table supports.");

        // All lanes of a pixel share its first index across passes.
        UInt32 lane = dr::arange<UInt32>(m_wavefront_size);
        UInt32 pixel = lane / spp_per_pass;
        UInt32 first_block = seed + m_base_seed;
        dr::make_opaque(first_block);
        m_first_index = (first_block + pixel) * m_sample_count;
    }

    ref<Sampler<Float, Spectrum>> fork() override {
        auto *sampler = new SZSampler(*this);
        sampler->m_wavefront_size = 0;
        sampler->m_dimension_index = dr::opaque<UInt32>(0);
        sampler->m_sample_index = dr::opaque<UInt32>(0);
        sampler->m_first_index = 0;
        return sampler;
    }

    ref<Sampler<Float, Spectrum>> clone() override {
        return new SZSampler(*this);
    }

    Float next_1d(Mask active = true) override {
        Assert(seeded());

        UInt32 index = (m_first_index + current_sample_index())
                       & uint32_t(index_capacity - 1);
        UInt32 dim = m_dimension_index++ & (sz::default_dimension_count - 1);
        UInt32 column = dim * sz::default_columns_per_generator;
        UInt32 coordinate = dr::zeros<UInt32>(dr::width(index));

        std::tie(index, column, coordinate) = dr::while_loop(
            std::make_tuple(index, column, coordinate),
            [active](const UInt32 &index, const UInt32 &, const UInt32 &) {
                return active && (index != 0u);
            },
            [this, active](UInt32 &index, UInt32 &column, UInt32 &coordinate) {
                Mask selected = active && ((index & 1u) != 0u);
                coordinate ^= dr::gather<UInt32>(m_columns, column, selected);
                index >>= 1u;
                ++column;
            },
            "sz_sample");

        coordinate <<= 32u - sz::default_columns_per_generator;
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
        dr::schedule(m_first_index, m_columns);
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
        return tfm::format("SZSampler[sample_count=%u, dimensions=%u, columns=%u]",
                           m_sample_count, sz::default_dimension_count,
                           sz::default_columns_per_generator);
    }

    MI_DECLARE_CLASS(SZSampler)

private:
    SZSampler(const SZSampler &sampler)
        : Base(sampler), m_columns(sampler.m_columns),
          m_first_index(sampler.m_first_index) {}

    static constexpr uint64_t index_capacity =
        uint64_t(1) << sz::default_columns_per_generator;

    using ColumnBuffer = DynamicBuffer<UInt32>;

    ColumnBuffer m_columns;
    UInt32 m_first_index = 0;
};

MI_EXPORT_PLUGIN(SZSampler)
NAMESPACE_END(mitsuba)
