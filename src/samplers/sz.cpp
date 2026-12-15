#include <mitsuba/core/properties.h>
#include <mitsuba/core/spectrum.h>
#include <mitsuba/render/sampler.h>

#include "sz/sz_default.h"
#include "sz/construction.h"

NAMESPACE_BEGIN(mitsuba)

template <typename Float, typename Spectrum>
class SZSampler final : public Sampler<Float, Spectrum> {
public:
    MI_IMPORT_BASE(Sampler, m_sample_count, m_base_seed,
                   m_samples_per_wavefront, m_wavefront_size,
                   m_dimension_index, m_sample_index)
    MI_IMPORT_TYPES()

    SZSampler(const Properties &props) : Base(props) { }

    ref<Sampler<Float, Spectrum>> fork() override {
        NotImplementedError("fork");
    }

    ref<Sampler<Float, Spectrum>> clone() override {
        NotImplementedError("clone");
    }

    Float next_1d(Mask /* active */ = true) override {
        NotImplementedError("next_1d");
    }

    Point2f next_2d(Mask /* active */ = true) override {
        NotImplementedError("next_2d");
    }

    [[nodiscard]] std::string to_string() const override {
        return "szsampler[sample_count=" +
               std::to_string(m_sample_count) + "]";
    }

    MI_DECLARE_CLASS(szsampler)
};

MI_EXPORT_PLUGIN(SZSampler)
NAMESPACE_END(mitsuba)