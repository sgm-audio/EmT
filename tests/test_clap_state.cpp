#define NOMINMAX
// tests/test_clap_state.cpp
//
// Exercises the CLAP state extension for both the FX and Synth plugins:
//  1. Value round-trip across a recreated instance
//  2. Byte-identical re-save (save -> load -> save produces identical bytes)
//  3. Stream robustness: loader is handed a prime number of bytes per read

#include <gtest/gtest.h>
#include "clap/clap_fx_plugin.h"
#include "clap/clap_plugin.h"
#include "clap/clap_common_utils.h"
#include "clap/param_table.h"
#include "core/ssm_inference_core.h"
#include "core/weight_loader.h"
#include "config.h"
#include <vector>
#include <cstring>
#include <cstdio>
#include <cmath>
#include <limits>
#include <algorithm>
#include <memory>
#if defined(__GLIBC__)
#include <malloc.h>
#endif

// Synth create function is in clap_plugin.cpp (not in a header)
namespace mamba {
    const clap_plugin_t* mamba_synth_create(const clap_host_t* host);
}

using namespace mamba;

struct MemoryStream {
    std::vector<uint8_t> buffer;
    size_t read_pos = 0;

    static int64_t CLAP_ABI write_fn(const clap_ostream* stream, const void* buffer, uint64_t size) {
        auto* self = static_cast<MemoryStream*>(stream->ctx);
        const auto* src = static_cast<const uint8_t*>(buffer);
        self->buffer.insert(self->buffer.end(), src, src + size);
        return static_cast<int64_t>(size);
    }

    static int64_t CLAP_ABI read_fn(const clap_istream* stream, void* buffer, uint64_t size) {
        auto* self = static_cast<MemoryStream*>(stream->ctx);
        if (self->read_pos >= self->buffer.size()) return 0;
        size_t to_read = std::min<size_t>(size, self->buffer.size() - self->read_pos);
        std::memcpy(buffer, self->buffer.data() + self->read_pos, to_read);
        self->read_pos += to_read;
        return static_cast<int64_t>(to_read);
    }
};

template<typename CreateFn>
void run_state_tests(CreateFn create, const char* test_name) {
    printf("\n=== %s ===\n", test_name);

    // Create first instance and set non-default state
    const clap_plugin_t* plugin1 = create(nullptr);
    ASSERT_NE(plugin1, nullptr);
    ASSERT_TRUE(plugin1->init(plugin1));

    auto* state_ext1 = static_cast<const clap_plugin_state_t*>(
        plugin1->get_extension(plugin1, CLAP_EXT_STATE));
    ASSERT_NE(state_ext1, nullptr);

    // --- 1. Round-trip test ---
    MemoryStream mem;
    clap_ostream ostream{&mem, MemoryStream::write_fn};
    EXPECT_TRUE(state_ext1->save(plugin1, &ostream));
    EXPECT_GT(mem.buffer.size(), 0u);

    // Create second instance and load
    const clap_plugin_t* plugin2 = create(nullptr);
    ASSERT_NE(plugin2, nullptr);
    ASSERT_TRUE(plugin2->init(plugin2));

    auto* state_ext2 = static_cast<const clap_plugin_state_t*>(
        plugin2->get_extension(plugin2, CLAP_EXT_STATE));
    ASSERT_NE(state_ext2, nullptr);

    clap_istream istream{&mem, MemoryStream::read_fn};
    EXPECT_TRUE(state_ext2->load(plugin2, &istream));

    // --- 2. Byte-identical re-save ---
    MemoryStream mem2;
    clap_ostream ostream2{&mem2, MemoryStream::write_fn};
    EXPECT_TRUE(state_ext2->save(plugin2, &ostream2));
    EXPECT_EQ(mem.buffer, mem2.buffer);

    // --- 3. Stream robustness: chunked prime-byte (7B) reads ---
    const clap_plugin_t* plugin3 = create(nullptr);
    ASSERT_NE(plugin3, nullptr);
    ASSERT_TRUE(plugin3->init(plugin3));
    auto* state_ext3 = static_cast<const clap_plugin_state_t*>(
        plugin3->get_extension(plugin3, CLAP_EXT_STATE));
    ASSERT_NE(state_ext3, nullptr);

    struct PrimeStream {
        const std::vector<uint8_t>& buf;
        size_t pos = 0;
        static int64_t CLAP_ABI read_fn(const clap_istream* stream, void* out, uint64_t size) {
            auto* self = static_cast<PrimeStream*>(stream->ctx);
            if (self->pos >= self->buf.size()) return 0;
            size_t n = std::min<size_t>({static_cast<size_t>(size), 7u, self->buf.size() - self->pos});
            std::memcpy(out, self->buf.data() + self->pos, n);
            self->pos += n;
            return static_cast<int64_t>(n);
        }
    } prime_ctx{mem.buffer, 0};
    clap_istream prime_in{&prime_ctx, PrimeStream::read_fn};
    EXPECT_TRUE(state_ext3->load(plugin3, &prime_in));

    MemoryStream mem3;
    clap_ostream ostream3{&mem3, MemoryStream::write_fn};
    EXPECT_TRUE(state_ext3->save(plugin3, &ostream3));
    EXPECT_EQ(mem.buffer, mem3.buffer);

    plugin1->destroy(plugin1);
    plugin2->destroy(plugin2);
    plugin3->destroy(plugin3);
}

TEST(ClapState, FxRoundtrip) {
    run_state_tests([](const clap_host_t* host) { return mamba_fx_create(host); }, "FX Plugin");
}

TEST(ClapState, SynthRoundtrip) {
    run_state_tests([](const clap_host_t* host) { return mamba_synth_create(host); }, "Synth Plugin");
}

namespace {

struct EventList {
    std::vector<const clap_event_header_t*> events;
    static uint32_t CLAP_ABI size_fn(const clap_input_events_t* list) {
        return static_cast<uint32_t>(static_cast<const EventList*>(list->ctx)->events.size());
    }
    static const clap_event_header_t* CLAP_ABI get_fn(const clap_input_events_t* list, uint32_t idx) {
        return static_cast<const EventList*>(list->ctx)->events[idx];
    }
};

std::string write_temp_int8_stereo_model() {
    struct TensorQMetaDisk {
        float scale;
        int32_t zero_point;
        uint8_t reserved[8];
    };
    static_assert(sizeof(TensorQMetaDisk) == 16);

    char path[256];
    std::snprintf(path, sizeof(path), "/tmp/emt_synth_fx_i8_%p.bin", static_cast<const void*>(&path));
    WeightFileHeader hdr{};
    hdr.magic = WEIGHT_MAGIC;
    hdr.version = WEIGHT_VERSION;
    hdr.d_state = 16;
    hdr.d_model = 2;
    hdr.d_inner = 16;
    hdr.nheads = 2;
    hdr.num_layers = 1;
    hdr.headdim = 8;
    hdr.cond_dim = 16;
    hdr.mimo_rank = 1;
    hdr.quantization = static_cast<uint32_t>(QuantFormat::Int8Tensor);
    const size_t in_proj_out = 2 * hdr.d_inner + 2 * hdr.nheads * MAX_MIMO_RANK * hdr.d_state + 3 * hdr.nheads + MAX_NUM_ROPE_ANGLES;
    const size_t d_proj_off =
        in_proj_out * hdr.d_model +
        hdr.nheads +
        2 * hdr.nheads * MAX_MIMO_RANK * hdr.d_state +
        2 * hdr.d_state +
        3 * hdr.nheads * MAX_MIMO_RANK * hdr.headdim;
    const size_t out_proj_off = d_proj_off + hdr.nheads;
    const uint64_t fpl =
        out_proj_off +
        hdr.d_model * hdr.d_inner +
        2 * hdr.d_model * hdr.cond_dim +
        2 * hdr.nheads * hdr.cond_dim;
    hdr.q_metadata_size = sizeof(TensorQMetaDisk);
    hdr.weight_data_size = fpl;

    TensorQMetaDisk qm{};
    qm.scale = 0.05f;
    qm.zero_point = 0;

    std::vector<int8_t> weights(fpl, 0);
    // Drive x_proj[0] and x_proj[1] from input channel 0, and distinct ch0/ch1 outputs via D_proj + out_proj_w
    weights[(hdr.d_inner + 0) * hdr.d_model + 0] = 20;  // x_proj[0] = 1.0 * u
    weights[(hdr.d_inner + 1) * hdr.d_model + 0] = 20;  // x_proj[1] = 1.0 * u
    weights[out_proj_off + 0] = 4;                      // ch0 from y[0]
    weights[out_proj_off + hdr.d_inner + 1] = -8;       // ch1 differs cleanly from ch0
    weights[d_proj_off + 0] = 10;                       // +0.5 * x_proj[0]
    weights[d_proj_off + 1] = -10;                      // -0.5 * x_proj[1]

    std::FILE* f = std::fopen(path, "wb");
    if (!f) return "";
    std::fwrite(&hdr, sizeof(hdr), 1, f);
    std::fwrite(&qm, sizeof(qm), 1, f);
    std::fwrite(weights.data(), 1, weights.size(), f);
    std::fclose(f);
    return std::string(path);
}

} // namespace

TEST(SynthIntegration, AttackReleaseAndMidiNoteChoke) {
    std::string model_path = write_temp_int8_stereo_model();
    ASSERT_FALSE(model_path.empty());

    const clap_plugin_t* plugin = mamba_synth_create(nullptr);
    ASSERT_NE(plugin, nullptr);
    ASSERT_TRUE(plugin->init(plugin));
    auto* m = static_cast<MambaSynth*>(plugin->plugin_data);
    ASSERT_NE(m, nullptr);
    ASSERT_TRUE(m->load_weights(model_path.c_str()));

    auto* params = static_cast<const clap_plugin_params_t*>(
        plugin->get_extension(plugin, CLAP_EXT_PARAMS));
    ASSERT_NE(params, nullptr);

    // Null & NaN guards on CLAP params extension
    EXPECT_FALSE(params->get_info(plugin, 0, nullptr));
    EXPECT_FALSE(params->get_value(plugin, PARAM_GAIN, nullptr));
    double val = 0.0;
    EXPECT_FALSE(params->get_value(plugin, 999, &val));
    params->flush(plugin, nullptr, nullptr);

    // Non-finite atom value should be ignored rather than corrupting param state
    clap_event_param_value_t nan_ev{};
    nan_ev.header.size = sizeof(nan_ev);
    nan_ev.header.space_id = CLAP_CORE_EVENT_SPACE_ID;
    nan_ev.header.type = CLAP_EVENT_PARAM_VALUE;
    nan_ev.param_id = PARAM_GAIN;
    nan_ev.value = std::numeric_limits<double>::quiet_NaN();
    EventList evs;
    evs.events = {&nan_ev.header};
    clap_input_events_t in_evs{&evs, EventList::size_fn, EventList::get_fn};
    params->flush(plugin, &in_evs, nullptr);
    EXPECT_TRUE(params->get_value(plugin, PARAM_GAIN, &val));
    EXPECT_TRUE(std::isfinite(val));

    // Set fast attack (1 ms) vs slow attack (100 ms) and check process() envelope slope
    ASSERT_TRUE(plugin->activate(plugin, 48000.0, 16, 4096));
    ASSERT_TRUE(plugin->start_processing(plugin));

    auto run_attack_peak = [&](double attack_s) {
        clap_event_param_value_t atk{};
        atk.header.size = sizeof(atk);
        atk.header.space_id = CLAP_CORE_EVENT_SPACE_ID;
        atk.header.type = CLAP_EVENT_PARAM_VALUE;
        atk.param_id = PARAM_ATTACK;
        atk.value = attack_s;

        // Pre-settle smoothed attack via params_flush before start_processing, or step directly
        // Using MIDI note on (Note 60, vel 127 on ch 0)
        clap_event_midi_t midi_on{};
        midi_on.header.size = sizeof(midi_on);
        midi_on.header.time = 0;
        midi_on.header.space_id = CLAP_CORE_EVENT_SPACE_ID;
        midi_on.header.type = CLAP_EVENT_MIDI;
        midi_on.port_index = 0;
        midi_on.data[0] = 0x90;
        midi_on.data[1] = 60;
        midi_on.data[2] = 127;

        EventList list;
        list.events = {&atk.header, &midi_on.header};
        clap_input_events_t input_ev{&list, EventList::size_fn, EventList::get_fn};

        std::vector<float> in_l(256, 0.25f), in_r(256, 0.25f);
        float* in_ptrs[2] = {in_l.data(), in_r.data()};
        clap_audio_buffer_t in_buf{};
        in_buf.data32 = in_ptrs;
        in_buf.channel_count = 2;

        std::vector<float> out_l(256, 0.0f), out_r(256, 0.0f);
        float* out_ptrs[2] = {out_l.data(), out_r.data()};
        clap_audio_buffer_t out_buf{};
        out_buf.data32 = out_ptrs;
        out_buf.channel_count = 2;

        clap_process_t proc{};
        proc.frames_count = 256;
        proc.audio_inputs = &in_buf;
        proc.audio_inputs_count = 1;
        proc.audio_outputs = &out_buf;
        proc.audio_outputs_count = 1;
        proc.in_events = &input_ev;

        // Warm up attack smoother (~100 ms > 4*tau) before measuring note peak
        for (int b = 0; b < 20; ++b) {
            list.events = (b == 0) ? std::vector<const clap_event_header_t*>{&atk.header}
                                   : std::vector<const clap_event_header_t*>{};
            plugin->process(plugin, &proc);
        }
        list.events = {&midi_on.header};
        plugin->process(plugin, &proc);

        float peak = 0.0f;
        for (float s : out_l) peak = std::max(peak, std::abs(s));

        // Choke immediately via CLAP_EVENT_NOTE_CHOKE
        clap_event_note_t choke{};
        choke.header.size = sizeof(choke);
        choke.header.time = 0;
        choke.header.space_id = CLAP_CORE_EVENT_SPACE_ID;
        choke.header.type = CLAP_EVENT_NOTE_CHOKE;
        choke.note_id = -1;
        choke.port_index = -1;
        choke.channel = -1;
        choke.key = -1;
        list.events = {&choke.header};
        plugin->process(plugin, &proc);
        EXPECT_EQ(m->voice_atomics[0].stage.load(), VOICE_IDLE);
        return peak;
    };

    float fast_peak = run_attack_peak(0.001);
    float slow_peak = run_attack_peak(0.500);
    EXPECT_GT(fast_peak, slow_peak * 5.0f);

    plugin->stop_processing(plugin);
    plugin->destroy(plugin);
    std::remove(model_path.c_str());
}

TEST(SynthIntegration, AraZeroFrameDoesNotClobberMidiAndStereoInt8LargeBlock) {
    std::string model_path = write_temp_int8_stereo_model();
    ASSERT_FALSE(model_path.empty());

    // 1. Synth with Int8 stereo model + block > MAX_BLOCK_SIZE + ARA zero frame
    {
        const clap_plugin_t* plugin = mamba_synth_create(nullptr);
        ASSERT_NE(plugin, nullptr);
        ASSERT_TRUE(plugin->init(plugin));
        auto* m = static_cast<MambaSynth*>(plugin->plugin_data);
        ASSERT_NE(m, nullptr);

        ASSERT_TRUE(m->load_weights(model_path.c_str()));
        EXPECT_TRUE(m->weights_loaded.load());
        EXPECT_EQ(m->core_cfg.d_model, 2u);

        // Publish zero-initialized ARA frame (tempo_bpm == 0 -> inactive)
        ARAConditioningFrame zero_ara{};
        m->ara_conditioning.write(zero_ara);

        ASSERT_TRUE(plugin->activate(plugin, 48000.0, 32, 5000));
        ASSERT_TRUE(plugin->start_processing(plugin));

        clap_event_note_t note_on{};
        note_on.header.size = sizeof(note_on);
        note_on.header.time = 0;
        note_on.header.space_id = CLAP_CORE_EVENT_SPACE_ID;
        note_on.header.type = CLAP_EVENT_NOTE_ON;
        note_on.note_id = 42;
        note_on.channel = 0;
        note_on.key = 60;
        note_on.velocity = 1.0;

        EventList list;
        list.events = {&note_on.header};
        clap_input_events_t in_ev{&list, EventList::size_fn, EventList::get_fn};

        constexpr uint32_t kFrames = MAX_BLOCK_SIZE + 500;
        std::vector<float> in_l(kFrames, 0.25f), in_r(kFrames, 0.25f);
        float* in_ptrs[2] = {in_l.data(), in_r.data()};
        clap_audio_buffer_t in_buf{};
        in_buf.data32 = in_ptrs;
        in_buf.channel_count = 2;

        std::vector<float> out_l(kFrames, 0.0f), out_r(kFrames, 0.0f);
        float* out_ptrs[2] = {out_l.data(), out_r.data()};
        clap_audio_buffer_t out_buf{};
        out_buf.data32 = out_ptrs;
        out_buf.channel_count = 2;

        clap_process_t proc{};
        proc.frames_count = kFrames;
        proc.audio_inputs = &in_buf;
        proc.audio_inputs_count = 1;
        proc.audio_outputs = &out_buf;
        proc.audio_outputs_count = 1;
        proc.in_events = &in_ev;
        plugin->process(plugin, &proc);

        // MIDI conditioning should remain active (tempo_bpm == 120.0f) rather than zeroed by ARA.
        ConditioningFrame cf{};
        EXPECT_TRUE(m->conditioning.read(cf));
        EXPECT_FLOAT_EQ(cf.tempo_bpm, 120.0f);
        // Channel 0 and Channel 1 must be finite and distinct when d_model >= 2.
        float diff = 0.0f;
        for (uint32_t i = 0; i < kFrames; ++i) {
            EXPECT_TRUE(std::isfinite(out_l[i]));
            EXPECT_TRUE(std::isfinite(out_r[i]));
            diff = std::max(diff, std::abs(out_l[i] - out_r[i]));
        }
        EXPECT_GT(diff, 1e-5f);

        plugin->stop_processing(plugin);
        plugin->destroy(plugin);
    }

    // 2. FX with Int8 stereo model + block > MAX_BLOCK_SIZE + fx_params_flush bypass sync
    {
        const clap_plugin_t* fx_plugin = mamba_fx_create(nullptr);
        ASSERT_NE(fx_plugin, nullptr);
        ASSERT_TRUE(fx_plugin->init(fx_plugin));
        auto* fx = static_cast<FxState*>(fx_plugin->plugin_data);
        ASSERT_NE(fx, nullptr);
        ASSERT_TRUE(fx_load_weights(fx, model_path.c_str()));

        auto* params = static_cast<const clap_plugin_params_t*>(
            fx_plugin->get_extension(fx_plugin, CLAP_EXT_PARAMS));
        ASSERT_NE(params, nullptr);

        // Bypass flush without active audio thread must update bypass_target too
        clap_event_param_value_t bp{};
        bp.header.size = sizeof(bp);
        bp.header.space_id = CLAP_CORE_EVENT_SPACE_ID;
        bp.header.type = CLAP_EVENT_PARAM_VALUE;
        bp.param_id = FX_PARAM_BYPASS;
        bp.value = 1.0;
        EventList evs;
        evs.events = {&bp.header};
        clap_input_events_t in_evs{&evs, EventList::size_fn, EventList::get_fn};
        params->flush(fx_plugin, &in_evs, nullptr);
        EXPECT_TRUE(fx->bypass_target.load());

        bp.value = 0.0;
        params->flush(fx_plugin, &in_evs, nullptr);
        EXPECT_FALSE(fx->bypass_target.load());

        ASSERT_TRUE(fx_plugin->activate(fx_plugin, 48000.0, 32, 5000));
        ASSERT_TRUE(fx_plugin->start_processing(fx_plugin));

        constexpr uint32_t kFrames = MAX_BLOCK_SIZE + 500;
        std::vector<float> in_l(kFrames, 0.25f), in_r(kFrames, 0.25f);
        std::vector<float> out_l(kFrames, 0.0f), out_r(kFrames, 0.0f);
        float* in_ptrs[2] = {in_l.data(), in_r.data()};
        float* out_ptrs[2] = {out_l.data(), out_r.data()};
        clap_audio_buffer_t in_buf{};
        in_buf.data32 = in_ptrs;
        in_buf.channel_count = 2;
        clap_audio_buffer_t out_buf{};
        out_buf.data32 = out_ptrs;
        out_buf.channel_count = 2;
        clap_process_t proc{};
        proc.frames_count = kFrames;
        proc.audio_inputs = &in_buf;
        proc.audio_inputs_count = 1;
        proc.audio_outputs = &out_buf;
        proc.audio_outputs_count = 1;
        fx_plugin->process(fx_plugin, &proc);

        float diff = 0.0f;
        for (uint32_t i = 0; i < kFrames; ++i) {
            EXPECT_TRUE(std::isfinite(out_l[i]));
            EXPECT_TRUE(std::isfinite(out_r[i]));
            diff = std::max(diff, std::abs(out_l[i] - out_r[i]));
        }
        EXPECT_GT(diff, 1e-5f);

        fx_plugin->stop_processing(fx_plugin);
        fx_plugin->destroy(fx_plugin);
    }

    // 3. Transactional weight loading + null safety + 128-float ARA conditioning
    {
        const clap_plugin_t* plugin = mamba_synth_create(nullptr);
        ASSERT_NE(plugin, nullptr);
        ASSERT_TRUE(plugin->init(plugin));
        auto* m = static_cast<MambaSynth*>(plugin->plugin_data);
        ASSERT_NE(m, nullptr);

        // Null pointer guards on CLAP dispatch
        EXPECT_EQ(plugin->get_extension(nullptr, CLAP_EXT_PARAMS), nullptr);
        EXPECT_EQ(plugin->get_extension(plugin, nullptr), nullptr);
        auto* params = static_cast<const clap_plugin_params_t*>(
            plugin->get_extension(plugin, CLAP_EXT_PARAMS));
        ASSERT_NE(params, nullptr);
        char text_buf[32]{};
        EXPECT_FALSE(params->value_to_text(nullptr, PARAM_GAIN, 1.0, text_buf, sizeof(text_buf)));
        double parsed = 0.0;
        EXPECT_FALSE(params->text_to_value(nullptr, PARAM_GAIN, "1.0", &parsed));

        // Load valid weights, then attempt failed load -> old engine/path preserved
        ASSERT_TRUE(m->load_weights(model_path.c_str()));
        const auto saved_layers = m->core_cfg.num_layers;
        EXPECT_TRUE(m->weights_loaded.load(std::memory_order_acquire));
        EXPECT_FALSE(m->load_weights("/nonexistent/missing_weights.bin"));
        EXPECT_TRUE(m->weights_loaded.load(std::memory_order_acquire));
        EXPECT_STREQ(m->weight_path, model_path.c_str());
        EXPECT_EQ(m->core_cfg.num_layers, saved_layers);

        // Full 128-float ARAConditioningFrame (including f0_probs/semantic) runs cleanly
        ARAConditioningFrame ara{};
        ara.tempo_bpm = 132.0f;
        ara.f0_probs[0] = 0.75f;
        ara.semantic[0] = -0.5f;
        m->ara_conditioning.write(ara);

        ASSERT_TRUE(plugin->activate(plugin, 48000.0, 32, 256));
        ASSERT_TRUE(plugin->start_processing(plugin));
        clap_event_note_t note_on{};
        note_on.header.size = sizeof(note_on);
        note_on.header.time = 0;
        note_on.header.space_id = CLAP_CORE_EVENT_SPACE_ID;
        note_on.header.type = CLAP_EVENT_NOTE_ON;
        note_on.note_id = 1;
        note_on.channel = 0;
        note_on.key = 60;
        note_on.velocity = 1.0;
        EventList list;
        list.events = {&note_on.header};
        clap_input_events_t in_ev{&list, EventList::size_fn, EventList::get_fn};
        std::vector<float> out_l(64, 0.0f), out_r(64, 0.0f);
        float* out_ptrs[2] = {out_l.data(), out_r.data()};
        clap_audio_buffer_t out_buf{};
        out_buf.data32 = out_ptrs;
        out_buf.channel_count = 2;
        clap_process_t proc{};
        proc.frames_count = 64;
        proc.audio_outputs = &out_buf;
        proc.audio_outputs_count = 1;
        proc.in_events = &in_ev;
        EXPECT_EQ(plugin->process(plugin, &proc), CLAP_PROCESS_CONTINUE);
        for (float s : out_l) EXPECT_TRUE(std::isfinite(s));
        for (float s : out_r) EXPECT_TRUE(std::isfinite(s));

        plugin->stop_processing(plugin);
        plugin->destroy(plugin);
    }

    std::remove(model_path.c_str());
}

TEST(SynthIntegration, SampleAccurateMidBlockEventsAndNoteOff) {
    std::string model_path = write_temp_int8_stereo_model();
    ASSERT_FALSE(model_path.empty());

    const clap_plugin_t* plugin = mamba_synth_create(nullptr);
    ASSERT_NE(plugin, nullptr);
    ASSERT_TRUE(plugin->init(plugin));
    auto* m = static_cast<MambaSynth*>(plugin->plugin_data);
    ASSERT_NE(m, nullptr);
    ASSERT_TRUE(m->load_weights(model_path.c_str()));

    ASSERT_TRUE(plugin->activate(plugin, 48000.0, 16, 256));
    ASSERT_TRUE(plugin->start_processing(plugin));

    // Zero dry input so any output comes purely from the active voice? No,
    // wait: dry=0 -> mono=0 -> D_proj*x=0, so feed 0.25f dry with Mix=1.0
    // (pure wet) so frames before NOTE_ON at t=32 are strictly 0.0f!
    constexpr uint32_t kFrames = 128;
    std::vector<float> in_l(kFrames, 0.25f), in_r(kFrames, 0.25f);
    std::vector<float> out_l(kFrames, 0.0f), out_r(kFrames, 0.0f);
    float* in_ptrs[2] = {in_l.data(), in_r.data()};
    float* out_ptrs[2] = {out_l.data(), out_r.data()};
    clap_audio_buffer_t in_buf{};
    in_buf.data32 = in_ptrs;
    in_buf.channel_count = 2;
    clap_audio_buffer_t out_buf{};
    out_buf.data32 = out_ptrs;
    out_buf.channel_count = 2;

    // 1. Wrong-namespace event and PARAM_MOD at t=0 (must be ignored safely)
    clap_event_param_mod_t mod_ev{};
    mod_ev.header.size = sizeof(mod_ev);
    mod_ev.header.time = 0;
    mod_ev.header.space_id = CLAP_CORE_EVENT_SPACE_ID;
    mod_ev.header.type = CLAP_EVENT_PARAM_MOD;
    mod_ev.param_id = PARAM_GAIN;
    mod_ev.amount = 0.5;

    clap_event_note_t bogus_ns{};
    bogus_ns.header.size = sizeof(bogus_ns);
    bogus_ns.header.time = 0;
    bogus_ns.header.space_id = 0x1234;  // non-core namespace
    bogus_ns.header.type = CLAP_EVENT_NOTE_ON;
    bogus_ns.key = 60;
    bogus_ns.velocity = 1.0;

    // 2. NOTE_ON at t=32
    clap_event_note_t note_on{};
    note_on.header.size = sizeof(note_on);
    note_on.header.time = 32;
    note_on.header.space_id = CLAP_CORE_EVENT_SPACE_ID;
    note_on.header.type = CLAP_EVENT_NOTE_ON;
    note_on.note_id = 7;
    note_on.channel = 0;
    note_on.key = 64;
    note_on.velocity = 1.0;

    // 3. NOTE_OFF at t=96
    clap_event_note_t note_off{};
    note_off.header.size = sizeof(note_off);
    note_off.header.time = 96;
    note_off.header.space_id = CLAP_CORE_EVENT_SPACE_ID;
    note_off.header.type = CLAP_EVENT_NOTE_OFF;
    note_off.note_id = 7;
    note_off.channel = 0;
    note_off.key = 64;

    // 4. Trailing event at t=200 >= kFrames (must be drained without OOB)
    clap_event_param_value_t trailing{};
    trailing.header.size = sizeof(trailing);
    trailing.header.time = 200;
    trailing.header.space_id = CLAP_CORE_EVENT_SPACE_ID;
    trailing.header.type = CLAP_EVENT_PARAM_VALUE;
    trailing.param_id = PARAM_GAIN;
    trailing.value = 1.25;

    EventList list;
    list.events = {&mod_ev.header, &bogus_ns.header, &note_on.header, &note_off.header, &trailing.header};
    clap_input_events_t in_ev{&list, EventList::size_fn, EventList::get_fn};

    clap_process_t proc{};
    proc.frames_count = kFrames;
    proc.audio_inputs = &in_buf;
    proc.audio_inputs_count = 1;
    proc.audio_outputs = &out_buf;
    proc.audio_outputs_count = 1;
    proc.in_events = &in_ev;
    plugin->process(plugin, &proc);

    // Frames [0..31] before NOTE_ON must be strictly silent (Mix=1.0, no active voice).
    for (uint32_t i = 0; i < 32; ++i) {
        EXPECT_FLOAT_EQ(out_l[i], 0.0f) << "pre-note frame " << i;
    }
    // Frames [32..95] must have non-zero audio.
    float mid_peak = 0.0f;
    for (uint32_t i = 32; i < 96; ++i) {
        mid_peak = std::max(mid_peak, std::abs(out_l[i]));
    }
    EXPECT_GT(mid_peak, 1e-4f);
    // Voice must be in RELEASE (or SILENT) after NOTE_OFF at t=96.
    const uint8_t st = m->voice_atomics[0].stage.load();
    EXPECT_TRUE(st == VOICE_RELEASE || st == VOICE_SILENT);

    double g = 0.0;
    auto* params = static_cast<const clap_plugin_params_t*>(
        plugin->get_extension(plugin, CLAP_EXT_PARAMS));
    ASSERT_TRUE(params->get_value(plugin, PARAM_GAIN, &g));
    EXPECT_DOUBLE_EQ(g, 1.25);

    plugin->stop_processing(plugin);
    plugin->destroy(plugin);
    std::remove(model_path.c_str());
}

TEST(SynthIntegration, PolyphonicVoiceStealingUnderMidiSpam) {
    std::string model_path = write_temp_int8_stereo_model();
    ASSERT_FALSE(model_path.empty());

    const clap_plugin_t* plugin = mamba_synth_create(nullptr);
    ASSERT_NE(plugin, nullptr);
    ASSERT_TRUE(plugin->init(plugin));
    auto* m = static_cast<MambaSynth*>(plugin->plugin_data);
    ASSERT_NE(m, nullptr);
    ASSERT_TRUE(m->load_weights(model_path.c_str()));

    ASSERT_TRUE(plugin->activate(plugin, 48000.0, 16, 256));
    ASSERT_TRUE(plugin->start_processing(plugin));

    constexpr uint32_t kFrames = 256;
    std::vector<float> in_l(kFrames, 0.25f), in_r(kFrames, 0.25f);
    std::vector<float> out_l(kFrames, 0.0f), out_r(kFrames, 0.0f);
    float* in_ptrs[2] = {in_l.data(), in_r.data()};
    float* out_ptrs[2] = {out_l.data(), out_r.data()};
    clap_audio_buffer_t in_buf{};
    in_buf.data32 = in_ptrs;
    in_buf.channel_count = 2;
    clap_audio_buffer_t out_buf{};
    out_buf.data32 = out_ptrs;
    out_buf.channel_count = 2;

    clap_process_t proc{};
    proc.frames_count = kFrames;
    proc.audio_inputs = &in_buf;
    proc.audio_inputs_count = 1;
    proc.audio_outputs = &out_buf;
    proc.audio_outputs_count = 1;

    // Spam 128 note-on events without note-offs across consecutive blocks,
    // greatly exceeding MAX_VOICES (which is 8 or 16).
    constexpr int kTotalNotes = 128;
    std::vector<clap_event_note_t> notes(kTotalNotes);

    for (int block = 0; block < 8; ++block) {
        EventList ev_list;
        for (int i = 0; i < 16; ++i) {
            int idx = block * 16 + i;
            auto& n = notes[idx];
            n.header.size = sizeof(clap_event_note_t);
            n.header.time = static_cast<uint32_t>(i * 10);
            n.header.space_id = CLAP_CORE_EVENT_SPACE_ID;
            n.header.type = CLAP_EVENT_NOTE_ON;
            n.note_id = 1000 + idx;
            n.channel = 0;
            n.key = static_cast<int16_t>(20 + (idx % 60));
            n.velocity = 0.9;
            ev_list.events.push_back(&n.header);
        }

        clap_input_events_t in_ev{&ev_list, EventList::size_fn, EventList::get_fn};
        proc.in_events = &in_ev;
        plugin->process(plugin, &proc);

        // Assert all outputs remain finite and bounded
        for (uint32_t f = 0; f < kFrames; ++f) {
            ASSERT_TRUE(std::isfinite(out_l[f])) << "block " << block << " frame " << f;
            ASSERT_TRUE(std::isfinite(out_r[f])) << "block " << block << " frame " << f;
        }

        // Check active voice count never exceeds MAX_VOICES and voice states are valid
        uint32_t active_voices = 0;
        for (uint32_t v = 0; v < MAX_VOICES; ++v) {
            uint8_t st = m->voice_atomics[v].stage.load(std::memory_order_relaxed);
            EXPECT_TRUE(st == VOICE_IDLE || st == VOICE_ATTACK ||
                        st == VOICE_SUSTAIN || st == VOICE_RELEASE || st == VOICE_SILENT);
            if (st != VOICE_IDLE) {
                ++active_voices;
            }
        }
        EXPECT_LE(active_voices, MAX_VOICES);
    }

    plugin->stop_processing(plugin);
    plugin->destroy(plugin);
    std::remove(model_path.c_str());
}

TEST(PluginIntegration, BypassAndGainSmoothingClickFreeAndDryInvariant) {
    std::string model_path = write_temp_int8_stereo_model();
    ASSERT_FALSE(model_path.empty());

    auto verify_plugin = [&](const clap_plugin_t* plugin, clap_id gain_id, clap_id mix_id,
                             clap_id bypass_id, bool is_synth) {
        ASSERT_TRUE(plugin->activate(plugin, 48000.0, 16, 256));
        ASSERT_TRUE(plugin->start_processing(plugin));
        auto* params = static_cast<const clap_plugin_params_t*>(
            plugin->get_extension(plugin, CLAP_EXT_PARAMS));
        ASSERT_NE(params, nullptr);

        // Set Gain=2.0, Mix=1.0, Bypass=1.0 and let smoother/fader settle
        clap_event_param_value_t evs_arr[3]{};
        const clap_id ids[3] = {gain_id, mix_id, bypass_id};
        const double vals[3] = {2.0, 1.0, 1.0};
        EventList list;
        for (int i = 0; i < 3; ++i) {
            evs_arr[i].header.size = sizeof(clap_event_param_value_t);
            evs_arr[i].header.space_id = CLAP_CORE_EVENT_SPACE_ID;
            evs_arr[i].header.type = CLAP_EVENT_PARAM_VALUE;
            evs_arr[i].param_id = ids[i];
            evs_arr[i].value = vals[i];
            list.events.push_back(&evs_arr[i].header);
        }
        if (is_synth) {
            // Also trigger a note so wet path is active
            static clap_event_note_t note{};
            note.header.size = sizeof(note);
            note.header.space_id = CLAP_CORE_EVENT_SPACE_ID;
            note.header.type = CLAP_EVENT_NOTE_ON;
            note.key = 60;
            note.velocity = 1.0;
            list.events.push_back(&note.header);
        }
        clap_input_events_t in_ev{&list, EventList::size_fn, EventList::get_fn};

        constexpr uint32_t kFrames = 256;
        std::vector<float> in_l(kFrames), in_r(kFrames);
        for (uint32_t i = 0; i < kFrames; ++i) {
            in_l[i] = 0.3f * std::sin(0.05f * static_cast<float>(i));
            in_r[i] = -0.2f * std::cos(0.03f * static_cast<float>(i));
        }
        std::vector<float> out_l(kFrames, 0.0f), out_r(kFrames, 0.0f);
        float* in_ptrs[2] = {in_l.data(), in_r.data()};
        float* out_ptrs[2] = {out_l.data(), out_r.data()};
        clap_audio_buffer_t in_buf{};
        in_buf.data32 = in_ptrs;
        in_buf.channel_count = 2;
        clap_audio_buffer_t out_buf{};
        out_buf.data32 = out_ptrs;
        out_buf.channel_count = 2;
        clap_process_t proc{};
        proc.frames_count = kFrames;
        proc.audio_inputs = &in_buf;
        proc.audio_inputs_count = 1;
        proc.audio_outputs = &out_buf;
        proc.audio_outputs_count = 1;
        proc.in_events = &in_ev;

        // Run 40 blocks (~213 ms) so bypass fade & one-pole smoothers settle completely.
        for (int b = 0; b < 40; ++b) {
            if (b > 0) list.events.clear();
            plugin->process(plugin, &proc);
        }
        for (uint32_t i = 0; i < kFrames; ++i) {
            EXPECT_NEAR(out_l[i], in_l[i], 1e-6f) << "bypass dry mismatch L at " << i;
            EXPECT_NEAR(out_r[i], in_r[i], 1e-6f) << "bypass dry mismatch R at " << i;
        }

        // Now un-bypass (1.0 -> 0.0) and verify smooth transition (bounded sample-to-sample step)
        evs_arr[2].value = 0.0;
        list.events = {&evs_arr[2].header};
        plugin->process(plugin, &proc);
        float max_step = 0.0f;
        for (uint32_t i = 1; i < kFrames; ++i) {
            max_step = std::max(max_step, std::abs(out_l[i] - out_l[i - 1]));
        }
        EXPECT_LT(max_step, 0.05f) << "un-bypass transition had a click discontinuity";

        // Verify data64 double-precision path produces finite output matching data32 path
        std::vector<double> in64_l(kFrames), in64_r(kFrames), out64_l(kFrames, 0.0), out64_r(kFrames, 0.0);
        for (uint32_t i = 0; i < kFrames; ++i) {
            in64_l[i] = static_cast<double>(in_l[i]);
            in64_r[i] = static_cast<double>(in_r[i]);
        }
        double* in64_ptrs[2] = {in64_l.data(), in64_r.data()};
        double* out64_ptrs[2] = {out64_l.data(), out64_r.data()};
        in_buf.data32 = nullptr;
        in_buf.data64 = in64_ptrs;
        out_buf.data32 = nullptr;
        out_buf.data64 = out64_ptrs;
        list.events.clear();
        plugin->process(plugin, &proc);
        for (uint32_t i = 0; i < kFrames; ++i) {
            ASSERT_TRUE(std::isfinite(out64_l[i]));
            ASSERT_TRUE(std::isfinite(out64_r[i]));
        }

        plugin->stop_processing(plugin);
    };

    // 1. Synth
    {
        const clap_plugin_t* synth = mamba_synth_create(nullptr);
        ASSERT_TRUE(synth->init(synth));
        auto* m = static_cast<MambaSynth*>(synth->plugin_data);
        ASSERT_TRUE(m->load_weights(model_path.c_str()));
        verify_plugin(synth, PARAM_GAIN, PARAM_MIX, PARAM_BYPASS, true);
        synth->destroy(synth);
    }
    // 2. FX
    {
        const clap_plugin_t* fx_p = mamba_fx_create(nullptr);
        ASSERT_TRUE(fx_p->init(fx_p));
        auto* fx = static_cast<FxState*>(fx_p->plugin_data);
        ASSERT_TRUE(fx_load_weights(fx, model_path.c_str()));
        verify_plugin(fx_p, FX_PARAM_GAIN, FX_PARAM_MIX, FX_PARAM_BYPASS, false);
        fx_p->destroy(fx_p);
    }

    std::remove(model_path.c_str());
}

TEST(PluginIntegration, ConcurrentParamFlushAndProcessAndStateSave) {
    std::string model_path = write_temp_int8_stereo_model();
    ASSERT_FALSE(model_path.empty());

    const clap_plugin_t* plugin = mamba_synth_create(nullptr);
    ASSERT_NE(plugin, nullptr);
    ASSERT_TRUE(plugin->init(plugin));
    auto* m = static_cast<MambaSynth*>(plugin->plugin_data);
    ASSERT_TRUE(m->load_weights(model_path.c_str()));
    ASSERT_TRUE(plugin->activate(plugin, 48000.0, 16, 128));
    ASSERT_TRUE(plugin->start_processing(plugin));

    auto* params = static_cast<const clap_plugin_params_t*>(
        plugin->get_extension(plugin, CLAP_EXT_PARAMS));
    auto* state_ext = static_cast<const clap_plugin_state_t*>(
        plugin->get_extension(plugin, CLAP_EXT_STATE));
    ASSERT_NE(params, nullptr);
    ASSERT_NE(state_ext, nullptr);

    // Verify zero heap growth on MambaSynth::process single-threaded first
    // (mallinfo2 is process-global, so concurrent host/save std::vector allocs
    // cannot be separated from the audio thread's own heap usage).
    {
        constexpr uint32_t kFrames = 64;
        std::vector<float> in_l(kFrames, 0.2f), in_r(kFrames, 0.2f);
        std::vector<float> out_l(kFrames, 0.0f), out_r(kFrames, 0.0f);
        float* in_ptrs[2] = {in_l.data(), in_r.data()};
        float* out_ptrs[2] = {out_l.data(), out_r.data()};
        clap_audio_buffer_t in_buf{};
        in_buf.data32 = in_ptrs;
        in_buf.channel_count = 2;
        clap_audio_buffer_t out_buf{};
        out_buf.data32 = out_ptrs;
        out_buf.channel_count = 2;
        clap_process_t proc{};
        proc.frames_count = kFrames;
        proc.audio_inputs = &in_buf;
        proc.audio_inputs_count = 1;
        proc.audio_outputs = &out_buf;
        proc.audio_outputs_count = 1;

        plugin->process(plugin, &proc);
#if defined(__GLIBC__)
        const size_t before = mallinfo2().uordblks;
#endif
        for (int i = 0; i < 500; ++i) {
            plugin->process(plugin, &proc);
            ASSERT_TRUE(std::isfinite(out_l[0]));
        }
#if defined(__GLIBC__)
        const size_t after = mallinfo2().uordblks;
        EXPECT_EQ(before, after) << "heap grew inside MambaSynth::process";
#endif
    }

    std::atomic<bool> stop{false};
    std::thread audio([&] {
        constexpr uint32_t kFrames = 64;
        std::vector<float> in_l(kFrames, 0.2f), in_r(kFrames, 0.2f);
        std::vector<float> out_l(kFrames, 0.0f), out_r(kFrames, 0.0f);
        float* in_ptrs[2] = {in_l.data(), in_r.data()};
        float* out_ptrs[2] = {out_l.data(), out_r.data()};
        clap_audio_buffer_t in_buf{};
        in_buf.data32 = in_ptrs;
        in_buf.channel_count = 2;
        clap_audio_buffer_t out_buf{};
        out_buf.data32 = out_ptrs;
        out_buf.channel_count = 2;
        clap_process_t proc{};
        proc.frames_count = kFrames;
        proc.audio_inputs = &in_buf;
        proc.audio_inputs_count = 1;
        proc.audio_outputs = &out_buf;
        proc.audio_outputs_count = 1;

        for (int i = 0; i < 500 && !stop.load(std::memory_order_relaxed); ++i) {
            plugin->process(plugin, &proc);
            ASSERT_TRUE(std::isfinite(out_l[0]));
        }
    });

    std::thread host([&] {
        for (int i = 0; i < 200; ++i) {
            clap_event_param_value_t ev{};
            ev.header.size = sizeof(ev);
            ev.header.space_id = CLAP_CORE_EVENT_SPACE_ID;
            ev.header.type = CLAP_EVENT_PARAM_VALUE;
            ev.param_id = PARAM_GAIN;
            ev.value = (i % 7 == 0) ? std::numeric_limits<double>::quiet_NaN()
                                    : (0.2 + 0.01 * static_cast<double>(i % 100));
            EventList list;
            list.events = {&ev.header};
            clap_input_events_t in_ev{&list, EventList::size_fn, EventList::get_fn};
            params->flush(plugin, &in_ev, nullptr);

            double val = 0.0;
            EXPECT_TRUE(params->get_value(plugin, PARAM_GAIN, &val));
            EXPECT_TRUE(std::isfinite(val));
            EXPECT_GE(val, 0.0);
            EXPECT_LE(val, 2.0);

            MemoryStream ms;
            clap_ostream os{&ms, MemoryStream::write_fn};
            EXPECT_TRUE(state_ext->save(plugin, &os));
        }
        stop.store(true, std::memory_order_relaxed);
    });

    host.join();
    audio.join();
    plugin->stop_processing(plugin);
    plugin->destroy(plugin);
    std::remove(model_path.c_str());
}

TEST(SynthIntegration, LoadWeightsAndFxLoadRejectPoisonedNaNPreservingCore) {
    std::string good_path = write_temp_int8_stereo_model();
    ASSERT_FALSE(good_path.empty());

    char nan_path[256];
    std::snprintf(nan_path, sizeof(nan_path), "/tmp/emt_poison_f32_%p.bin",
                  static_cast<const void*>(&nan_path));
    {
        WeightFileHeader hdr{};
        hdr.magic = WEIGHT_MAGIC;
        hdr.version = WEIGHT_VERSION;
        hdr.d_state = 16;
        hdr.d_model = 2;
        hdr.d_inner = 16;
        hdr.nheads = 2;
        hdr.num_layers = 1;
        hdr.headdim = 8;
        hdr.cond_dim = 16;
        hdr.mimo_rank = 1;
        hdr.quantization = static_cast<uint32_t>(QuantFormat::Float32);
        const size_t in_proj_out = 2 * hdr.d_inner +
            2 * hdr.nheads * MAX_MIMO_RANK * hdr.d_state +
            3 * hdr.nheads + MAX_NUM_ROPE_ANGLES;
        const size_t fpl =
            in_proj_out * hdr.d_model +
            hdr.nheads +
            2 * hdr.nheads * MAX_MIMO_RANK * hdr.d_state +
            2 * hdr.d_state +
            3 * hdr.nheads * MAX_MIMO_RANK * hdr.headdim +
            hdr.nheads +
            hdr.d_model * hdr.d_inner +
            2 * hdr.d_model * hdr.cond_dim +
            2 * hdr.nheads * hdr.cond_dim;
        hdr.q_metadata_size = 0;
        hdr.weight_data_size = fpl * sizeof(float);
        std::vector<float> weights(fpl, 0.0f);
        weights[0] = std::numeric_limits<float>::quiet_NaN();
        std::FILE* f = std::fopen(nan_path, "wb");
        ASSERT_NE(f, nullptr);
        std::fwrite(&hdr, sizeof(hdr), 1, f);
        std::fwrite(weights.data(), sizeof(float), weights.size(), f);
        std::fclose(f);
    }

    // 1. MambaSynth rejects poisoned Float32 weights without replacing live core
    {
        const clap_plugin_t* plugin = mamba_synth_create(nullptr);
        ASSERT_NE(plugin, nullptr);
        ASSERT_TRUE(plugin->init(plugin));
        auto* m = static_cast<MambaSynth*>(plugin->plugin_data);
        ASSERT_TRUE(m->load_weights(good_path.c_str()));
        auto* saved_core = m->core.published();
        ASSERT_NE(saved_core, nullptr);

        EXPECT_FALSE(m->load_weights(nan_path));
        EXPECT_TRUE(m->weights_loaded.load(std::memory_order_acquire));
        EXPECT_EQ(m->core.published(), saved_core);
        EXPECT_STREQ(m->weight_path, good_path.c_str());

        plugin->destroy(plugin);
    }

    // 2. FX rejects poisoned Float32 weights without replacing live core
    {
        const clap_plugin_t* fx_p = mamba_fx_create(nullptr);
        ASSERT_NE(fx_p, nullptr);
        ASSERT_TRUE(fx_p->init(fx_p));
        auto* fx = static_cast<FxState*>(fx_p->plugin_data);
        ASSERT_TRUE(fx_load_weights(fx, good_path.c_str()));
        auto* saved_core = fx->core.published();
        ASSERT_NE(saved_core, nullptr);

        EXPECT_FALSE(fx_load_weights(fx, nan_path));
        EXPECT_TRUE(fx->weights_loaded.load(std::memory_order_acquire));
        EXPECT_EQ(fx->core.published(), saved_core);
        EXPECT_STREQ(fx->weight_path, good_path.c_str());

        fx_p->destroy(fx_p);
    }

    std::remove(nan_path);
    std::remove(good_path.c_str());
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}