#include "clap/clap_fx_plugin.h"
#include "clap/clap_plugin.h"    // reuse ParamSmooth, ParamAtom, etc.
#include "clap/clap_common_utils.h"
#include "clap/clap_gui.h"
#include "clap/param_table.h"
#include "core/ssm_inference_core.h"
#include "core/weight_loader.h"
#include "common/ring_buffer.h"
#include "common/conditioning_frame.h"
#include "config.h"
#include <cstring>
#include <cmath>
#include <algorithm>
#include <memory>
#include <new>
#include <cstdlib>
#include <cstdio>

// ponytail: Mamba FX reuses the synth's SSM core with minimal wrapper.
// If the FX needs different SSM behavior (e.g., no FiLM, different
// projection), add FX-specific SSM paths here.

namespace mamba {

static_assert(FX_PARAM_COUNT == kFxParamTableCount,
              "FX param table row count must match FxParamId");

static FxState* get_fx(const clap_plugin_t* plugin) {
    return plugin ? static_cast<FxState*>(plugin->plugin_data) : nullptr;
}

static void recompute_smooth_coefficients(FxState* f) {
    for (uint32_t i = 0; i < FX_PARAM_COUNT; ++i) {
        f->params[i].coeff = compute_one_pole_coeff(f->params[i].smooth_time_s, f->sample_rate);
    }
}

// Metadata (range, curve, smoothing time) comes from the shared table; the
// static_assert above pins the row count to FX_PARAM_COUNT.
static void init_param_metadata(FxState* f) {
    init_param_smooth(f->params, kFxParamTable);
}

// ---- CLAP plugin callbacks ----

static bool fx_init(const clap_plugin_t* plugin) {
    if (!plugin) return false;
    auto* f = get_fx(plugin);
    if (!f) return false;
    f->core_cfg = MambaConfig::max_config();
    f->core_cfg.num_layers = 1;
    auto* core = new (std::nothrow) SSMInferenceCore(f->core_cfg);
    if (!core) return false;
    f->core.publish(core);
    f->sample_rate = 48000.0;
    f->block_size = 512;
    f->is_active = false;
    f->is_processing.store(false, std::memory_order_relaxed);

    init_param_metadata(f);
    for (uint32_t i = 0; i < FX_PARAM_COUNT; ++i) {
        f->param_values[i].store(f->params[i].default_value, std::memory_order_relaxed);
        f->params[i].target.store(f->params[i].default_value, std::memory_order_relaxed);
        f->params[i].current.store(f->params[i].default_value, std::memory_order_relaxed);
    }
    recompute_smooth_coefficients(f);

    f->bypass_target.store(false, std::memory_order_relaxed);
    f->bypass_state.store(BYPASS_PROCESSING, std::memory_order_relaxed);
    f->bypass_fade.store(0.0f, std::memory_order_relaxed);
    f->weight_path[0] = '\0';
    f->loaded_sample_rate = -1.0;
    f->thread_check.set_host(f->host);

    // Do NOT auto-load weights here.  The correct model depends on the
    // sample rate, which is only known at activate() time.  See
    // fx_load_weights_for_rate() called from fx_activate().
    return true;
}

static void fx_destroy(const clap_plugin_t* plugin) {
    if (!plugin) return;
    auto* f = get_fx(plugin);
    if (f) {
        f->core.destroy();
        delete f;
    }
    delete plugin;
}

static bool fx_activate(const clap_plugin_t* plugin, double sample_rate,
                         uint32_t min_frames, uint32_t max_frames) {
    auto* f = get_fx(plugin);
    if (!f) return false;
    (void)min_frames;
    f->sample_rate = sample_rate;
    f->block_size = max_frames;
    f->is_active = true;
    recompute_smooth_coefficients(f);
    if (auto* c = f->core.published()) c->reset();
    for (uint32_t i = 0; i < FX_PARAM_COUNT; ++i) {
        f->params[i].current.store(
            f->params[i].target.load(std::memory_order_relaxed),
            std::memory_order_relaxed);
    }
    const bool bypassed = f->bypass_target.load(std::memory_order_acquire);
    f->bypass_state.store(bypassed ? BYPASS_BYPASSED : BYPASS_PROCESSING, std::memory_order_relaxed);
    f->bypass_fade.store(bypassed ? 1.0f : 0.0f, std::memory_order_relaxed);

    // Sample-rate-aware model selection:
    //   >= 88.2 kHz  -> small 1-layer model (models/trained_model_192k.bin)
    //   <  88.2 kHz  -> full 3-layer model (models/trained_model.bin)
    const bool need_small = sample_rate >= 88200.0;
    if (need_small && f->loaded_sample_rate < 88200.0) {
        fx_load_weights(f, "models/trained_model_192k.bin");
    } else if (!need_small && f->loaded_sample_rate >= 88200.0) {
        fx_load_weights(f, "models/trained_model.bin");
    } else if (f->loaded_sample_rate < 0.0) {
        // First activation: load default model for this sample rate
        fx_load_weights(f, "");
    }
    return true;
}

static void fx_deactivate(const clap_plugin_t* plugin) {
    auto* f = get_fx(plugin);
    if (!f) return;
    f->is_active = false;
}

static bool fx_start_processing(const clap_plugin_t* plugin) {
    auto* f = get_fx(plugin);
    if (!f) return false;
    f->is_processing.store(true, std::memory_order_release);
    return true;
}

static void fx_stop_processing(const clap_plugin_t* plugin) {
    auto* f = get_fx(plugin);
    if (!f) return;
    f->is_processing.store(false, std::memory_order_release);
}

static void fx_reset(const clap_plugin_t* plugin) {
    auto* f = get_fx(plugin);
    if (!f) return;
    if (auto* c = f->core.published()) c->reset();
    for (uint32_t i = 0; i < FX_PARAM_COUNT; ++i) {
        f->params[i].current.store(
            f->params[i].target.load(std::memory_order_relaxed),
            std::memory_order_relaxed);
    }
    const bool bypassed = f->param_values[FX_PARAM_BYPASS].load(std::memory_order_acquire) >= 0.5;
    f->bypass_target.store(bypassed, std::memory_order_release);
    f->bypass_state.store(bypassed ? BYPASS_BYPASSED : BYPASS_PROCESSING, std::memory_order_relaxed);
    f->bypass_fade.store(bypassed ? 1.0f : 0.0f, std::memory_order_relaxed);
}

static void apply_param_value(FxState* f, clap_id id, double value) {
    if (id >= FX_PARAM_COUNT || !std::isfinite(value)) return;
    const ParamSmooth& p = f->params[id];
    value = std::clamp(value, p.min_value, p.max_value);
    if (p.curve == PARAM_CURVE_STEPPED) {
        value = value >= 0.5 ? 1.0 : 0.0;
    }
    f->param_values[id].store(value, std::memory_order_release);
    f->params[id].target.store(value, std::memory_order_release);
    if (id == FX_PARAM_BYPASS) {
        f->bypass_target.store(value >= 0.5, std::memory_order_release);
    }
}

static uint32_t fx_params_count(const clap_plugin_t*) { return FX_PARAM_COUNT; }
static bool fx_params_get_info(const clap_plugin_t* plugin, uint32_t index, clap_param_info_t* info) {
    if (!plugin || !info || index >= FX_PARAM_COUNT) return false;
    auto* f = get_fx(plugin);
    if (!f) return false;
    std::memset(info, 0, sizeof(*info));
    const ParamDesc& desc = kFxParamTable[index];
    info->id = desc.id; info->cookie = &f->params[index];
    info->min_value = desc.min_value; info->max_value = desc.max_value;
    info->default_value = desc.default_value; info->flags = desc.clap_flags;
    // NOTE: module intentionally left empty, as-shipped (see O8 in REFACTORING_PLAN.md).
    std::strncpy(info->name, desc.name, CLAP_NAME_SIZE - 1); return true;
}
static bool fx_params_get_value(const clap_plugin_t* plugin, clap_id id, double* value) {
    if (!plugin || !value || id >= FX_PARAM_COUNT) return false;
    auto* f = get_fx(plugin);
    if (!f) return false;
    *value = f->param_values[id].load(std::memory_order_acquire); return true;
}
static bool fx_params_value_to_text(const clap_plugin_t* plugin, clap_id id, double value, char* out, uint32_t size) {
    if (!plugin || !get_fx(plugin)) return false;
    if (!out || size == 0 || id >= FX_PARAM_COUNT || !std::isfinite(value)) return false;
    return param_value_to_text(kFxParamTable[id].format, value, out, size);
}
static bool fx_params_text_to_value(const clap_plugin_t* plugin, clap_id id, const char* text, double* value) {
    if (!plugin || !get_fx(plugin)) return false;
    if (!text || !value || id >= FX_PARAM_COUNT) return false;
    const ParamDesc& desc = kFxParamTable[id];
    return param_text_to_value(desc.format, text, desc.min_value, desc.max_value, value);
}
static void fx_params_flush(const clap_plugin_t* plugin, const clap_input_events_t* in, const clap_output_events_t*) {
    if (!plugin || !in) return;
    auto* f = get_fx(plugin);
    if (!f) return;
    const uint32_t count = in->size(in);
    for (uint32_t i = 0; i < count; ++i) {
        const clap_event_header_t* hdr = in->get(in, i);
        if (!hdr || hdr->space_id != CLAP_CORE_EVENT_SPACE_ID || hdr->type != CLAP_EVENT_PARAM_VALUE ||
            hdr->size < sizeof(clap_event_param_value_t)) continue;
        const auto* ev = reinterpret_cast<const clap_event_param_value_t*>(hdr);
        if (ev->param_id < FX_PARAM_COUNT) apply_param_value(f, ev->param_id, ev->value);
    }
}
static const clap_plugin_params_t s_fx_params = {fx_params_count, fx_params_get_info, fx_params_get_value,
    fx_params_value_to_text, fx_params_text_to_value, fx_params_flush};
// FX: process audio in -> SSM -> audio out with dry/wet mix
static clap_process_status fx_process(const clap_plugin_t* plugin, const clap_process_t* process) {
    if (!plugin || !process || !process->audio_outputs || process->audio_outputs_count == 0)
        return CLAP_PROCESS_ERROR;
    auto* f = get_fx(plugin);
    if (!f) return CLAP_PROCESS_ERROR;
    ScopedFtzDaz ftz_guard;  // FTZ/DAZ for the block; MXCSR restored on exit (E8/E19)
    f->thread_check.mark_audio_thread();
    SSMInferenceCore* core = f->core.adopt();  // stable across this block (E12)
    clap_audio_buffer_t& out = process->audio_outputs[0];
    const clap_audio_buffer_t* in = process->audio_inputs && process->audio_inputs_count ? &process->audio_inputs[0] : nullptr;
    if ((!out.data32 && !out.data64) || out.channel_count == 0) return CLAP_PROCESS_ERROR;
    const size_t core_d_model = core ? core->config().d_model : 1;
    const bool loaded = f->weights_loaded.load(std::memory_order_acquire);
    double gain = f->params[FX_PARAM_GAIN].current.load(std::memory_order_relaxed);
    double mix = f->params[FX_PARAM_MIX].current.load(std::memory_order_relaxed);
    const double c_gain = f->params[FX_PARAM_GAIN].coeff;
    const double c_mix = f->params[FX_PARAM_MIX].coeff;
    double target_gain = f->params[FX_PARAM_GAIN].target.load(std::memory_order_acquire);
    double target_mix = f->params[FX_PARAM_MIX].target.load(std::memory_order_acquire);
    uint32_t bypass_state = f->bypass_state.load(std::memory_order_relaxed);
    float fade = f->bypass_fade.load(std::memory_order_relaxed);
    bool bypass = f->bypass_target.load(std::memory_order_acquire);
    const uint32_t event_count = process->in_events ? process->in_events->size(process->in_events) : 0;
    uint32_t event_index = 0;
    const uint32_t nc = in ? std::min<uint32_t>(in->channel_count, 2) : 0;
    for (uint32_t n = 0; n < process->frames_count; ++n) {
        bool param_updated = false;
        while (event_index < event_count) {
            const clap_event_header_t* hdr = process->in_events->get(process->in_events, event_index);
            if (!hdr) { ++event_index; continue; } if (hdr->time > n) break;
            if (hdr->space_id == CLAP_CORE_EVENT_SPACE_ID && hdr->type == CLAP_EVENT_PARAM_VALUE &&
                hdr->size >= sizeof(clap_event_param_value_t)) {
                const auto* ev = reinterpret_cast<const clap_event_param_value_t*>(hdr);
                apply_param_value(f, ev->param_id, ev->value);
                param_updated = true;
            }
            ++event_index;
        }
        if (param_updated) {
            target_gain = f->params[FX_PARAM_GAIN].target.load(std::memory_order_relaxed);
            target_mix = f->params[FX_PARAM_MIX].target.load(std::memory_order_relaxed);
            bypass = f->bypass_target.load(std::memory_order_acquire);
        }
        advance_bypass_machine(bypass, fade, bypass_state, 1u, FxState::BYPASS_FADE_RATE);
        advance_one_pole(gain, target_gain, c_gain);
        advance_one_pole(mix, target_mix, c_mix);
        float dry[2]{};
        for (uint32_t ch = 0; ch < nc; ++ch) {
            float raw = 0.0f;
            if (in->data32 && in->data32[ch]) raw = in->data32[ch][n];
            else if (in->data64 && in->data64[ch]) raw = static_cast<float>(in->data64[ch][n]);
            dry[ch] = std::isfinite(raw) ? std::clamp(raw, -1e6f, 1e6f) : 0.0f;
        }
        const float mono = nc > 1 ? 0.5f * (dry[0] + dry[1]) : dry[0];
        alignas(64) float processed[MAX_D_MODEL]{};
        const bool run_ssm = loaded && core && !(bypass_state == BYPASS_BYPASSED && fade >= 1.0f);
        if (run_ssm) {
            core->process_sample(mono, processed);
        }
        for (uint32_t ch = 0; ch < out.channel_count; ++ch) {
            const float d = ch < nc ? dry[ch] : mono;
            const float wet = processed[ch < core_d_model ? ch : 0] * static_cast<float>(gain);
            float sample = compute_mixed_sample(d, wet, static_cast<float>(mix), fade);
            if (!std::isfinite(sample)) sample = 0.0f;
            if (out.data32 && out.data32[ch]) out.data32[ch][n] = sample;
            if (out.data64 && out.data64[ch]) out.data64[ch][n] = sample;
        }
    }
    while (event_index < event_count) {
        const clap_event_header_t* hdr = process->in_events->get(process->in_events, event_index);
        if (hdr && hdr->space_id == CLAP_CORE_EVENT_SPACE_ID &&
            hdr->type == CLAP_EVENT_PARAM_VALUE &&
            hdr->size >= sizeof(clap_event_param_value_t)) {
            const auto* ev = reinterpret_cast<const clap_event_param_value_t*>(hdr);
            apply_param_value(f, ev->param_id, ev->value);
        }
        ++event_index;
    }
    f->params[FX_PARAM_GAIN].current.store(gain, std::memory_order_relaxed);
    f->params[FX_PARAM_MIX].current.store(mix, std::memory_order_relaxed);
    f->bypass_fade.store(fade, std::memory_order_relaxed);
    f->bypass_state.store(bypass_state, std::memory_order_relaxed);
    return CLAP_PROCESS_CONTINUE;
}
static uint32_t fx_tail_get(const clap_plugin_t* plugin) {
    if (!plugin) return 0;
    const auto* f = get_fx(plugin);
    if (!f) return 0;
    const double sr = f->sample_rate > 1.0 ? f->sample_rate : 48000.0;
    return static_cast<uint32_t>(std::clamp(0.1 * sr, 0.0, 4294967294.0));
}
static const clap_plugin_tail_t s_fx_tail = {fx_tail_get};

// ---------------------------------------------------------------------------
// Stream helpers & state serialization
// ---------------------------------------------------------------------------

// Shared stream serialization helpers provided by clap/clap_common_utils.h

bool fx_load_weights(FxState* f, const char* path) {
    if (!f) return false;

    WeightLoader tmp_loader;
    LoadError rc;

    if (path && *path) {
        // Explicit path given (e.g. from state restoration).
        rc = tmp_loader.load(path);
    } else {
        // No path: try resolution order — env vars, then module-relative /
        // CWD-relative trained_model.bin, then documented test_model.bin.
        rc = tmp_loader.load("");          // EMT_WEIGHTS / MAMBA_WEIGHTS + <module>/models/test_model.bin
        if (rc != LoadError::Ok) {
            rc = tmp_loader.load("models/trained_model.bin");
        }
        if (rc != LoadError::Ok) {
            rc = tmp_loader.load("models/test_model.bin");  // documented default
        }
    }

    if (rc != LoadError::Ok) return false;

    const auto& hdr = tmp_loader.header();
    if (!WeightLoader::fits_in_static_weights_with(hdr)) {
        return false;
    }

    MambaConfig new_cfg = f->core_cfg;
    new_cfg.d_state = hdr.d_state;
    new_cfg.d_model = hdr.d_model;
    new_cfg.d_inner = hdr.d_inner;
    new_cfg.nheads = hdr.nheads;
    new_cfg.headdim = hdr.headdim;
    new_cfg.mimo_rank = 1;  // D3 enforces rank-1 SISO; compact MAX_MIMO_RANK stride below
    new_cfg.cond_dim = hdr.cond_dim;
    new_cfg.num_layers = hdr.num_layers;
    new_cfg.num_rope_angles = hdr.d_state / 2;

    // Build the new engine off the audio path and publish it (E12).
    auto* new_core = new (std::nothrow) SSMInferenceCore(new_cfg);
    auto w_ptr = std::unique_ptr<SSMWeights>(new (std::nothrow) SSMWeights());
    if (!new_core || !w_ptr) {
        delete new_core;
        return false;
    }
    SSMWeights& w = *w_ptr;

    for (uint32_t layer = 0; layer < new_cfg.num_layers; ++layer) {
        if (tmp_loader.dequantize_layer_to(layer, w) != LoadError::Ok) {
            delete new_core;
            return false;
        }
        const float* raw_w = reinterpret_cast<const float*>(&w);
        const size_t n_floats = sizeof(SSMWeights) / sizeof(float);
        for (size_t idx = 0; idx < n_floats; ++idx) {
            if (!std::isfinite(raw_w[idx])) {
                delete new_core;
                return false;
            }
        }
        new_core->set_layer_weights(layer, w);
    }

    f->core_cfg = new_cfg;
    f->core.reclaim();   // free any previously retired core (main thread)
    f->core.publish(new_core);
    f->weights_loaded.store(true, std::memory_order_release);
    std::strncpy(f->weight_path, path, sizeof(f->weight_path) - 1);
    f->weight_path[sizeof(f->weight_path) - 1] = '\0';
    f->loaded_sample_rate =
        (std::strstr(path, "192k") != nullptr) ? 192000.0 : 44100.0;
    return true;
}

static constexpr uint32_t kFxStateMagic   = 0x4D465853u; // 'MFXS'
static constexpr uint32_t kFxStateVersion = 1u;

static bool fx_state_save(const clap_plugin_t* plugin, const clap_ostream_t* stream) {
    if (!plugin || !stream) return false;
    auto* f = get_fx(plugin);
    if (!f) return false;

    if (!stream_write_u32(stream, kFxStateMagic)) return false;
    if (!stream_write_u32(stream, kFxStateVersion)) return false;

    const double gain = f->param_values[FX_PARAM_GAIN].load(std::memory_order_acquire);
    if (!stream_write_f64(stream, gain)) return false;

    const double mix = f->param_values[FX_PARAM_MIX].load(std::memory_order_acquire);
    if (!stream_write_f64(stream, mix)) return false;

    const double bypass = (f->bypass_target.load(std::memory_order_acquire) ||
                           f->param_values[FX_PARAM_BYPASS].load(std::memory_order_acquire) >= 0.5) ? 1.0 : 0.0;
    if (!stream_write_f64(stream, bypass)) return false;

    uint32_t path_len = 0;
    if (f->weight_path[0] != '\0') {
        path_len = static_cast<uint32_t>(std::strlen(f->weight_path));
        if (path_len >= sizeof(f->weight_path)) {
            path_len = static_cast<uint32_t>(sizeof(f->weight_path) - 1);
        }
    }
    if (!stream_write_u32(stream, path_len)) return false;
    if (path_len > 0) {
        if (!stream_write_all(stream, f->weight_path, path_len)) return false;
    }

    return true;
}

static bool fx_state_load(const clap_plugin_t* plugin, const clap_istream_t* stream) {
    if (!plugin || !stream) return false;
    auto* f = get_fx(plugin);
    if (!f) return false;

    uint32_t magic = 0;
    if (!stream_read_u32(stream, magic)) return false;
    if (magic != kFxStateMagic) return false;

    uint32_t version = 0;
    if (!stream_read_u32(stream, version)) return false;
    if (version == 0 || version > kFxStateVersion) return false;

    double gain = 0.0;
    if (!stream_read_f64(stream, gain) || !std::isfinite(gain) ||
        gain < f->params[FX_PARAM_GAIN].min_value || gain > f->params[FX_PARAM_GAIN].max_value) {
        return false;
    }

    double mix = 0.0;
    if (!stream_read_f64(stream, mix) || !std::isfinite(mix) ||
        mix < f->params[FX_PARAM_MIX].min_value || mix > f->params[FX_PARAM_MIX].max_value) {
        return false;
    }

    double bypass = 0.0;
    if (!stream_read_f64(stream, bypass) || !std::isfinite(bypass) ||
        bypass < f->params[FX_PARAM_BYPASS].min_value || bypass > f->params[FX_PARAM_BYPASS].max_value) {
        return false;
    }

    uint32_t path_len = 0;
    if (!stream_read_u32(stream, path_len) || path_len >= sizeof(f->weight_path)) {
        return false;
    }

    char path_buf[sizeof(f->weight_path)] = {0};
    if (path_len > 0) {
        if (!stream_read_all(stream, path_buf, path_len)) return false;
    }
    path_buf[path_len] = '\0';

    // Validate/load weights BEFORE mutating live parameters or state.
    bool loaded_ok = false;
    if (path_len > 0) {
        std::FILE* probe = std::fopen(path_buf, "rb");
        if (probe) {
            std::fclose(probe);
            if (std::strcmp(path_buf, f->weight_path) != 0) {
                if (!fx_load_weights(f, path_buf)) return false;
            }
            loaded_ok = f->weights_loaded.load(std::memory_order_acquire);
        }
    }

    // Commit parameter and weight-path changes atomically after validation.
    apply_param_value(f, FX_PARAM_GAIN, gain);
    f->params[FX_PARAM_GAIN].current.store(gain, std::memory_order_release);

    apply_param_value(f, FX_PARAM_MIX, mix);
    f->params[FX_PARAM_MIX].current.store(mix, std::memory_order_release);

    const bool bypass_bool = (bypass >= 0.5);
    const double bypass_val = bypass_bool ? 1.0 : 0.0;
    apply_param_value(f, FX_PARAM_BYPASS, bypass_val);
    f->params[FX_PARAM_BYPASS].current.store(bypass_val, std::memory_order_release);

    f->bypass_target.store(bypass_bool, std::memory_order_release);
    f->bypass_fade.store(bypass_bool ? 1.0f : 0.0f, std::memory_order_relaxed);
    f->bypass_state.store(
        bypass_bool ? BYPASS_BYPASSED : BYPASS_PROCESSING,
        std::memory_order_relaxed);

    std::memset(f->weight_path, 0, sizeof(f->weight_path));
    if (path_len > 0) {
        std::memcpy(f->weight_path, path_buf, path_len);
        f->weight_path[path_len] = '\0';
        if (!loaded_ok) {
            f->weights_loaded.store(false, std::memory_order_release);
        }
    } else {
        f->weights_loaded.store(false, std::memory_order_release);
    }

    // Parameter values changed outside the flush/process path (E3).
    if (f->host && f->host->get_extension) {
        const auto* hp = static_cast<const clap_host_params_t*>(
            f->host->get_extension(f->host, CLAP_EXT_PARAMS));
        if (hp && hp->rescan) {
            hp->rescan(f->host, CLAP_PARAM_RESCAN_VALUES);
        }
    }

    return true;
}

const clap_plugin_state_t s_fx_state = { fx_state_save, fx_state_load };

static const void* fx_get_extension(const clap_plugin_t* plugin, const char* id) {
    if (!plugin || !id) return nullptr;
    if (std::strcmp(id, CLAP_EXT_AUDIO_PORTS) == 0) {
        // Reuse synth's audio port extension (stereo I/O)
        extern const clap_plugin_audio_ports_t s_audio_ports;
        return &s_audio_ports;
    }
    if (std::strcmp(id, CLAP_EXT_PARAMS) == 0) {
        return &s_fx_params;
    }
    if (std::strcmp(id, CLAP_EXT_STATE) == 0) {
        return &s_fx_state;
    }
    if (std::strcmp(id, CLAP_EXT_TAIL) == 0) {
        return &s_fx_tail;
    }
    if (std::strcmp(id, CLAP_EXT_LATENCY) == 0) {
        extern const clap_plugin_latency_t s_latency;
        return &s_latency;
    }
    return nullptr;
}

static void fx_on_main_thread(const clap_plugin_t* plugin) {
    auto* f = get_fx(plugin);
    if (f) {
        f->thread_check.set_host(f->host);
        f->core.reclaim();  // free cores the audio thread has retired (E12)
    }
}

// ---- Descriptor and plugin class ----

static const char* fx_features[] = {
    CLAP_PLUGIN_FEATURE_AUDIO_EFFECT,
    CLAP_PLUGIN_FEATURE_STEREO,
    nullptr
};

static const clap_plugin_descriptor_t fx_descriptor = {
    CLAP_VERSION_INIT,
    "com.emt.fx",
    "EmT FX",
    "EmT Audio",
    "https://emt-audio.com",
    "",
    "",
    "0.3.0",
    "EmT Mamba-3 SSM neural audio effect with FiLM conditioning",
    reinterpret_cast<const char* const*>(fx_features)
};

const clap_plugin_descriptor_t emt_fx_descriptor = fx_descriptor;
const clap_plugin_descriptor_t mamba_fx_descriptor = fx_descriptor;

static const clap_plugin_t fx_plugin_class = {
    &fx_descriptor,
    nullptr,
    fx_init,
    fx_destroy,
    fx_activate,
    fx_deactivate,
    fx_start_processing,
    fx_stop_processing,
    fx_reset,
    fx_process,
    fx_get_extension,
    fx_on_main_thread
};

const clap_plugin_t* mamba_fx_create(const clap_host_t* host) {
    auto* f = new (std::nothrow) FxState();
    if (!f) return nullptr;
    f->host = host;
    f->weights_loaded.store(false, std::memory_order_relaxed);
    f->block_size = 512;
    f->is_active = false;
    f->is_processing.store(false, std::memory_order_relaxed);
    f->bypass_target.store(false, std::memory_order_relaxed);
    f->bypass_state.store(BYPASS_PROCESSING, std::memory_order_relaxed);
    f->bypass_fade.store(0.0f, std::memory_order_relaxed);
    f->weight_path[0] = '\0';
    f->thread_check.set_host(host);
    for (uint32_t i = 0; i < FX_PARAM_COUNT; ++i)
        f->param_values[i].store(0.0, std::memory_order_relaxed);

    auto* plugin = new (std::nothrow) clap_plugin_t(fx_plugin_class);
    if (!plugin) { delete f; return nullptr; }
    plugin->plugin_data = f;
    return plugin;
}

} // namespace mamba
