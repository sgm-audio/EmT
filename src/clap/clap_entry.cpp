#include <clap/clap.h>
#include "clap/clap_plugin.h"
#include "clap/clap_fx_plugin.h"
#include <cstring>

namespace mamba {

extern const clap_plugin_descriptor_t emt_synth_descriptor;
extern const clap_plugin_descriptor_t emt_fx_descriptor;
const clap_plugin_t* mamba_synth_create(const clap_host_t* host);
const clap_plugin_t* mamba_fx_create(const clap_host_t* host);

} // namespace mamba

// EMT_PLUGIN_SYNTH / EMT_PLUGIN_FX: define exactly one to 1 to build a
// single-plugin .clap. Define both (or neither) to build both plugins.
// This lets DAWs see each plugin as a separate .clap file.
#ifndef EMT_PLUGIN_SYNTH
#define EMT_PLUGIN_SYNTH 1
#endif
#ifndef EMT_PLUGIN_FX
#define EMT_PLUGIN_FX 1
#endif

static constexpr uint32_t s_plugin_count =
#if EMT_PLUGIN_SYNTH && EMT_PLUGIN_FX
    2;
#else
    1;
#endif

static const clap_plugin_descriptor_t* s_descriptors[s_plugin_count] = {
#if EMT_PLUGIN_SYNTH
    &mamba::emt_synth_descriptor,
#endif
#if EMT_PLUGIN_FX
    &mamba::emt_fx_descriptor,
#endif
};

static uint32_t factory_get_plugin_count(const clap_plugin_factory_t* factory) {
    (void)factory;
    return s_plugin_count;
}

static const clap_plugin_descriptor_t* factory_get_plugin_descriptor(
    const clap_plugin_factory_t* factory, uint32_t index) {
    (void)factory;
    if (index < s_plugin_count) return s_descriptors[index];
    return nullptr;
}

static const clap_plugin_t* factory_create_plugin(
    const clap_plugin_factory_t* factory, const clap_host_t* host, const char* plugin_id) {
    (void)factory;
    if (!plugin_id) return nullptr;

#if EMT_PLUGIN_SYNTH
    if (!strcmp(plugin_id, mamba::emt_synth_descriptor.id) ||
        !strcmp(plugin_id, "com.mamba-ssm.synth")) {
        return mamba::mamba_synth_create(host);
    }
#endif

#if EMT_PLUGIN_FX
    if (!strcmp(plugin_id, mamba::emt_fx_descriptor.id) ||
        !strcmp(plugin_id, "com.mamba-ssm.fx")) {
        return mamba::mamba_fx_create(host);
    }
#endif

    return nullptr;
}

static const clap_plugin_factory_t s_factory = {
    factory_get_plugin_count,
    factory_get_plugin_descriptor,
    factory_create_plugin
};

static bool entry_init(const char* plugin_path) {
    (void)plugin_path;
    return true;
}

static void entry_deinit(void) {}

static const void* entry_get_factory(const char* factory_id) {
    if (!factory_id) return nullptr;
    if (strcmp(factory_id, CLAP_PLUGIN_FACTORY_ID) == 0) {
        return &s_factory;
    }
    return nullptr;
}

extern "C" {

CLAP_EXPORT extern const clap_plugin_entry_t clap_entry = {
    CLAP_VERSION_INIT,
    entry_init,
    entry_deinit,
    entry_get_factory
};

}
