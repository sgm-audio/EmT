#include "core/weight_loader.h"
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <limits>
#include <string>

#ifdef _WIN32
#include <windows.h>
#undef min
#undef max
#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <dlfcn.h>
#endif

namespace mamba {

namespace {

// Directory the running module was loaded from (the plugin bundle in a host,
// the test binary in unit tests). Used so the default weight path does not
// depend on the host's CWD (E11).
void get_module_dir(char* out, size_t out_size) {
    out[0] = '\0';
    std::string p;
#if defined(_WIN32)
    HMODULE h = nullptr;
    GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                           GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                       reinterpret_cast<const char*>(&get_module_dir), &h);
    if (h) {
        char path[MAX_PATH];
        if (GetModuleFileNameA(h, path, MAX_PATH) > 0) p = path;
    }
    const char* sep = "\\/";
#else
    Dl_info info;
    if (dladdr(reinterpret_cast<const void*>(&get_module_dir), &info) &&
        info.dli_fname) {
        p = info.dli_fname;
    }
    const char* sep = "/";
#endif
    if (!p.empty()) {
        size_t slash = p.find_last_of(sep);
        if (slash != std::string::npos) p = p.substr(0, slash);
        std::strncpy(out, p.c_str(), out_size - 1);
        out[out_size - 1] = '\0';
    }
}

struct LayerQMetaRaw {
    float    scale;
    int32_t  zero_point;
    uint8_t  pad[8];
};
static_assert(sizeof(LayerQMetaRaw) == 16, "LayerQMetaRaw must be 16 bytes");

struct TensorQMetaRaw {
    float    scale;
    int32_t  zero_point;
    uint8_t  pad[8];
};
static_assert(sizeof(TensorQMetaRaw) == 16, "TensorQMetaRaw must be 16 bytes");

bool resolve_path(const char* path, char* out, size_t out_size) {
    if (path && *path) {
        std::snprintf(out, out_size, "%s", path);
        return true;
    }
    // Main thread only: resolve_weight_path runs during load_weights, never on
    // the audio thread, so std::getenv is safe here (clang-tidy concurrency-
    // mt-unsafe is suppressed by this contract, not silenced blindly).
    const char* env = std::getenv("EMT_WEIGHTS");
    if (!env || !*env) env = std::getenv("MAMBA_WEIGHTS");
    if (env && *env) {
        std::snprintf(out, out_size, "%s", env);
        return true;
    }
    // Default next to the loaded module (the plugin bundle), not the host's
    // CWD. A plugin whose host has an arbitrary CWD still finds its models/
    // directory (E11).
    char dir[1024];
    get_module_dir(dir, sizeof(dir));
    if (dir[0]) {
        std::snprintf(out, out_size, "%s/models/test_model.bin", dir);
    } else {
        std::snprintf(out, out_size, "models/test_model.bin");
    }
    return false;
}

} // namespace

// Exposed for tests (and as the documented default) so the resolution of an
// empty path can be asserted independent of the host's CWD.
void resolve_default_weight_path(char* out, size_t out_size) {
    resolve_path(nullptr, out, out_size);
}

WeightLoader::WeightLoader()
    : mapped_data_(nullptr), mapped_size_(0), fd_(-1),
      header_(nullptr), weight_data_(nullptr), weight_data_bytes_(0) {
    source_path_[0] = '\0';
}

WeightLoader::~WeightLoader() {
    unload();
}

LoadError WeightLoader::load(const char* path) {
    unload();
    cached_header_ = WeightFileHeader{};

    char resolved[1024];
    resolve_path(path, resolved, sizeof(resolved));
    std::snprintf(source_path_, sizeof(source_path_), "%s", resolved);

#ifdef _WIN32
    HANDLE hFile = CreateFileA(resolved, GENERIC_READ, FILE_SHARE_READ,
                               nullptr, OPEN_EXISTING,
                               FILE_ATTRIBUTE_READONLY, nullptr);
    if (hFile == INVALID_HANDLE_VALUE) return LoadError::OpenFailed;

    LARGE_INTEGER file_size;
    if (!GetFileSizeEx(hFile, &file_size)) { CloseHandle(hFile); return LoadError::StatFailed; }
    mapped_size_ = static_cast<size_t>(file_size.QuadPart);
    if (mapped_size_ < sizeof(WeightFileHeader)) {
        CloseHandle(hFile);
        mapped_size_ = 0;
        return LoadError::FileTooSmall;
    }

    HANDLE hMap = CreateFileMappingA(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hMap) { CloseHandle(hFile); return LoadError::MapFailed; }

    mapped_data_ = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(hMap);
    CloseHandle(hFile);

    if (!mapped_data_) return LoadError::MapViewFailed;
    fd_ = -1;
#else
    fd_ = open(resolved, O_RDONLY);
    if (fd_ < 0) return LoadError::OpenFailed;

    struct stat st;
    if (fstat(fd_, &st) < 0) { close(fd_); fd_ = -1; return LoadError::StatFailed; }
    mapped_size_ = static_cast<size_t>(st.st_size);
    if (mapped_size_ < sizeof(WeightFileHeader)) {
        close(fd_); fd_ = -1;
        mapped_size_ = 0;
        return LoadError::FileTooSmall;
    }

    mapped_data_ = mmap(nullptr, mapped_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (mapped_data_ == MAP_FAILED) {
        mapped_data_ = nullptr;
        close(fd_); fd_ = -1;
        return LoadError::MapFailed;
    }
#endif

    header_ = static_cast<const WeightFileHeader*>(mapped_data_);

    // Accept both version 1 (Mamba-1) and version 2 (Mamba-3)
    if (header_->magic != WEIGHT_MAGIC) {
        unload();
        return LoadError::BadMagic;
    }

    if (header_->version != 1 && header_->version != 2) {
        unload();
        return LoadError::BadVersion;
    }

    // Mamba-3 dimension validation
    if (header_->d_state   == 0 || header_->d_state   > MAX_D_STATE)  { unload(); return LoadError::DimsExceedLimits; }
    if (header_->d_model   == 0 || header_->d_model   > MAX_D_MODEL)  { unload(); return LoadError::DimsExceedLimits; }
    if (header_->d_inner   == 0 || header_->d_inner   > MAX_D_INNER)  { unload(); return LoadError::DimsExceedLimits; }
    if (header_->nheads    == 0 || header_->nheads    > MAX_NHEADS)   { unload(); return LoadError::DimsExceedLimits; }
    if (header_->headdim   == 0 || header_->headdim   > MAX_HEADDIM)  { unload(); return LoadError::DimsExceedLimits; }
    if (header_->cond_dim  == 0 || header_->cond_dim  > COND_DIM)     { unload(); return LoadError::DimsExceedLimits; }
    if (header_->num_layers== 0 || header_->num_layers > MAX_LAYERS) { unload(); return LoadError::DimsExceedLimits; }
    if (static_cast<uint64_t>(header_->nheads) * header_->headdim > header_->d_inner) {
        unload();
        return LoadError::DimsExceedLimits;
    }

    // Validate quantization format
    if (header_->quantization > static_cast<uint32_t>(QuantFormat::FP16)) {
        unload();
        return LoadError::BadQuantFormat;
    }

    // Deviation D3: rank-R MIMO is reserved in the file format, but the forward
    // pass implements rank-1 SISO per head only.  Refuse loudly instead of
    // silently running a rank-R model as rank 1.  Field is version-2 only and
    // 0 means "legacy file written before the field existed" -> rank 1.
    if (header_->version >= 2 && header_->mimo_rank > 1) {
        unload();
        return LoadError::MimoRankRefused;
    }

    // Compute offset of weight data (header + q-metadata) with overflow-safe
    // bounds and alignment checks before forming pointers into mapped_data_.
    const uint8_t* base = static_cast<const uint8_t*>(mapped_data_);
    const size_t avail_after_header = mapped_size_ - sizeof(WeightFileHeader);
    const size_t q_meta_size = static_cast<size_t>(header_->q_metadata_size);
    if (q_meta_size > avail_after_header) {
        unload();
        return LoadError::TruncatedData;
    }

    // Weight payload pointers are cast to float* (Float32) or uint16_t* (FP16).
    // Header is 64-byte aligned, so alignment depends on q_meta_size.
    if (quant_format() == QuantFormat::Float32 && (q_meta_size % alignof(float)) != 0) {
        unload();
        return LoadError::TruncatedData;
    }
    if (quant_format() == QuantFormat::FP16 && (q_meta_size % alignof(uint16_t)) != 0) {
        unload();
        return LoadError::TruncatedData;
    }

    if (header_->weight_data_size > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        unload();
        return LoadError::TruncatedData;
    }
    const size_t avail_after_qmeta = avail_after_header - q_meta_size;
    if (header_->weight_data_size > static_cast<uint64_t>(avail_after_qmeta)) {
        unload();
        return LoadError::TruncatedData;
    }

    weight_data_ = base + sizeof(WeightFileHeader) + q_meta_size;
    weight_data_bytes_ = static_cast<size_t>(header_->weight_data_size);

    // Per-layer size validation (overflow-safe)
    const size_t expected_bpl = bytes_per_layer();
    if (expected_bpl > std::numeric_limits<size_t>::max() / header_->num_layers) {
        unload();
        return LoadError::TruncatedData;
    }
    const size_t expected_total = expected_bpl * header_->num_layers;
    if (weight_data_bytes_ < expected_total) {
        unload();
        return LoadError::TruncatedData;
    }

    cached_header_ = *header_;
    return LoadError::Ok;
}

void WeightLoader::unload() {
    if (mapped_data_) {
#ifdef _WIN32
        UnmapViewOfFile(mapped_data_);
#else
        munmap(mapped_data_, mapped_size_);
#endif
        mapped_data_ = nullptr;
    }

    if (fd_ >= 0) {
#ifndef _WIN32
        close(fd_);
#endif
        fd_ = -1;
    }

    mapped_size_ = 0;
    header_ = nullptr;
    weight_data_ = nullptr;
    weight_data_bytes_ = 0;
    source_path_[0] = '\0';
}

bool WeightLoader::fits_in_static_weights() const {
    // NOTE: this used to call validate_dimensions(MAX_...), which requires
    // *exact equality* with the compiled maximum shape - so it returned
    // false for every file that was merely small enough to fit. The plugin
    // load path relied on that predicate and therefore rejected any model
    // whose layer count was not 1, including the shapes produced by
    // training/configs/*.yaml. Forward to the predicate that does the
    // intended '<=' comparison.
    return header_ != nullptr && fits_in_static_weights_with(*header_);
}

bool WeightLoader::validate_dimensions(uint32_t d_state, uint32_t d_model,
                                        uint32_t d_inner, uint32_t nheads,
                                        uint32_t headdim, uint32_t num_layers) const {
    if (!header_) return false;
    return header_->d_state    == d_state  &&
           header_->d_model    == d_model  &&
           header_->d_inner    == d_inner  &&
           header_->nheads     == nheads   &&
           header_->headdim    == headdim  &&
           header_->num_layers == num_layers;
}

size_t WeightLoader::elem_size() const {
    switch (quant_format()) {
        case QuantFormat::Float32:      return 4;
        case QuantFormat::Int8Tensor:
        case QuantFormat::Int8PerLayer: return 1;
        case QuantFormat::FP16:         return 2;
    }
    return 4;
}

size_t WeightLoader::bytes_per_layer() const {
    if (!header_) return 0;
    uint32_t ds = header_->d_state;
    uint32_t dm = header_->d_model;
    uint32_t di = header_->d_inner;
    uint32_t nh = header_->nheads;       // nheads
    uint32_t hd = header_->headdim;      // headdim
    uint32_t cd = header_->cond_dim;

    // Mamba-3 layout: in_proj stores all projections
    size_t in_proj_out = di * 2                    // z + x
                       + nh * MAX_MIMO_RANK * ds * 2  // B + C
                       + nh * 3                     // dd_dt + dd_A + trap
                       + MAX_NUM_ROPE_ANGLES;       // angles

    size_t elems = 0;
    elems += in_proj_out * dm;              // in_proj_w
    elems += nh;                             // dt_bias
    elems += nh * MAX_MIMO_RANK * ds;        // B_bias
    elems += nh * MAX_MIMO_RANK * ds;        // C_bias
    elems += ds;                             // B_norm_weight
    elems += ds;                             // C_norm_weight
    elems += nh * MAX_MIMO_RANK * hd;        // mimo_x
    elems += nh * MAX_MIMO_RANK * hd;        // mimo_z
    elems += nh * MAX_MIMO_RANK * hd;        // mimo_o
    elems += nh;                             // D_proj
    elems += dm * di;                        // out_proj_w
    elems += 2 * dm * cd;                    // film_proj_w
    elems += 2 * nh * cd;                    // dt_film_proj_w
    return elems * elem_size();
}

const uint8_t* WeightLoader::layer_base(uint32_t layer) const {
    if (!weight_data_ || !header_) return nullptr;
    if (layer >= header_->num_layers) return nullptr;
    return weight_data_ + layer * bytes_per_layer();
}

LoadError WeightLoader::get_layer_pointers(uint32_t layer,
                                     WeightLayerPointers& out) const {
    if (!header_ || !weight_data_) return LoadError::NotLoaded;
    if (quant_format() != QuantFormat::Float32) return LoadError::WrongQuantFormat;
    if (layer >= header_->num_layers) return LoadError::LayerOutOfRange;

    const uint8_t* base = layer_base(layer);
    if (!base) return LoadError::InternalError;
    const float* fbase = reinterpret_cast<const float*>(base);

    uint32_t ds = header_->d_state;
    uint32_t dm = header_->d_model;
    uint32_t di = header_->d_inner;
    uint32_t nh = header_->nheads;
    uint32_t hd = header_->headdim;
    uint32_t cd = header_->cond_dim;

    size_t in_proj_out = di * 2
                       + nh * MAX_MIMO_RANK * ds * 2
                       + nh * 3
                       + MAX_NUM_ROPE_ANGLES;

    size_t off = 0;
    out.in_proj_w     = fbase + off; off += in_proj_out * dm;
    out.dt_bias       = fbase + off; off += nh;
    out.B_bias        = fbase + off; off += nh * MAX_MIMO_RANK * ds;
    out.C_bias        = fbase + off; off += nh * MAX_MIMO_RANK * ds;
    out.B_norm_weight = fbase + off; off += ds;
    out.C_norm_weight = fbase + off; off += ds;
    out.mimo_x        = fbase + off; off += nh * MAX_MIMO_RANK * hd;
    out.mimo_z        = fbase + off; off += nh * MAX_MIMO_RANK * hd;
    out.mimo_o        = fbase + off; off += nh * MAX_MIMO_RANK * hd;
    out.D_proj        = fbase + off; off += nh;
    out.out_proj_w    = fbase + off; off += dm * di;
    out.film_proj_w   = fbase + off; off += 2 * dm * cd;
    out.dt_film_proj_w = fbase + off;
    return LoadError::Ok;
}

LoadError WeightLoader::get_layer_pointers_i8(uint32_t layer,
                                         WeightLayerPointersI8& out) const {
    if (!header_ || !weight_data_) return LoadError::NotLoaded;
    if (quant_format() != QuantFormat::Int8Tensor &&
        quant_format() != QuantFormat::Int8PerLayer) return LoadError::WrongQuantFormat;
    if (layer >= header_->num_layers) return LoadError::LayerOutOfRange;

    const uint8_t* base = layer_base(layer);
    if (!base) return LoadError::InternalError;
    const int8_t* ibase = reinterpret_cast<const int8_t*>(base);

    uint32_t ds = header_->d_state;
    uint32_t dm = header_->d_model;
    uint32_t di = header_->d_inner;
    uint32_t nh = header_->nheads;
    uint32_t hd = header_->headdim;
    uint32_t cd = header_->cond_dim;

    size_t in_proj_out = di * 2
                       + nh * MAX_MIMO_RANK * ds * 2
                       + nh * 3
                       + MAX_NUM_ROPE_ANGLES;

    size_t off = 0;
    out.in_proj_w     = ibase + off; off += in_proj_out * dm;
    out.dt_bias       = ibase + off; off += nh;
    out.B_bias        = ibase + off; off += nh * MAX_MIMO_RANK * ds;
    out.C_bias        = ibase + off; off += nh * MAX_MIMO_RANK * ds;
    out.B_norm_weight = ibase + off; off += ds;
    out.C_norm_weight = ibase + off; off += ds;
    out.mimo_x        = ibase + off; off += nh * MAX_MIMO_RANK * hd;
    out.mimo_z        = ibase + off; off += nh * MAX_MIMO_RANK * hd;
    out.mimo_o        = ibase + off; off += nh * MAX_MIMO_RANK * hd;
    out.D_proj        = ibase + off; off += nh;
    out.out_proj_w    = ibase + off; off += dm * di;
    out.film_proj_w   = ibase + off; off += 2 * dm * cd;
    out.dt_film_proj_w = ibase + off;
    return LoadError::Ok;
}

LoadError WeightLoader::get_layer_pointers_f16(uint32_t layer,
                                          WeightLayerPointersF16& out) const {
    if (!header_ || !weight_data_) return LoadError::NotLoaded;
    if (quant_format() != QuantFormat::FP16) return LoadError::WrongQuantFormat;
    if (layer >= header_->num_layers) return LoadError::LayerOutOfRange;

    const uint8_t* base = layer_base(layer);
    if (!base) return LoadError::InternalError;
    const uint16_t* hbase = reinterpret_cast<const uint16_t*>(base);

    uint32_t ds = header_->d_state;
    uint32_t dm = header_->d_model;
    uint32_t di = header_->d_inner;
    uint32_t nh = header_->nheads;
    uint32_t hd = header_->headdim;
    uint32_t cd = header_->cond_dim;

    size_t in_proj_out = di * 2
                       + nh * MAX_MIMO_RANK * ds * 2
                       + nh * 3
                       + MAX_NUM_ROPE_ANGLES;

    size_t off = 0;
    out.in_proj_w     = hbase + off; off += in_proj_out * dm;
    out.dt_bias       = hbase + off; off += nh;
    out.B_bias        = hbase + off; off += nh * MAX_MIMO_RANK * ds;
    out.C_bias        = hbase + off; off += nh * MAX_MIMO_RANK * ds;
    out.B_norm_weight = hbase + off; off += ds;
    out.C_norm_weight = hbase + off; off += ds;
    out.mimo_x        = hbase + off; off += nh * MAX_MIMO_RANK * hd;
    out.mimo_z        = hbase + off; off += nh * MAX_MIMO_RANK * hd;
    out.mimo_o        = hbase + off; off += nh * MAX_MIMO_RANK * hd;
    out.D_proj        = hbase + off; off += nh;
    out.out_proj_w    = hbase + off; off += dm * di;
    out.film_proj_w   = hbase + off; off += 2 * dm * cd;
    out.dt_film_proj_w = hbase + off;
    return LoadError::Ok;
}

LoadError WeightLoader::get_tensor_qparam(TensorQParam& out) const {
    if (!header_) return LoadError::NotLoaded;
    if (quant_format() != QuantFormat::Int8Tensor) return LoadError::WrongQuantFormat;

    if (header_->q_metadata_size < sizeof(TensorQMetaRaw)) return LoadError::QMetadataTooSmall;
    const uint8_t* base = static_cast<const uint8_t*>(mapped_data_);
    TensorQMetaRaw m{};
    std::memcpy(&m, base + sizeof(WeightFileHeader), sizeof(TensorQMetaRaw));
    out.scale = m.scale;
    out.zero_point = m.zero_point;
    return LoadError::Ok;
}

LoadError WeightLoader::get_layer_qparam(uint32_t layer, LayerQParam& out) const {
    if (!header_) return LoadError::NotLoaded;
    if (quant_format() != QuantFormat::Int8PerLayer) return LoadError::WrongQuantFormat;
    if (layer >= header_->num_layers) return LoadError::LayerOutOfRange;

    size_t needed = sizeof(LayerQMetaRaw) * header_->num_layers;
    if (header_->q_metadata_size < needed) return LoadError::QMetadataTooSmall;

    const uint8_t* base = static_cast<const uint8_t*>(mapped_data_);
    LayerQMetaRaw m{};
    std::memcpy(&m,
                base + sizeof(WeightFileHeader) + static_cast<size_t>(layer) * sizeof(LayerQMetaRaw),
                sizeof(LayerQMetaRaw));
    out.scale = m.scale;
    out.zero_point = m.zero_point;
    return LoadError::Ok;
}

LoadError WeightLoader::dequantize_layer_to(uint32_t layer, SSMWeights& out_f32) const {
    if (!header_ || !weight_data_) return LoadError::NotLoaded;
    if (layer >= header_->num_layers) return LoadError::LayerOutOfRange;

    uint32_t ds = header_->d_state;
    uint32_t dm = header_->d_model;
    uint32_t di = header_->d_inner;
    uint32_t nh = header_->nheads;
    uint32_t hd = header_->headdim;
    uint32_t cd = header_->cond_dim;

    size_t in_proj_out = di * 2
                       + nh * MAX_MIMO_RANK * ds * 2
                       + nh * 3
                       + MAX_NUM_ROPE_ANGLES;

    std::memset(&out_f32, 0, sizeof(out_f32));

    // Helper lambdas for row-by-row copy to avoid MAX_* stride corruption
    auto copy_in_proj = [&](auto get_val) {
        for (size_t r = 0; r < in_proj_out; ++r)
            for (size_t c = 0; c < dm; ++c)
                out_f32.in_proj_w[r][c] = get_val(r, c);
    };
    auto copy_1d = [&](auto& dst, auto get_val, size_t n) {
        for (size_t i = 0; i < n; ++i)
            dst[i] = get_val(i);
    };
    auto copy_mimo = [&](auto& dst, auto get_val) {
        for (size_t h = 0; h < nh; ++h)
            for (size_t r = 0; r < MAX_MIMO_RANK; ++r)
                for (size_t s = 0; s < ds; ++s)
                    dst[h][r][s] = get_val((h * MAX_MIMO_RANK + r) * ds + s);
    };
    auto copy_mimo_hd = [&](auto& dst, auto get_val) {
        for (size_t h = 0; h < nh; ++h)
            for (size_t r = 0; r < MAX_MIMO_RANK; ++r)
                for (size_t s = 0; s < hd; ++s)
                    dst[h][r][s] = get_val((h * MAX_MIMO_RANK + r) * hd + s);
    };
    auto copy_out_proj = [&](auto get_val) {
        for (size_t r = 0; r < dm; ++r)
            for (size_t c = 0; c < di; ++c)
                out_f32.out_proj_w[r][c] = get_val(r * di + c);
    };
    auto copy_film = [&](auto get_val) {
        for (size_t r = 0; r < 2 * dm; ++r)
            for (size_t c = 0; c < cd; ++c)
                out_f32.film_proj_w[r][c] = get_val(r * cd + c);
    };

    switch (quant_format()) {
        case QuantFormat::Float32: {
            WeightLayerPointers p;
            if (LoadError err = get_layer_pointers(layer, p); err != LoadError::Ok) return err;

            copy_in_proj([&](size_t r, size_t c) { return p.in_proj_w[r * dm + c]; });
            copy_1d(out_f32.dt_bias, [&](size_t i) { return p.dt_bias[i]; }, nh);
            copy_mimo(out_f32.B_bias, [&](size_t i) { return p.B_bias[i]; });
            copy_mimo(out_f32.C_bias, [&](size_t i) { return p.C_bias[i]; });
            copy_1d(out_f32.B_norm_weight, [&](size_t i) { return p.B_norm_weight[i]; }, ds);
            copy_1d(out_f32.C_norm_weight, [&](size_t i) { return p.C_norm_weight[i]; }, ds);
            copy_mimo_hd(out_f32.mimo_x, [&](size_t i) { return p.mimo_x[i]; });
            copy_mimo_hd(out_f32.mimo_z, [&](size_t i) { return p.mimo_z[i]; });
            copy_mimo_hd(out_f32.mimo_o, [&](size_t i) { return p.mimo_o[i]; });
            copy_1d(out_f32.D_proj, [&](size_t i) { return p.D_proj[i]; }, nh);
            copy_out_proj([&](size_t i) { return p.out_proj_w[i]; });
            copy_film([&](size_t i) { return p.film_proj_w[i]; });
            for (size_t r = 0; r < 2 * nh; ++r)
                for (size_t c = 0; c < cd; ++c)
                    out_f32.dt_film_proj_w[r][c] = p.dt_film_proj_w[r * cd + c];
            return LoadError::Ok;
        }
        case QuantFormat::Int8Tensor: {
            WeightLayerPointersI8 p;
            if (LoadError err = get_layer_pointers_i8(layer, p); err != LoadError::Ok) return err;
            TensorQParam qp;
            if (LoadError err = get_tensor_qparam(qp); err != LoadError::Ok) return err;
            if (!std::isfinite(qp.scale)) return LoadError::BadQuantFormat;

            auto deq = [&](int8_t v) { return qp.scale * (static_cast<float>(v) - static_cast<float>(qp.zero_point)); };

            copy_in_proj([&](size_t r, size_t c) { return deq(p.in_proj_w[r * dm + c]); });
            copy_1d(out_f32.dt_bias, [&](size_t i) { return deq(p.dt_bias[i]); }, nh);
            copy_mimo(out_f32.B_bias, [&](size_t i) { return deq(p.B_bias[i]); });
            copy_mimo(out_f32.C_bias, [&](size_t i) { return deq(p.C_bias[i]); });
            copy_1d(out_f32.B_norm_weight, [&](size_t i) { return deq(p.B_norm_weight[i]); }, ds);
            copy_1d(out_f32.C_norm_weight, [&](size_t i) { return deq(p.C_norm_weight[i]); }, ds);
            copy_mimo_hd(out_f32.mimo_x, [&](size_t i) { return deq(p.mimo_x[i]); });
            copy_mimo_hd(out_f32.mimo_z, [&](size_t i) { return deq(p.mimo_z[i]); });
            copy_mimo_hd(out_f32.mimo_o, [&](size_t i) { return deq(p.mimo_o[i]); });
            copy_1d(out_f32.D_proj, [&](size_t i) { return deq(p.D_proj[i]); }, nh);
            copy_out_proj([&](size_t i) { return deq(p.out_proj_w[i]); });
            copy_film([&](size_t i) { return deq(p.film_proj_w[i]); });
            for (size_t r = 0; r < 2 * nh; ++r)
                for (size_t c = 0; c < cd; ++c)
                    out_f32.dt_film_proj_w[r][c] = deq(p.dt_film_proj_w[r * cd + c]);
            return LoadError::Ok;
        }
        case QuantFormat::Int8PerLayer: {
            WeightLayerPointersI8 p;
            if (LoadError err = get_layer_pointers_i8(layer, p); err != LoadError::Ok) return err;
            LayerQParam qp;
            if (LoadError err = get_layer_qparam(layer, qp); err != LoadError::Ok) return err;
            if (!std::isfinite(qp.scale)) return LoadError::BadQuantFormat;

            auto deq = [&](int8_t v) { return qp.scale * (static_cast<float>(v) - static_cast<float>(qp.zero_point)); };

            copy_in_proj([&](size_t r, size_t c) { return deq(p.in_proj_w[r * dm + c]); });
            copy_1d(out_f32.dt_bias, [&](size_t i) { return deq(p.dt_bias[i]); }, nh);
            copy_mimo(out_f32.B_bias, [&](size_t i) { return deq(p.B_bias[i]); });
            copy_mimo(out_f32.C_bias, [&](size_t i) { return deq(p.C_bias[i]); });
            copy_1d(out_f32.B_norm_weight, [&](size_t i) { return deq(p.B_norm_weight[i]); }, ds);
            copy_1d(out_f32.C_norm_weight, [&](size_t i) { return deq(p.C_norm_weight[i]); }, ds);
            copy_mimo_hd(out_f32.mimo_x, [&](size_t i) { return deq(p.mimo_x[i]); });
            copy_mimo_hd(out_f32.mimo_z, [&](size_t i) { return deq(p.mimo_z[i]); });
            copy_mimo_hd(out_f32.mimo_o, [&](size_t i) { return deq(p.mimo_o[i]); });
            copy_1d(out_f32.D_proj, [&](size_t i) { return deq(p.D_proj[i]); }, nh);
            copy_out_proj([&](size_t i) { return deq(p.out_proj_w[i]); });
            copy_film([&](size_t i) { return deq(p.film_proj_w[i]); });
            for (size_t r = 0; r < 2 * nh; ++r)
                for (size_t c = 0; c < cd; ++c)
                    out_f32.dt_film_proj_w[r][c] = deq(p.dt_film_proj_w[r * cd + c]);
            return LoadError::Ok;
        }
        case QuantFormat::FP16: {
            WeightLayerPointersF16 p;
            if (LoadError err = get_layer_pointers_f16(layer, p); err != LoadError::Ok) return err;

            copy_in_proj([&](size_t r, size_t c) { return fp16_to_fp32(p.in_proj_w[r * dm + c]); });
            copy_1d(out_f32.dt_bias, [&](size_t i) { return fp16_to_fp32(p.dt_bias[i]); }, nh);
            copy_mimo(out_f32.B_bias, [&](size_t i) { return fp16_to_fp32(p.B_bias[i]); });
            copy_mimo(out_f32.C_bias, [&](size_t i) { return fp16_to_fp32(p.C_bias[i]); });
            copy_1d(out_f32.B_norm_weight, [&](size_t i) { return fp16_to_fp32(p.B_norm_weight[i]); }, ds);
            copy_1d(out_f32.C_norm_weight, [&](size_t i) { return fp16_to_fp32(p.C_norm_weight[i]); }, ds);
            copy_mimo_hd(out_f32.mimo_x, [&](size_t i) { return fp16_to_fp32(p.mimo_x[i]); });
            copy_mimo_hd(out_f32.mimo_z, [&](size_t i) { return fp16_to_fp32(p.mimo_z[i]); });
            copy_mimo_hd(out_f32.mimo_o, [&](size_t i) { return fp16_to_fp32(p.mimo_o[i]); });
            copy_1d(out_f32.D_proj, [&](size_t i) { return fp16_to_fp32(p.D_proj[i]); }, nh);
            copy_out_proj([&](size_t i) { return fp16_to_fp32(p.out_proj_w[i]); });
            copy_film([&](size_t i) { return fp16_to_fp32(p.film_proj_w[i]); });
            for (size_t r = 0; r < 2 * nh; ++r)
                for (size_t c = 0; c < cd; ++c)
                    out_f32.dt_film_proj_w[r][c] = fp16_to_fp32(p.dt_film_proj_w[r * cd + c]);
            return LoadError::Ok;
        }
    }
    return LoadError::InternalError;
}

} // namespace mamba
