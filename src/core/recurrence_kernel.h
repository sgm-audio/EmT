#ifndef RECURRENCE_KERNEL_H
#define RECURRENCE_KERNEL_H

// Scalar SSM recurrence kernels, split out of SSMBlock::step_recurrence.
//
// Why this file exists: the recurrence is the one place where this build can
// diverge from the Mamba-3 paper (deviations D1 and D2 in
// ARCHITECTURE_FIDELITY.md §2).  Keeping the arithmetic here means the
// discretization can change in one place, the NumPy reference can be diffed
// against it function by function, and a unit test can pin it without
// constructing a whole SSMBlock or loading weights.
//
// Contract for every function in this header — it runs on the audio thread:
//   * no allocation, no locks, no file/network I/O, no logging
//   * no exceptions (`noexcept` on everything), no RTTI, no virtual calls
//   * no hidden state: the caller passes explicit slices, the kernel reads and
//     writes only those slices, and nothing is stored between calls
//   * fixed-size loops over caller-provided lengths; no recursion
//
// The rule implemented today is the two-term bilinear (Tustin) update on a
// real pole, with `A <= 0` clamped upstream so |a_bar| < 1:
//
//   half        = A * dt / 2
//   a_bar       = (1 + half) / (1 - half)          state decay
//   b_bar_scale = dt / (1 - half)                  gain on B . x
//   h          <- a_bar * h + b_bar_scale * (B . x)
//   y          += C . h
//
// D1 replaces this with the three-term exponential-trapezoidal form
// (alpha/beta/gamma over a one-sample B.x history); D2 adds the 2x2 rotation
// on (re, im).  Both land here, and the signatures stay explicit so the
// Python reference can be checked against them term by term.

#include <algorithm>
#include <cmath>
#include <cstddef>

#if defined(__SSE2__) || defined(_M_AMD64) || defined(_M_X64)
#include <emmintrin.h>
#define MAMBA_REC_SSE2 1
#else
#define MAMBA_REC_SSE2 0
#endif

namespace mamba {
namespace recurrence {

// Bilinear discretization of the continuous pole A for one step dt.
struct BilinearCoeffs {
    float a_bar;        // multiplier on the carried state
    float b_bar_scale;  // multiplier on the input term B . x
};

// Coeffs for one head.  For normal finite poles `A < 0` and steps `dt > 0`,
// this computes the exact Tustin expression `(1 + half) / (1 - half)` and
// `dt / (1 - half)`.  When `dt == 0` with finite `A`, zero time elapsed so
// `a_bar = 1, b_bar_scale = 0` (the state freezes cleanly).  Negative `dt`
// or non-finite inputs return `{0, 0}`, and extreme negative products that
// would round `a_bar` to -1.0f (Nyquist ringing) are clamped strictly inside
// (-1, 1).
inline BilinearCoeffs bilinear_coeffs(float A, float dt) noexcept {
    if (!std::isfinite(A) || !std::isfinite(dt) || dt < 0.0f) {
        return {0.0f, 0.0f};
    }
    if (!(dt > 0.0f)) {
        return {1.0f, 0.0f};
    }
    const float half = A * dt * 0.5f;
    if (!std::isfinite(half)) {
        return {A < 0.0f ? -0.999999f : 0.0f, 0.0f};
    }
    if (half >= 1.0f) {
        return {0.0f, 0.0f};
    }
    const float denom = 1.0f - half;
    if (!std::isfinite(denom) || denom <= 0.0f) {
        return {0.0f, 0.0f};
    }
    const float inv = 1.0f / denom;
    float a_bar = (1.0f + half) * inv;
    float b_bar = dt * inv;
    if (!std::isfinite(a_bar) || a_bar <= -1.0f || a_bar >= 1.0f) {
        a_bar = std::isfinite(a_bar) ? std::clamp(a_bar, -0.999999f, 0.999999f) : 0.0f;
    }
    if (!std::isfinite(b_bar)) {
        b_bar = 0.0f;
    }
    return {a_bar, b_bar};
}

// One state element for one (head, head-dim, state-index) triple:
//   h <- a_bar * h + b_bar_scale * B * x
//   y += C * h
// The multiplication order is fixed (a_bar*h first, then b_bar*B*x, then C*h)
// so the output is reproducible across compilers for the same inputs.
inline void two_term_element(float& h, float& y, float a_bar, float b_bar_scale, float B, float C,
                             float x) noexcept {
    h = a_bar * h + b_bar_scale * B * x;
    y += C * h;
}

// One head, all head-dim x state-index elements.
//
// Slices (all owned by the caller):
//   h    h[headdim][d_state], row-major and tight (stride d_state)
//   y    y[headdim], accumulated in place (the caller zeroes it once per step)
//   B, C B[d_state], C[d_state] for this head and the active MIMO rank
//   x    x[headdim] for this head
//
// The SSE2 path vectorizes over the state-index dimension (4 elements at a
// time), preserving the per-element arithmetic order:
//   h = a_bar * h + b_bar_scale * B * x   (new h first)
//   y += C * h                             (then accumulate with new h)
inline void two_term_head(float* h, float* y, const float* B, const float* C, const float* x,
                          size_t headdim, size_t d_state, BilinearCoeffs k) noexcept {
#if MAMBA_REC_SSE2
    const __m128 va_bar = _mm_set1_ps(k.a_bar);
    for (size_t d = 0; d < headdim; ++d) {
        float* h_row = h + d * d_state;
        const float x_d = x[d];
        const __m128 vb_bar_x = _mm_set1_ps(k.b_bar_scale * x_d);
        __m128 vy_acc = _mm_setzero_ps();
        size_t s = 0;
        for (; s + 4 <= d_state; s += 4) {
            __m128 vh = _mm_loadu_ps(h_row + s);
            __m128 vB = _mm_loadu_ps(B + s);
            __m128 vC = _mm_loadu_ps(C + s);
            // h = a_bar * h + b_bar_scale * B * x  (new h)
            vh = _mm_add_ps(_mm_mul_ps(va_bar, vh), _mm_mul_ps(vb_bar_x, vB));
            _mm_storeu_ps(h_row + s, vh);
            // y += C * h  (using NEW h)
            __m128 vy = _mm_mul_ps(vC, vh);
            vy_acc = _mm_add_ps(vy_acc, vy);
        }
        // Horizontal add of accumulated y contributions
        float tmp[4];
        _mm_storeu_ps(tmp, vy_acc);
        y[d] += tmp[0] + tmp[1] + tmp[2] + tmp[3];
        // Tail elements (scalar)
        for (; s < d_state; ++s) {
            two_term_element(h_row[s], y[d], k.a_bar, k.b_bar_scale, B[s], C[s], x_d);
        }
    }
#else
    for (size_t d = 0; d < headdim; ++d) {
        float* h_row = h + d * d_state;
        const float x_d = x[d];
        for (size_t s = 0; s < d_state; ++s) {
            two_term_element(h_row[s], y[d], k.a_bar, k.b_bar_scale, B[s], C[s], x_d);
        }
    }
#endif
}

} // namespace recurrence
} // namespace mamba

#endif // RECURRENCE_KERNEL_H
