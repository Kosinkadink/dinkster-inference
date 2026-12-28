// Isolated BF16 weight/input matvec for the Qwen CPU-prefix experiment.
// The model forward, attention, norms, activation and sampling stay in Python.
#include <immintrin.h>
#include <cstdint>
#include <cstring>
#include <omp.h>

static __m256 load_bf16(const uint16_t *p) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p))), 16));
}

extern "C" int qwen_bf16_matvec(const uint16_t *x, const uint16_t *weight,
                               uint16_t *output, int rows, int columns) {
    if (rows < 1 || columns < 1 || columns % 32) return 1;
    #pragma omp parallel for schedule(static) num_threads(32)
    for (int r = 0; r < rows; ++r) {
        const uint16_t *w = weight + static_cast<int64_t>(r) * columns;
        __m256 a = _mm256_setzero_ps(), b = a, c = a, d = a;
        for (int i = 0; i < columns; i += 32) {
            a = _mm256_add_ps(a, _mm256_mul_ps(load_bf16(x + i), load_bf16(w + i)));
            b = _mm256_add_ps(b, _mm256_mul_ps(load_bf16(x + i + 8), load_bf16(w + i + 8)));
            c = _mm256_add_ps(c, _mm256_mul_ps(load_bf16(x + i + 16), load_bf16(w + i + 16)));
            d = _mm256_add_ps(d, _mm256_mul_ps(load_bf16(x + i + 24), load_bf16(w + i + 24)));
        }
        a = _mm256_add_ps(_mm256_add_ps(a, c), _mm256_add_ps(b, d));
        __m128 sum = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
        sum = _mm_hadd_ps(sum, sum);
        sum = _mm_hadd_ps(sum, sum);
        float value = _mm_cvtss_f32(sum);
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        output[r] = (bits & 0x7fffffffU) > 0x7f800000U ? 0x7fc0U
            : static_cast<uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
    }
    return 0;
}
