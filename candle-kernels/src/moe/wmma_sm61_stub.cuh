// LOCAL SPIKE PATCH (not upstream, not in the Faro repo).
//
// `<mma.h>` populates `nvcuda::wmma` only for `__CUDA_ARCH__ >= 700`; Pascal
// (sm_61) has no tensor cores. `moe_wmma.cu` and `moe_wmma_gguf.cu` use the API
// unguarded, so candle-kernels cannot be compiled for Pascal *at all* — not even
// for a dense model that never dispatches to a MoE kernel.
//
// These stubs exist only to let the sm_61 device pass parse. They compute
// nothing. Any kernel that reaches them would produce garbage, which is
// acceptable here because Qwen3-4B-Instruct is dense: the MoE path is never
// entered. Do not mistake this for Pascal MoE support.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
namespace nvcuda {
namespace wmma {

struct matrix_a {};
struct matrix_b {};
struct accumulator {};
struct row_major {};
struct col_major {};

enum layout_t { mem_row_major, mem_col_major };

template <typename Use, int M, int N, int K, typename T, typename Layout = void>
struct fragment {
    T x[8];
};

template <typename F, typename V>
__device__ inline void fill_fragment(F &, V) {}

template <typename F, typename T>
__device__ inline void load_matrix_sync(F &, const T *, unsigned) {}

template <typename F, typename T>
__device__ inline void load_matrix_sync(F &, const T *, unsigned, layout_t) {}

template <typename D, typename A, typename B, typename C>
__device__ inline void mma_sync(D &, const A &, const B &, const C &) {}

template <typename T, typename F>
__device__ inline void store_matrix_sync(T *, const F &, unsigned, layout_t) {}

} // namespace wmma
} // namespace nvcuda
#endif
