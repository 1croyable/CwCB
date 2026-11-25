constexpr int Lanes = 8;
constexpr int Address = ADDRESS_DIM;
constexpr int Binding = BINDING_DIM;
constexpr int Width = Address * Binding;
constexpr int Partials = 2 * Address + 2;
constexpr int Interval = 4;
constexpr int Tiles = (Binding + Lanes - 1) / Lanes;
constexpr int Entries = Tiles * Address;
struct Vector { float x[Entries]; };

#if ADDRESS_DIM * BINDING_DIM <= 256
#define UNROLL _Pragma("unroll")
#else
#define UNROLL _Pragma("unroll 1")
#endif

__device__ __forceinline__ unsigned subgroup() {
    return 0xffu << ((threadIdx.x & 31) & ~7);
}

__device__ __forceinline__ float sum_group(float x) {
    #pragma unroll
    for (int offset = 4; offset; offset /= 2)
        x += __shfl_xor_sync(subgroup(), x, offset, Lanes);
    return x;
}

__device__ __forceinline__ Vector load(const float *p, int lane) {
    Vector result;
    UNROLL
    for (int i = 0; i < Entries; ++i) {
        const int coord = (i / Address) * Lanes + lane;
        result.x[i] = coord < Binding ? p[(i % Address) * Binding + coord] : 0.f;
    }
    return result;
}

__device__ __forceinline__ void store(float *p, int lane, Vector v) {
    UNROLL
    for (int i = 0; i < Entries; ++i) {
        const int coord = (i / Address) * Lanes + lane;
        if (coord < Binding) p[(i % Address) * Binding + coord] = v.x[i];
    }
}

__device__ __forceinline__ Vector direction(const float *address, const float *binding, int lane) {
    Vector result;
    UNROLL
    for (int i = 0; i < Entries; ++i) {
        const int coord = (i / Address) * Lanes + lane;
        result.x[i] = coord < Binding ? address[i % Address] * binding[coord] : 0.f;
    }
    return result;
}

__device__ __forceinline__ float dot(Vector a, Vector b) {
    float result = 0.f;
    UNROLL
    for (int i = 0; i < Entries; ++i) result += a.x[i] * b.x[i];
    return sum_group(result);
}

__device__ __forceinline__ Vector scale(float alpha, Vector m) {
    UNROLL
    for (int i = 0; i < Entries; ++i) m.x[i] *= alpha;
    return m;
}

__device__ __forceinline__ Vector update(Vector m, Vector q, float alpha, float beta, float target) {
    m = scale(alpha, m);
    const float project = dot(q, m);
    UNROLL
    for (int i = 0; i < Entries; ++i)
        m.x[i] = (m.x[i] - (beta * project) * q.x[i]) + target * (beta * q.x[i]);
    return m;
}

extern "C" __global__ void factored_forward(
    const float *M, const float *WA, const float *WB, const float *RA, const float *RB,
    const float *A, const float *B, const float *Target, float *Y, float *Final, float *Saved,
    int batches, int steps, int channels, int save
) {
    const int lane = threadIdx.x % Lanes;
    const int state = (blockIdx.x * blockDim.x + threadIdx.x) / Lanes;
    if (state >= batches * channels) return;
    const int bh = state / channels, c = state % channels;
    const int slots = (steps + Interval - 1) / Interval;
    Vector m = load(M + state * Width, lane);
    for (int t = 0; t < steps; ++t) {
        const int token = bh * steps + t, item = token * channels + c;
        if (save && t % Interval == 0)
            store(Saved + ((bh * slots + t / Interval) * channels + c) * Width, lane, m);
        const Vector q = direction(WA + token * Address, WB + item * Binding, lane);
        const Vector r = direction(RA + token * Address, RB + item * Binding, lane);
        const float read = dot(r, m);
        if (lane == 0) Y[item] = read;
        m = update(m, q, A[token], B[token], Target[item]);
    }
    store(Final + state * Width, lane, m);
}

extern "C" __global__ void factored_backward(
    const float *WA, const float *WB, const float *RA, const float *RB,
    const float *A, const float *B, const float *Target, const float *Saved,
    const float *GY, const float *GM, float *GMI, float *GWB, float *GRB,
    float *GTarget, float *partials, int batches, int steps, int channels
) {
    const int lane = threadIdx.x % Lanes;
    const int state = (blockIdx.x * blockDim.x + threadIdx.x) / Lanes;
    if (state >= batches * channels) return;
    const int bh = state / channels, c = state % channels;
    const int slots = (steps + Interval - 1) / Interval;
    Vector upstream = load(GM + state * Width, lane);
    for (int slot = slots - 1; slot >= 0; --slot) {
        const int first = slot * Interval;
        Vector m = load(Saved + ((bh * slots + slot) * channels + c) * Width, lane);
        Vector tape[Interval];
        #pragma unroll
        for (int offset = 0; offset < Interval; ++offset) {
            const int t = first + offset;
            tape[offset] = m;
            if (offset + 1 < Interval && t + 1 < steps) {
                const int token = bh * steps + t, item = token * channels + c;
                const Vector q = direction(WA + token * Address, WB + item * Binding, lane);
                m = update(m, q, A[token], B[token], Target[item]);
            }
        }
        #pragma unroll
        for (int offset = Interval - 1; offset >= 0; --offset) {
            const int t = first + offset;
            if (t >= steps) continue;
            const int token = bh * steps + t, item = token * channels + c;
            const float *wa = WA + token * Address, *ra = RA + token * Address;
            const float *wb = WB + item * Binding, *rb = RB + item * Binding;
            const Vector q = direction(wa, wb, lane), r = direction(ra, rb, lane);
            const float alpha = A[token], beta = B[token], target = Target[item], gy = GY[item];
            const Vector before = tape[offset], retained = scale(alpha, before);
            const float projection = dot(q, retained), gwrite = dot(upstream, q);
            const float lproj = beta * projection, lwrite = beta * gwrite;
            Vector gretained, gq, gr;
            UNROLL
            for (int i = 0; i < Entries; ++i) {
                gretained.x[i] = upstream.x[i] - lwrite * q.x[i];
                gq.x[i] = beta * (target * upstream.x[i]) - lproj * upstream.x[i]
                    - lwrite * retained.x[i];
                gr.x[i] = gy * before.x[i];
            }
            UNROLL
            for (int i = 0; i < Address; ++i) {
                float dwa = 0.f, dra = 0.f;
                UNROLL
                for (int tile = 0; tile < Tiles; ++tile) {
                    const int coord = tile * Lanes + lane;
                    const int entry = tile * Address + i;
                    if (coord < Binding) {
                        dwa += gq.x[entry] * wb[coord];
                        dra += gr.x[entry] * rb[coord];
                    }
                }
                dwa = sum_group(dwa);
                dra = sum_group(dra);
                if (lane == i % Lanes) {
                    partials[item * Partials + i] = dwa;
                    partials[item * Partials + Address + i] = dra;
                }
            }
            UNROLL
            for (int tile = 0; tile < Tiles; ++tile) {
                const int coord = tile * Lanes + lane;
                if (coord < Binding) {
                    float gwb = 0.f, grb = 0.f;
                    UNROLL
                    for (int i = 0; i < Address; ++i) {
                        const int entry = tile * Address + i;
                        gwb += gq.x[entry] * wa[i];
                        grb += gr.x[entry] * ra[i];
                    }
                    GWB[item * Binding + coord] = gwb;
                    GRB[item * Binding + coord] = grb;
                }
            }
            const float ga = dot(gretained, before);
            const float gb = dot(scale(target, upstream), q) - projection * gwrite;
            const float gt = dot(upstream, scale(beta, q));
            if (lane == 0) {
                partials[item * Partials + 2 * Address] = ga;
                partials[item * Partials + 2 * Address + 1] = gb;
                GTarget[item] = gt;
            }
            UNROLL
            for (int i = 0; i < Entries; ++i)
                upstream.x[i] = alpha * gretained.x[i] + gy * r.x[i];
        }
    }
    store(GMI + state * Width, lane, upstream);
}
