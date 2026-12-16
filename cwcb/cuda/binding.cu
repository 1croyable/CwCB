#ifndef KDIM
#define KDIM 64
#endif
#ifndef RANK
#define RANK 8
#endif

constexpr int K = KDIM, R = RANK;
constexpr int LANES = K < 64 ? K / 2 : 32;
constexpr int FEATURES = K / LANES;
constexpr int THREADS = 128, CHANNEL_TILE = THREADS / LANES;
constexpr float EPS = 1e-6f;

__device__ __forceinline__ float group_sum(float x) {
    #pragma unroll
    for (int step = LANES / 2; step; step /= 2)
        x += __shfl_xor_sync(0xffffffffu, x, step, LANES);
    return x;
}

template <bool Backward>
__device__ __forceinline__ void bind(
    const float* X, const float* Z, const float* U, const float* Y, const float* DY, const float* Inv,
    float* Out, float* OutInv, float* DX, float* DU, int heads, int steps, int channels, int batch,
    int normalize
) {
    const int groups = (channels + CHANNEL_TILE - 1) / CHANNEL_TILE;
    const int group = blockIdx.x % groups, row = blockIdx.x / groups;
    const int head = (row / steps) % heads, b = row / (steps * heads), t = row % steps;
    const int tid = threadIdx.x, local_channel = tid / LANES, lane = tid % LANES;
    const int channel = group * CHANNEL_TILE + local_channel, offset = lane * FEATURES;
    const bool active = channel < channels;
    const long long i = (long long)row * channels + channel;

    const float* x = X + (long long)row * K + offset;
    const float* z = Z + (long long)row * R;

    // DC and Nyquist are real. The remaining bins use real/imaginary pairs.
    float gain[FEATURES];
    #pragma unroll
    for (int e = 0; e < FEATURES; ++e) gain[e] = offset + e < 2 || !(e & 1) ? 1.f : 0.f;

    if (active) {
        const float* u = U + ((long long)head * channels + channel) * R * K + offset;
        #pragma unroll
        for (int j = 0; j < R; ++j) {
            const float scalar = z[j];
            #pragma unroll
            for (int e = 0; e < FEATURES; ++e)
                gain[e] = fmaf(scalar, u[j * K + e], gain[e]);
        }
    }

    if constexpr (!Backward) {
        float y[FEATURES], squares = 0.f;
        #pragma unroll
        for (int e = 0; e < FEATURES; e += 2) {
            if (offset + e == 0) {
                y[e] = x[e] * gain[e];
                y[e + 1] = x[e + 1] * gain[e + 1];
            } else {
                y[e] = x[e] * gain[e] - x[e + 1] * gain[e + 1];
                y[e + 1] = x[e] * gain[e + 1] + x[e + 1] * gain[e];
            }
            squares = fmaf(y[e], y[e], fmaf(y[e + 1], y[e + 1], squares));
        }

        const float total = normalize ? group_sum(squares) : 0.f;
        const float inv = normalize ? rsqrtf(fmaxf(total, EPS * EPS)) : 1.f;

        if (active) {
            #pragma unroll
            for (int e = 0; e < FEATURES; ++e) Out[i * K + offset + e] = y[e] * inv;

            // A negative inverse skips the normalization projection in backward.
            if (OutInv && lane == 0) OutInv[i] = total > EPS * EPS ? inv : -inv;
        }
    } else {
        __shared__ float partial[CHANNEL_TILE][K];
        float y[FEATURES], gy[FEATURES], dot = 0.f, dx[FEATURES] = {};
        const float inv = active ? Inv[i] : 0.f;
        #pragma unroll
        for (int e = 0; e < FEATURES; ++e) {
            y[e] = active ? Y[i * K + offset + e] : 0.f;
            gy[e] = active ? DY[i * K + offset + e] : 0.f;
            dot = fmaf(y[e], gy[e], dot);
        }

        dot = group_sum(dot);

        if (active) {
            const long long gain_row = ((long long)head * batch + b) * steps + t;
            float* du = DU + (gain_row * channels + channel) * K + offset;
            #pragma unroll
            for (int e = 0; e < FEATURES; e += 2) {
                const float a = (gy[e] - (inv > 0.f ? dot * y[e] : 0.f)) * fabsf(inv);
                const float b = (gy[e + 1] - (inv > 0.f ? dot * y[e + 1] : 0.f)) * fabsf(inv);

                if (offset + e == 0) {
                    dx[e] = a * gain[e];
                    dx[e + 1] = b * gain[e + 1];
                    du[e] = a * x[e];
                    du[e + 1] = b * x[e + 1];
                } else {
                    dx[e] = a * gain[e] + b * gain[e + 1];
                    dx[e + 1] = b * gain[e] - a * gain[e + 1];
                    du[e] = a * x[e] + b * x[e + 1];
                    du[e + 1] = b * x[e] - a * x[e + 1];
                }
            }
        }

        #pragma unroll
        for (int e = 0; e < FEATURES; ++e) partial[local_channel][offset + e] = dx[e];
        __syncthreads();

        for (int j = tid; j < K; j += THREADS) {
            float total = 0.f;
            #pragma unroll
            for (int c = 0; c < CHANNEL_TILE; ++c) total += partial[c][j];
            DX[(((long long)group * batch * heads + b * heads + head) * steps + t) * K + j] = total;
        }
    }
}

extern "C" __global__ void cwcb_bind_forward(
    const float* x, const float* z, const float* u, float* y, float* inv,
    int heads, int steps, int channels, int batch, int normalize
) {
    bind<false>(x, z, u, nullptr, nullptr, nullptr, y, inv, nullptr, nullptr, heads, steps, channels, batch, normalize);
}

extern "C" __global__ void cwcb_bind_backward(
    const float* x, const float* z, const float* u, const float* y, const float* dy, const float* inv,
    float* dx, float* du, int heads, int steps, int channels, int batch
) {
    bind<true>(x, z, u, y, dy, inv, nullptr, nullptr, dx, du, heads, steps, channels, batch, 0);
}
