// Apple Metal GPU compute bridge for bitos-ai-backend (T-02.7).
// Compiled only on macOS when `--features metal` is enabled.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>

static NSString *const kBitosMetalShaders = @R"MSL(
#include <metal_stdlib>
using namespace metal;

constant uint TILE = 16;

struct MatMulParams {
    uint batch;
    uint m;
    uint k;
    uint n;
};

// Tiled 16x16 threadgroup shared-memory batched GEMM: [B, M, K] @ [B, K, N] -> [B, M, N]
kernel void matmul_f32(
    device const float *lhs [[buffer(0)]],
    device const float *rhs [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant MatMulParams &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    uint col = gid.x;
    uint row = gid.y;
    uint b = gid.z;
    if (b >= p.batch) return;

    threadgroup float tileA[TILE][TILE];
    threadgroup float tileB[TILE][TILE];

    uint a_base = b * p.m * p.k;
    uint b_base = b * p.k * p.n;
    uint c_base = b * p.m * p.n;

    float acc = 0.0f;
    uint num_tiles = (p.k + TILE - 1) / TILE;

    for (uint t = 0; t < num_tiles; ++t) {
        uint a_col = t * TILE + tid.x;
        uint b_row = t * TILE + tid.y;

        tileA[tid.y][tid.x] = (row < p.m && a_col < p.k) ? lhs[a_base + row * p.k + a_col] : 0.0f;
        tileB[tid.y][tid.x] = (b_row < p.k && col < p.n) ? rhs[b_base + b_row * p.n + col] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = 0; i < TILE; ++i) {
            acc = fma(tileA[tid.y][i], tileB[i][tid.x], acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < p.m && col < p.n) {
        out[c_base + row * p.n + col] = acc;
    }
}

struct RowParams {
    uint rows;
    uint cols;
    float eps;
};

// Numerically stable row-wise Softmax (1 threadgroup per row, 256 threads).
kernel void softmax_f32(
    device const float *input [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant RowParams &p [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (row >= p.rows) return;
    device const float *x = input + row * p.cols;
    device float *y = out + row * p.cols;

    threadgroup float shared[256];

    float local_max = -INFINITY;
    for (uint i = tid; i < p.cols; i += tg_size) {
        local_max = max(local_max, x[i]);
    }
    shared[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] = max(shared[tid], shared[tid + s]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float row_max = shared[0];

    float local_sum = 0.0f;
    for (uint i = tid; i < p.cols; i += tg_size) {
        float e = exp(x[i] - row_max);
        y[i] = e;
        local_sum += e;
    }
    shared[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_sum = 1.0f / shared[0];

    for (uint i = tid; i < p.cols; i += tg_size) {
        y[i] *= inv_sum;
    }
}

// Row-wise RMSNorm: out[r, c] = x[r, c] * rsqrt(mean(x[r]^2) + eps) * weight[c]
kernel void rmsnorm_f32(
    device const float *input [[buffer(0)]],
    device const float *weight [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant RowParams &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (row >= p.rows) return;
    device const float *x = input + row * p.cols;
    device float *y = out + row * p.cols;

    threadgroup float shared[256];

    float local_sq = 0.0f;
    for (uint i = tid; i < p.cols; i += tg_size) {
        float v = x[i];
        local_sq = fma(v, v, local_sq);
    }
    shared[tid] = local_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_rms = rsqrt(shared[0] / float(p.cols) + p.eps);

    for (uint i = tid; i < p.cols; i += tg_size) {
        y[i] = x[i] * inv_rms * weight[i];
    }
}
)MSL";

@interface BitosMetalContext : NSObject
@property (nonatomic, strong) id<MTLDevice> device;
@property (nonatomic, strong) id<MTLCommandQueue> queue;
@property (nonatomic, strong) id<MTLComputePipelineState> matmulPso;
@property (nonatomic, strong) id<MTLComputePipelineState> softmaxPso;
@property (nonatomic, strong) id<MTLComputePipelineState> rmsnormPso;
@property (nonatomic, copy) NSString *deviceName;
@end

@implementation BitosMetalContext
@end

typedef struct {
    uint32_t batch;
    uint32_t m;
    uint32_t k;
    uint32_t n;
} BitosMatMulParams;

typedef struct {
    uint32_t rows;
    uint32_t cols;
    float eps;
} BitosRowParams;

void *bitos_metal_create_context(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            return NULL;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (!queue) {
            return NULL;
        }
        NSError *error = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:kBitosMetalShaders
                                                  options:nil
                                                    error:&error];
        if (!lib) {
            return NULL;
        }

        id<MTLFunction> fnMatmul = [lib newFunctionWithName:@"matmul_f32"];
        id<MTLFunction> fnSoftmax = [lib newFunctionWithName:@"softmax_f32"];
        id<MTLFunction> fnRms = [lib newFunctionWithName:@"rmsnorm_f32"];
        if (!fnMatmul || !fnSoftmax || !fnRms) {
            return NULL;
        }

        id<MTLComputePipelineState> psoMatmul =
            [device newComputePipelineStateWithFunction:fnMatmul error:&error];
        id<MTLComputePipelineState> psoSoftmax =
            [device newComputePipelineStateWithFunction:fnSoftmax error:&error];
        id<MTLComputePipelineState> psoRms =
            [device newComputePipelineStateWithFunction:fnRms error:&error];
        if (!psoMatmul || !psoSoftmax || !psoRms) {
            return NULL;
        }

        BitosMetalContext *ctx = [[BitosMetalContext alloc] init];
        ctx.device = device;
        ctx.queue = queue;
        ctx.matmulPso = psoMatmul;
        ctx.softmaxPso = psoSoftmax;
        ctx.rmsnormPso = psoRms;
        ctx.deviceName = device.name ?: @"Apple Metal GPU";

        return (__bridge_retained void *)ctx;
    }
}

void bitos_metal_destroy_context(void *ctx_ptr) {
    if (!ctx_ptr) return;
    @autoreleasepool {
        BitosMetalContext *ctx = (__bridge_transfer BitosMetalContext *)ctx_ptr;
        (void)ctx;
    }
}

const char *bitos_metal_device_name(void *ctx_ptr) {
    if (!ctx_ptr) return "unknown";
    BitosMetalContext *ctx = (__bridge BitosMetalContext *)ctx_ptr;
    return [ctx.deviceName UTF8String];
}

void *bitos_metal_alloc_buffer(void *ctx_ptr, size_t bytes) {
    if (!ctx_ptr) return NULL;
    @autoreleasepool {
        BitosMetalContext *ctx = (__bridge BitosMetalContext *)ctx_ptr;
        size_t alloc_bytes = bytes > 0 ? bytes : 4;
        id<MTLBuffer> buf = [ctx.device newBufferWithLength:alloc_bytes
                                                    options:MTLResourceStorageModeShared];
        if (!buf) return NULL;
        memset([buf contents], 0, alloc_bytes);
        return (__bridge_retained void *)buf;
    }
}

void *bitos_metal_buffer_contents(void *buf_ptr) {
    if (!buf_ptr) return NULL;
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buf_ptr;
    return [buf contents];
}

void bitos_metal_release_buffer(void *buf_ptr) {
    if (!buf_ptr) return;
    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge_transfer id<MTLBuffer>)buf_ptr;
        (void)buf;
    }
}

int bitos_metal_matmul_f32(
    void *ctx_ptr,
    void *lhs_ptr,
    void *rhs_ptr,
    void *out_ptr,
    uint32_t batch,
    uint32_t m,
    uint32_t k,
    uint32_t n
) {
    if (!ctx_ptr || !lhs_ptr || !rhs_ptr || !out_ptr) return -1;
    @autoreleasepool {
        BitosMetalContext *ctx = (__bridge BitosMetalContext *)ctx_ptr;
        id<MTLBuffer> lhs = (__bridge id<MTLBuffer>)lhs_ptr;
        id<MTLBuffer> rhs = (__bridge id<MTLBuffer>)rhs_ptr;
        id<MTLBuffer> out = (__bridge id<MTLBuffer>)out_ptr;

        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:ctx.matmulPso];
        [enc setBuffer:lhs offset:0 atIndex:0];
        [enc setBuffer:rhs offset:0 atIndex:1];
        [enc setBuffer:out offset:0 atIndex:2];
        BitosMatMulParams params = { batch, m, k, n };
        [enc setBytes:&params length:sizeof(params) atIndex:3];

        MTLSize tg = MTLSizeMake(16, 16, 1);
        MTLSize groups = MTLSizeMake((n + 15) / 16, (m + 15) / 16, batch);
        [enc dispatchThreadgroups:groups threadsPerThreadgroup:tg];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        return cmd.error ? -2 : 0;
    }
}

int bitos_metal_softmax_f32(
    void *ctx_ptr,
    void *in_ptr,
    void *out_ptr,
    uint32_t rows,
    uint32_t cols
) {
    if (!ctx_ptr || !in_ptr || !out_ptr) return -1;
    @autoreleasepool {
        BitosMetalContext *ctx = (__bridge BitosMetalContext *)ctx_ptr;
        id<MTLBuffer> inp = (__bridge id<MTLBuffer>)in_ptr;
        id<MTLBuffer> out = (__bridge id<MTLBuffer>)out_ptr;

        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:ctx.softmaxPso];
        [enc setBuffer:inp offset:0 atIndex:0];
        [enc setBuffer:out offset:0 atIndex:1];
        BitosRowParams params = { rows, cols, 0.0f };
        [enc setBytes:&params length:sizeof(params) atIndex:2];

        MTLSize tg = MTLSizeMake(256, 1, 1);
        MTLSize groups = MTLSizeMake(rows, 1, 1);
        [enc dispatchThreadgroups:groups threadsPerThreadgroup:tg];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        return cmd.error ? -2 : 0;
    }
}

int bitos_metal_rmsnorm_f32(
    void *ctx_ptr,
    void *in_ptr,
    void *w_ptr,
    void *out_ptr,
    uint32_t rows,
    uint32_t cols,
    float eps
) {
    if (!ctx_ptr || !in_ptr || !w_ptr || !out_ptr) return -1;
    @autoreleasepool {
        BitosMetalContext *ctx = (__bridge BitosMetalContext *)ctx_ptr;
        id<MTLBuffer> inp = (__bridge id<MTLBuffer>)in_ptr;
        id<MTLBuffer> w = (__bridge id<MTLBuffer>)w_ptr;
        id<MTLBuffer> out = (__bridge id<MTLBuffer>)out_ptr;

        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:ctx.rmsnormPso];
        [enc setBuffer:inp offset:0 atIndex:0];
        [enc setBuffer:w offset:0 atIndex:1];
        [enc setBuffer:out offset:0 atIndex:2];
        BitosRowParams params = { rows, cols, eps };
        [enc setBytes:&params length:sizeof(params) atIndex:3];

        MTLSize tg = MTLSizeMake(256, 1, 1);
        MTLSize groups = MTLSizeMake(rows, 1, 1);
        [enc dispatchThreadgroups:groups threadsPerThreadgroup:tg];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        return cmd.error ? -2 : 0;
    }
}

void bitos_metal_synchronize(void *ctx_ptr) {
    if (!ctx_ptr) return;
    @autoreleasepool {
        BitosMetalContext *ctx = (__bridge BitosMetalContext *)ctx_ptr;
        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        [cmd commit];
        [cmd waitUntilCompleted];
    }
}
