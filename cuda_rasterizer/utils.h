//
// Created by cTony on 2025/7/25.
//
#pragma once

#include <cuda_bf16.h>
#include <glm/glm.hpp>

#define BF_0 __float2bfloat16(0.0f)
#define BF_1 __float2bfloat16(1.0f)
#define BF_2 __float2bfloat16(2.0f)
#define BF_3 __float2bfloat16(3.0f)
#define BF_0P5 __float2bfloat16(0.5f)
#define BF_S0P5 __float2bfloat16(-0.5f)
#define BF_0P99 __float2bfloat16(0.99f)
#define BF_1D255 __float2bfloat16(1.0f / 255.0f)
#define BF_1P3 __float2bfloat16(1.3f)
#define BF_0P3 __float2bfloat16(0.3f)
#define BF_S0 __float2bfloat16(0.0000001f)
#define BF_0P2 __float2bfloat16(0.2f)
#define BF_0P1 __float2bfloat16(0.1f)

typedef struct nvbfloat163 {
    __nv_bfloat16 x;
    __nv_bfloat16 y;
    __nv_bfloat16 z;
} __nv_bfloat163;

typedef struct nvbfloat164 {
    __nv_bfloat16 x;
    __nv_bfloat16 y;
    __nv_bfloat16 z;
    __nv_bfloat16 w;
} __nv_bfloat164;

__device__ __forceinline__ void mat3x3_mul_bf16(
    const __nv_bfloat16 A[][3],
    const __nv_bfloat16 B[][3],
    __nv_bfloat16 C[][3])
{
    C[0][0] = __hfma(A[0][0], B[0][0], __hfma(A[0][1], B[1][0], __hmul(A[0][2], B[2][0])));
    C[0][1] = __hfma(A[0][0], B[0][1], __hfma(A[0][1], B[1][1], __hmul(A[0][2], B[2][1])));
    C[0][2] = __hfma(A[0][0], B[0][2], __hfma(A[0][1], B[1][2], __hmul(A[0][2], B[2][2])));

    C[1][0] = __hfma(A[1][0], B[0][0], __hfma(A[1][1], B[1][0], __hmul(A[1][2], B[2][0])));
    C[1][1] = __hfma(A[1][0], B[0][1], __hfma(A[1][1], B[1][1], __hmul(A[1][2], B[2][1])));
    C[1][2] = __hfma(A[1][0], B[0][2], __hfma(A[1][1], B[1][2], __hmul(A[1][2], B[2][2])));

    C[2][0] = __hfma(A[2][0], B[0][0], __hfma(A[2][1], B[1][0], __hmul(A[2][2], B[2][0])));
    C[2][1] = __hfma(A[2][0], B[0][1], __hfma(A[2][1], B[1][1], __hmul(A[2][2], B[2][1])));
    C[2][2] = __hfma(A[2][0], B[0][2], __hfma(A[2][1], B[1][2], __hmul(A[2][2], B[2][2])));
}

__device__ __forceinline__ void mat3x3_mul_AT_B_bf16(
    const __nv_bfloat16 A[][3],
    const __nv_bfloat16 B[][3],
    __nv_bfloat16 C[][3])
{
    C[0][0] = __hfma(A[0][0], B[0][0], __hfma(A[1][0], B[1][0], __hmul(A[2][0], B[2][0])));
    C[0][1] = __hfma(A[0][0], B[0][1], __hfma(A[1][0], B[1][1], __hmul(A[2][0], B[2][1])));
    C[0][2] = __hfma(A[0][0], B[0][2], __hfma(A[1][0], B[1][2], __hmul(A[2][0], B[2][2])));

    C[1][0] = __hfma(A[0][1], B[0][0], __hfma(A[1][1], B[1][0], __hmul(A[2][1], B[2][0])));
    C[1][1] = __hfma(A[0][1], B[0][1], __hfma(A[1][1], B[1][1], __hmul(A[2][1], B[2][1])));
    C[1][2] = __hfma(A[0][1], B[0][2], __hfma(A[1][1], B[1][2], __hmul(A[2][1], B[2][2])));

    C[2][0] = __hfma(A[0][2], B[0][0], __hfma(A[1][2], B[1][0], __hmul(A[2][2], B[2][0])));
    C[2][1] = __hfma(A[0][2], B[0][1], __hfma(A[1][2], B[1][1], __hmul(A[2][2], B[2][1])));
    C[2][2] = __hfma(A[0][2], B[0][2], __hfma(A[1][2], B[1][2], __hmul(A[2][2], B[2][2])));
}

__device__ __forceinline__ void mat3x3_mul_A_BT_bf16(
    const __nv_bfloat16 A[][3],
    const __nv_bfloat16 B[][3],
    __nv_bfloat16 C[][3])
{
    C[0][0] = __hfma(A[0][0], B[0][0], __hfma(A[0][1], B[0][1], __hmul(A[0][2], B[0][2])));
    C[0][1] = __hfma(A[0][0], B[1][0], __hfma(A[0][1], B[1][1], __hmul(A[0][2], B[1][2])));
    C[0][2] = __hfma(A[0][0], B[2][0], __hfma(A[0][1], B[2][1], __hmul(A[0][2], B[2][2])));

    C[1][0] = __hfma(A[1][0], B[0][0], __hfma(A[1][1], B[0][1], __hmul(A[1][2], B[0][2])));
    C[1][1] = __hfma(A[1][0], B[1][0], __hfma(A[1][1], B[1][1], __hmul(A[1][2], B[1][2])));
    C[1][2] = __hfma(A[1][0], B[2][0], __hfma(A[1][1], B[2][1], __hmul(A[1][2], B[2][2])));

    C[2][0] = __hfma(A[2][0], B[0][0], __hfma(A[2][1], B[0][1], __hmul(A[2][2], B[0][2])));
    C[2][1] = __hfma(A[2][0], B[1][0], __hfma(A[2][1], B[1][1], __hmul(A[2][2], B[1][2])));
    C[2][2] = __hfma(A[2][0], B[2][0], __hfma(A[2][1], B[2][1], __hmul(A[2][2], B[2][2])));
}

__device__ __forceinline__ void mat3x3_transpose_bf16(
    const __nv_bfloat16 A[][3],
    __nv_bfloat16 B[][3])
{
    B[0][0] = A[0][0];
    B[0][1] = A[1][0];
    B[0][2] = A[2][0];

    B[1][0] = A[0][1];
    B[1][1] = A[1][1];
    B[1][2] = A[2][1];

    B[2][0] = A[0][2];
    B[2][1] = A[1][2];
    B[2][2] = A[2][2];
}

__device__ __forceinline__ void mat3x3_transpose_temp(
    const __nv_bfloat16 A[][3],
    glm::mat3& B)
{
    B[0][0] = __bfloat162float(A[0][0]);
    B[0][1] = __bfloat162float(A[1][0]);
    B[0][2] = __bfloat162float(A[2][0]);

    B[1][0] = __bfloat162float(A[0][1]);
    B[1][1] = __bfloat162float(A[1][1]);
    B[1][2] = __bfloat162float(A[2][1]);

    B[2][0] = __bfloat162float(A[0][2]);
    B[2][1] = __bfloat162float(A[1][2]);
    B[2][2] = __bfloat162float(A[2][2]);
}

__device__ __forceinline__ __nv_bfloat16 vec3_dot_bf16(
    const __nv_bfloat16 A[],
    const __nv_bfloat16 B[]
    )
{
    __nv_bfloat16 C;
    C = __hfma(A[0], B[0], __hfma(A[1], B[1], __hmul(A[2], B[2])));
    return C;
}

__device__ __forceinline__ void vec3_mul_bf16(
    __nv_bfloat16 A[],
    const __nv_bfloat16 B
    )
{
    A[0] = __hmul(A[0], B);
    A[1] = __hmul(A[1], B);
    A[2] = __hmul(A[2], B);
}
