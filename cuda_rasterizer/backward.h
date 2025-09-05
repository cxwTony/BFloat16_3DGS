/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

#ifndef CUDA_RASTERIZER_BACKWARD_H_INCLUDED
#define CUDA_RASTERIZER_BACKWARD_H_INCLUDED

#include <cuda.h>
#include <cuda_bf16.h>
#include "utils.h"
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#define GLM_FORCE_CUDA
#include <glm/glm.hpp>
#include <cuda_fp16.h>

namespace BACKWARD
{
	void render(
		const dim3 grid, dim3 block,
		const uint2* ranges,
		const uint32_t* point_list,
		int W, int H,
		const __nv_bfloat16* bg_color,
		const float2* means2D,
		const __nv_bfloat164* conic_opacity,
		const __nv_bfloat16* colors,
		const __nv_bfloat16* final_Ts,
		const uint32_t* n_contrib,
		const float* dL_dpixels,
		float3* dL_dmean2D,
		float4* dL_dconic2D,
		float* dL_dopacity,
		float* dL_dcolors);

	void preprocess(
		int P, int D, int M,
		const __nv_bfloat163* means,
		const int* radii,
		const float* shs,
		const bool* clamped,
		const __nv_bfloat163* scales,
		const __nv_bfloat164* rotations,
		const __nv_bfloat16 scale_modifier,
		const __nv_bfloat16* cov3Ds,
		const __nv_bfloat16* view,
		const __nv_bfloat16* proj,
		const __nv_bfloat16 focal_x, __nv_bfloat16 focal_y,
		const __nv_bfloat16 tan_fovx, __nv_bfloat16 tan_fovy,
		const glm::vec3* campos,
		const float3* dL_dmean2D,
		const float* dL_dconics,
		glm::vec3* dL_dmeans,
		float* dL_dcolor,
		float* dL_dcov3D,
		float* dL_dsh,
		glm::vec3* dL_dscale,
		glm::vec4* dL_drot);
}

#endif