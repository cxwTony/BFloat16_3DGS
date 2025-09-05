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

#ifndef CUDA_RASTERIZER_FORWARD_H_INCLUDED
#define CUDA_RASTERIZER_FORWARD_H_INCLUDED

#include <cuda.h>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <cuda_bf16.h>
#include "utils.h"
#define GLM_FORCE_CUDA
#include <glm/glm.hpp>

namespace FORWARD
{
	// Perform initial steps for each Gaussian prior to rasterization.
	void preprocess(int P, int D, int M,
		const __nv_bfloat16* orig_points,
		const __nv_bfloat163* scales,
		const __nv_bfloat16 scale_modifier,
		const __nv_bfloat164* rotations,
		const __nv_bfloat16* opacities,
		const float* shs,
		bool* clamped,
		const __nv_bfloat16* cov3D_precomp,
		const __nv_bfloat16* colors_precomp,
		const __nv_bfloat16* viewmatrix,
		const __nv_bfloat16* projmatrix,
		const glm::vec3* cam_pos,
		const int W, int H,
		const __nv_bfloat16 focal_x, __nv_bfloat16 focal_y,
		const __nv_bfloat16 tan_fovx, __nv_bfloat16 tan_fovy,
		int* radii,
		float2* points_xy_image,
		float* depths,
		__nv_bfloat16* cov3Ds,
		__nv_bfloat16* colors,
		__nv_bfloat164* conic_opacity,
		const dim3 grid,
		uint32_t* tiles_touched,
		bool prefiltered);

	// Main rasterization method.
	void render(
		const dim3 grid, dim3 block,
		const uint2* ranges,
		const uint32_t* point_list,
		int W, int H,
		const float2* points_xy_image,
		const __nv_bfloat16* features,
		const __nv_bfloat164* conic_opacity,
		__nv_bfloat16* final_T,
		uint32_t* n_contrib,
		const __nv_bfloat16* bg_color,
		float* out_color,
		const float* depth,
	    float* out_depth);
}


#endif