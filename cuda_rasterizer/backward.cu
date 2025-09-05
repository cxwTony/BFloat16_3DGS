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

#include "utils.h"
#include "backward.h"
#include "auxiliary.h"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuda_bf16.h>
#include <vector>
namespace cg = cooperative_groups;

// // Backward pass for conversion of spherical harmonics to RGB for
// // each Gaussian.
// __device__ void computeColorFromSH(int idx, int deg, int max_coeffs, const __half3* means, glm::vec3 campos, const float* shs, const bool* clamped, const glm::vec3* dL_dcolor, glm::vec3* dL_dmeans, glm::vec3* dL_dshs)
// {
// 	// Compute intermediate values, as it is done during forward
// 	__half3 pos = means[idx];
// 	__half3 dir_orig = {__hsub(pos.x,__float2half(campos.x)), __hsub(pos.y,__float2half(campos.y)), __hsub(pos.z,__float2half(campos.z))};
// 	__half length = hsqrt(__hfma(pos.x,pos.x,__hfma(pos.y,pos.y,__hmul(pos.z,pos.z))));
// 	__half3 dir = {__hdiv(dir_orig.x,length), __hdiv(dir_orig.y,length), __hdiv(dir_orig.z,length)};
//
// 	glm::vec3* sh = ((glm::vec3*)shs) + idx * max_coeffs;
//
// 	// Use PyTorch rule for clamping: if clamping was applied,
// 	// gradient becomes 0.
// 	glm::vec3 dL_dRGB = dL_dcolor[idx];
// 	dL_dRGB.x *= clamped[3 * idx + 0] ? 0 : 1;
// 	dL_dRGB.y *= clamped[3 * idx + 1] ? 0 : 1;
// 	dL_dRGB.z *= clamped[3 * idx + 2] ? 0 : 1;
//
// 	glm::vec3 dRGBdx(0, 0, 0);
// 	glm::vec3 dRGBdy(0, 0, 0);
// 	glm::vec3 dRGBdz(0, 0, 0);
// 	float x = __half2float(dir.x);
// 	float y = __half2float(dir.y);
// 	float z = __half2float(dir.z);
//
// 	// Target location for this Gaussian to write SH gradients to
// 	glm::vec3* dL_dsh = dL_dshs + idx * max_coeffs;
//
// 	// No tricks here, just high school-level calculus.
// 	float dRGBdsh0 = SH_C0;
// 	dL_dsh[0] = dRGBdsh0 * dL_dRGB;
// 	if (deg > 0)
// 	{
// 		float dRGBdsh1 = -SH_C1 * y;
// 		float dRGBdsh2 = SH_C1 * z;
// 		float dRGBdsh3 = -SH_C1 * x;
// 		dL_dsh[1] = dRGBdsh1 * dL_dRGB;
// 		dL_dsh[2] = dRGBdsh2 * dL_dRGB;
// 		dL_dsh[3] = dRGBdsh3 * dL_dRGB;
//
// 		dRGBdx = -SH_C1 * sh[3];
// 		dRGBdy = -SH_C1 * sh[1];
// 		dRGBdz = SH_C1 * sh[2];
//
// 		if (deg > 1)
// 		{
// 			float xx = x * x, yy = y * y, zz = z * z;
// 			float xy = x * y, yz = y * z, xz = x * z;
//
// 			float dRGBdsh4 = SH_C2[0] * xy;
// 			float dRGBdsh5 = SH_C2[1] * yz;
// 			float dRGBdsh6 = SH_C2[2] * (2.f * zz - xx - yy);
// 			float dRGBdsh7 = SH_C2[3] * xz;
// 			float dRGBdsh8 = SH_C2[4] * (xx - yy);
// 			dL_dsh[4] = dRGBdsh4 * dL_dRGB;
// 			dL_dsh[5] = dRGBdsh5 * dL_dRGB;
// 			dL_dsh[6] = dRGBdsh6 * dL_dRGB;
// 			dL_dsh[7] = dRGBdsh7 * dL_dRGB;
// 			dL_dsh[8] = dRGBdsh8 * dL_dRGB;
//
// 			dRGBdx += SH_C2[0] * y * sh[4] + SH_C2[2] * 2.f * -x * sh[6] + SH_C2[3] * z * sh[7] + SH_C2[4] * 2.f * x * sh[8];
// 			dRGBdy += SH_C2[0] * x * sh[4] + SH_C2[1] * z * sh[5] + SH_C2[2] * 2.f * -y * sh[6] + SH_C2[4] * 2.f * -y * sh[8];
// 			dRGBdz += SH_C2[1] * y * sh[5] + SH_C2[2] * 2.f * 2.f * z * sh[6] + SH_C2[3] * x * sh[7];
//
// 			if (deg > 2)
// 			{
// 				float dRGBdsh9 = SH_C3[0] * y * (3.f * xx - yy);
// 				float dRGBdsh10 = SH_C3[1] * xy * z;
// 				float dRGBdsh11 = SH_C3[2] * y * (4.f * zz - xx - yy);
// 				float dRGBdsh12 = SH_C3[3] * z * (2.f * zz - 3.f * xx - 3.f * yy);
// 				float dRGBdsh13 = SH_C3[4] * x * (4.f * zz - xx - yy);
// 				float dRGBdsh14 = SH_C3[5] * z * (xx - yy);
// 				float dRGBdsh15 = SH_C3[6] * x * (xx - 3.f * yy);
// 				dL_dsh[9] = dRGBdsh9 * dL_dRGB;
// 				dL_dsh[10] = dRGBdsh10 * dL_dRGB;
// 				dL_dsh[11] = dRGBdsh11 * dL_dRGB;
// 				dL_dsh[12] = dRGBdsh12 * dL_dRGB;
// 				dL_dsh[13] = dRGBdsh13 * dL_dRGB;
// 				dL_dsh[14] = dRGBdsh14 * dL_dRGB;
// 				dL_dsh[15] = dRGBdsh15 * dL_dRGB;
//
// 				dRGBdx += (
// 					SH_C3[0] * sh[9] * 3.f * 2.f * xy +
// 					SH_C3[1] * sh[10] * yz +
// 					SH_C3[2] * sh[11] * -2.f * xy +
// 					SH_C3[3] * sh[12] * -3.f * 2.f * xz +
// 					SH_C3[4] * sh[13] * (-3.f * xx + 4.f * zz - yy) +
// 					SH_C3[5] * sh[14] * 2.f * xz +
// 					SH_C3[6] * sh[15] * 3.f * (xx - yy));
//
// 				dRGBdy += (
// 					SH_C3[0] * sh[9] * 3.f * (xx - yy) +
// 					SH_C3[1] * sh[10] * xz +
// 					SH_C3[2] * sh[11] * (-3.f * yy + 4.f * zz - xx) +
// 					SH_C3[3] * sh[12] * -3.f * 2.f * yz +
// 					SH_C3[4] * sh[13] * -2.f * xy +
// 					SH_C3[5] * sh[14] * -2.f * yz +
// 					SH_C3[6] * sh[15] * -3.f * 2.f * xy);
//
// 				dRGBdz += (
// 					SH_C3[1] * sh[10] * xy +
// 					SH_C3[2] * sh[11] * 4.f * 2.f * yz +
// 					SH_C3[3] * sh[12] * 3.f * (2.f * zz - xx - yy) +
// 					SH_C3[4] * sh[13] * 4.f * 2.f * xz +
// 					SH_C3[5] * sh[14] * (xx - yy));
// 			}
// 		}
// 	}
//
// 	// The view direction is an input to the computation. View direction
// 	// is influenced by the Gaussian's mean, so SHs gradients
// 	// must propagate back into 3D position.
// 	glm::vec3 dL_ddir(glm::dot(dRGBdx, dL_dRGB), glm::dot(dRGBdy, dL_dRGB), glm::dot(dRGBdz, dL_dRGB));
//
// 	// Account for normalization of direction
// 	float3 dL_dmean = dnormvdv(float3{ __half2float(dir_orig.x), __half2float(dir_orig.y), __half2float(dir_orig.z) }, float3{ dL_ddir.x, dL_ddir.y, dL_ddir.z });
//
// 	// Gradients of loss w.r.t. Gaussian means, but only the portion
// 	// that is caused because the mean affects the view-dependent color.
// 	// Additional mean gradient is accumulated in below methods.
// 	dL_dmeans[idx] += glm::vec3(dL_dmean.x, dL_dmean.y, dL_dmean.z);
// }


// Backward version of INVERSE 2D covariance matrix computation
// (due to length launched as separate kernel before other
// backward steps contained in preprocess)
__global__ void computeCov2DCUDA(int P,
	const __nv_bfloat163* means,
	const int* radii,
	const __nv_bfloat16* cov3Ds,
	const __nv_bfloat16 h_x, __nv_bfloat16 h_y,
	const __nv_bfloat16 tan_fovx, __nv_bfloat16 tan_fovy,
	const __nv_bfloat16* view_matrix,
	const float* dL_dconics,
	float3* dL_dmeans,
	float* dL_dcov)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P || !(radii[idx] > 0))
		return;

	// Reading location of 3D covariance for this Gaussian
	const __nv_bfloat16* cov3D = cov3Ds + 6 * idx;

	// Fetch gradients, recompute 2D covariance and relevant
	// intermediate forward results needed in the backward.
	__nv_bfloat163 mean = means[idx];
	__nv_bfloat163 dL_dconic = { __float2bfloat16(dL_dconics[4 * idx]), __float2bfloat16(dL_dconics[4 * idx + 1]), __float2bfloat16(dL_dconics[4 * idx + 3]) };
	__nv_bfloat163 t = transformPoint4x3_bf16(mean, view_matrix);

	const __nv_bfloat16 limx = __hmul(BF_1P3,tan_fovx);
	const __nv_bfloat16 limy = __hmul(BF_1P3,tan_fovy);
	const __nv_bfloat16 txtz = __hdiv(t.x,t.z);
	const __nv_bfloat16 tytz = __hdiv(t.y,t.z);
	t.x = __hmul(__hmin(limx, __hmax(__hneg(limx), txtz)),t.z);
	t.y = __hmul(__hmin(limy, __hmax(__hneg(limy), txtz)),t.z);

	const __nv_bfloat16 x_grad_mul = __hlt(txtz,__hneg(limx)) || __hgt(txtz,limx) ? BF_0 : BF_1;
	const __nv_bfloat16 y_grad_mul = __hlt(tytz,__hneg(limy)) || __hgt(tytz,limy) ? BF_0 : BF_1;

	__nv_bfloat16 J[3][3] = {
		{__hdiv(h_x,t.z), BF_0, __hneg(__hdiv(__hmul(h_x,t.x),__hmul(t.z,t.z)))},
		{BF_0, __hdiv(h_y,t.z), __hneg(__hdiv(__hmul(h_y,t.y),__hmul(t.z,t.z)))},
		{BF_0, BF_0, BF_0}
	};

	__nv_bfloat16 W[3][3] = {
		{view_matrix[0], view_matrix[4], view_matrix[8]},
		{view_matrix[1], view_matrix[5], view_matrix[9]},
		{view_matrix[2], view_matrix[6], view_matrix[10]}
	};

	__nv_bfloat16 T[3][3];
	mat3x3_mul_bf16(J, W, T);

	__nv_bfloat16 Vrk[3][3] = {
		{cov3D[0], cov3D[1], cov3D[2]},
		{cov3D[1], cov3D[3], cov3D[4]},
		{cov3D[2], cov3D[4], cov3D[5]}
	};

	__nv_bfloat16 cov2D[3][3];
	__nv_bfloat16 Temp[3][3];
	mat3x3_mul_A_BT_bf16(T, Vrk, Temp);
	mat3x3_mul_A_BT_bf16(Temp, T, cov2D);

	// Use helper variables for 2D covariance entries. More compact.
	__nv_bfloat16 a = __hadd(cov2D[0][0],BF_0P3);
	__nv_bfloat16 b = cov2D[0][1];
	__nv_bfloat16 c = __hadd(cov2D[1][1],BF_0P3);

	__nv_bfloat16 denom = __hsub(__hmul(a,c),__hmul(b,b));
	__nv_bfloat16 dL_da = BF_0, dL_db = BF_0, dL_dc = BF_0;
	__nv_bfloat16 denom2inv = __hdiv(BF_1,__hadd(__hmul(denom,denom),BF_S0));

	if (__hneu(denom2inv, BF_0))
	{
		// Gradients of loss w.r.t. entries of 2D covariance matrix,
		// given gradients of loss w.r.t. conic matrix (inverse covariance matrix).
		// e.g., dL / da = dL / d_conic_a * d_conic_a / d_a
		dL_da = __hmul(denom2inv,__hadd(__hadd(__hneg(__hmul(__hmul(c,c),dL_dconic.x)),__hmul(BF_2,__hmul(__hmul(b,c),dL_dconic.y))),__hmul(__hsub(denom,__hmul(a,c)),dL_dconic.z)));
		dL_dc = __hmul(denom2inv,__hadd(__hadd(__hneg(__hmul(__hmul(a,a),dL_dconic.z)),__hmul(BF_2,__hmul(__hmul(a,b),dL_dconic.y))),__hmul(__hsub(denom,__hmul(a,c)),dL_dconic.x)));
		dL_db = __hmul(denom2inv,__hmul(BF_2,__hadd(__hsub(__hmul(__hmul(b,c),dL_dconic.x),__hmul(__hadd(denom,__hmul(BF_2,__hmul(b,b))),dL_dconic.y)),__hmul(__hmul(a,b),dL_dconic.z))));

		// Gradients of loss L w.r.t. each 3D covariance matrix (Vrk) entry,
		// given gradients w.r.t. 2D covariance matrix (diagonal).
		// cov2D = transpose(T) * transpose(Vrk) * T;
		dL_dcov[6 * idx + 0] = __bfloat162float(__hadd(__hadd(__hmul(__hmul(dL_da,T[0][0]),T[0][0]),__hmul(__hmul(dL_db,T[1][0]),T[0][0])),__hmul(__hmul(dL_dc,T[1][0]),T[1][0])));
		dL_dcov[6 * idx + 3] = __bfloat162float(__hadd(__hadd(__hmul(__hmul(dL_da,T[0][1]),T[0][1]),__hmul(__hmul(dL_db,T[1][1]),T[0][1])),__hmul(__hmul(dL_dc,T[1][1]),T[1][1])));
		dL_dcov[6 * idx + 5] = __bfloat162float(__hadd(__hadd(__hmul(__hmul(dL_da,T[0][2]),T[0][2]),__hmul(__hmul(dL_db,T[1][2]),T[0][2])),__hmul(__hmul(dL_dc,T[1][2]),T[1][2])));

		// Gradients of loss L w.r.t. each 3D covariance matrix (Vrk) entry,
		// given gradients w.r.t. 2D covariance matrix (off-diagonal).
		// Off-diagonal elements appear twice --> double the gradient.
		// cov2D = transpose(T) * transpose(Vrk) * T;
		dL_dcov[6 * idx + 1] = __bfloat162float(__hadd(__hmul(BF_2,__hadd(__hmul(__hmul(T[0][0],dL_da),T[0][1]),__hmul(__hmul(T[1][0],dL_dc),T[1][1]))),__hadd(__hmul(__hmul(T[0][0],dL_db),T[1][1]),__hmul(__hmul(T[0][1],dL_db),T[1][0]))));
		dL_dcov[6 * idx + 2] = __bfloat162float(__hadd(__hmul(BF_2,__hadd(__hmul(__hmul(T[0][0],dL_da),T[0][2]),__hmul(__hmul(T[1][0],dL_dc),T[1][2]))),__hadd(__hmul(__hmul(T[0][0],dL_db),T[1][2]),__hmul(__hmul(T[0][2],dL_db),T[1][0]))));
		dL_dcov[6 * idx + 4] = __bfloat162float(__hadd(__hmul(BF_2,__hadd(__hmul(__hmul(T[0][2],dL_da),T[0][1]),__hmul(__hmul(T[1][1],dL_dc),T[1][2]))),__hadd(__hmul(__hmul(T[0][1],dL_db),T[1][2]),__hmul(__hmul(T[0][2],dL_db),T[1][1]))));
	}
	else
	{
		for (int i = 0; i < 6; i++)
			dL_dcov[6 * idx + i] = 0;
	}

	// Gradients of loss w.r.t. upper 2x3 portion of intermediate matrix T
	// cov2D = transpose(T) * transpose(Vrk) * T;
	__nv_bfloat16 dL_dT00 = __hadd(__hmul(BF_2,__hmul(__hfma(T[0][0],Vrk[0][0],__hfma(T[0][1],Vrk[0][1],__hmul(T[0][2],Vrk[0][2]))),dL_da)),__hmul(__hfma(T[1][0],Vrk[0][0],__hfma(T[1][1],Vrk[0][1],__hmul(T[1][2],Vrk[0][2]))),dL_db));
	__nv_bfloat16 dL_dT01 = __hadd(__hmul(BF_2,__hmul(__hfma(T[0][0],Vrk[1][0],__hfma(T[0][1],Vrk[1][1],__hmul(T[0][2],Vrk[1][2]))),dL_da)),__hmul(__hfma(T[1][0],Vrk[1][0],__hfma(T[1][1],Vrk[1][1],__hmul(T[1][2],Vrk[1][2]))),dL_db));
	__nv_bfloat16 dL_dT02 = __hadd(__hmul(BF_2,__hmul(__hfma(T[0][0],Vrk[2][0],__hfma(T[0][1],Vrk[2][1],__hmul(T[0][2],Vrk[2][2]))),dL_da)),__hmul(__hfma(T[1][0],Vrk[2][0],__hfma(T[1][1],Vrk[2][1],__hmul(T[1][2],Vrk[2][2]))),dL_db));
	__nv_bfloat16 dL_dT10 = __hadd(__hmul(BF_2,__hmul(__hfma(T[1][0],Vrk[0][0],__hfma(T[1][1],Vrk[0][1],__hmul(T[1][2],Vrk[0][2]))),dL_dc)),__hmul(__hfma(T[0][0],Vrk[0][0],__hfma(T[0][1],Vrk[0][1],__hmul(T[0][2],Vrk[0][2]))),dL_db));
	__nv_bfloat16 dL_dT11 = __hadd(__hmul(BF_2,__hmul(__hfma(T[1][0],Vrk[1][0],__hfma(T[1][1],Vrk[1][1],__hmul(T[1][2],Vrk[1][2]))),dL_dc)),__hmul(__hfma(T[0][0],Vrk[1][0],__hfma(T[0][1],Vrk[1][1],__hmul(T[0][2],Vrk[1][2]))),dL_db));
	__nv_bfloat16 dL_dT12 = __hadd(__hmul(BF_2,__hmul(__hfma(T[1][0],Vrk[2][0],__hfma(T[1][1],Vrk[2][1],__hmul(T[1][2],Vrk[2][2]))),dL_dc)),__hmul(__hfma(T[0][0],Vrk[2][0],__hfma(T[0][1],Vrk[2][1],__hmul(T[0][2],Vrk[2][2]))),dL_db));

	// Gradients of loss w.r.t. upper 3x2 non-zero entries of Jacobian matrix
	// T = W * J
	__nv_bfloat16 dL_dJ00 = __hfma(W[0][0],dL_dT00,__hfma(W[0][1],dL_dT01,__hmul(W[0][2],dL_dT02)));
	__nv_bfloat16 dL_dJ02 = __hfma(W[2][0],dL_dT00,__hfma(W[2][1],dL_dT01,__hmul(W[2][2],dL_dT02)));
	__nv_bfloat16 dL_dJ11 = __hfma(W[1][0],dL_dT10,__hfma(W[1][1],dL_dT11,__hmul(W[1][2],dL_dT12)));
	__nv_bfloat16 dL_dJ12 = __hfma(W[2][0],dL_dT10,__hfma(W[2][1],dL_dT11,__hmul(W[2][2],dL_dT12)));

	__nv_bfloat16 tz = __hdiv(BF_1,t.z);
	__nv_bfloat16 tz2 = __hmul(tz,tz);
	__nv_bfloat16 tz3 = __hmul(tz2,tz);

	__nv_bfloat16 dL_dtx = __hmul(__hmul(x_grad_mul,__hneg(h_x)),__hmul(tz2,dL_dJ02));
	__nv_bfloat16 dL_dty = __hmul(__hmul(y_grad_mul,__hneg(h_y)),__hmul(tz2,dL_dJ12));
	__nv_bfloat16 dL_dtz = __hadd(__hadd(__hneg(__hmul(__hmul(h_x,tz2),dL_dJ00)),__hneg(__hmul(__hmul(h_y,tz2),dL_dJ11))),__hadd(__hmul(__hmul(__hmul(BF_2,__hmul(h_x,t.x)),tz3),dL_dJ02),__hmul(__hmul(__hmul(BF_2,__hmul(h_y,t.y)),tz3),dL_dJ12)));

	__nv_bfloat163 dL_dmean = transformVec4x3Transpose_bf16({ dL_dtx, dL_dty, dL_dtz }, view_matrix);

	dL_dmeans[idx] = {__bfloat162float(dL_dmean.x), __bfloat162float(dL_dmean.y), __bfloat162float(dL_dmean.z)};
}


// Backward pass for the conversion of scale and rotation to a
// 3D covariance matrix for each Gaussian.
__device__ void computeCov3D(
	int idx,
	const __nv_bfloat163 scale,
	__nv_bfloat16 mod,
	const __nv_bfloat164 rot,
	const float* dL_dcov3Ds,
	glm::vec3* dL_dscales,
	glm::vec4* dL_drots)
{
	// Recompute (intermediate) results for the 3D covariance computation.
	__nv_bfloat164 q = rot; // / glm::length(rot);
	__nv_bfloat16 r = q.x;
	__nv_bfloat16 x = q.y;
	__nv_bfloat16 y = q.z;
	__nv_bfloat16 z = q.w;

	__nv_bfloat16 R[3][3] = {
		{
			__hsub(BF_1,__hmul(BF_2,__hadd(__hmul(y,y),__hmul(z,z)))),
			__hmul(BF_2,__hsub(__hmul(x,y),__hmul(r,z))),
			__hmul(BF_2,__hadd(__hmul(x,z),__hmul(r,y)))
		},
		{
			__hmul(BF_2,__hadd(__hmul(x,y),__hmul(r,z))),
			__hsub(BF_1,__hmul(BF_2,__hadd(__hmul(x,x),__hmul(z,z)))),
			__hmul(BF_2,__hsub(__hmul(y,z),__hmul(r,x)))
		},
		{
			__hmul(BF_2,__hsub(__hmul(x,z),__hmul(r,y))),
			__hmul(BF_2,__hadd(__hmul(y,z),__hmul(r,x))),
			__hsub(BF_1,__hmul(BF_2,__hadd(__hmul(x,x),__hmul(y,y))))
		}
	};

	__nv_bfloat16 S[3][3] = {BF_1, BF_1, BF_1, BF_1, BF_1, BF_1, BF_1, BF_1, BF_1};

	__nv_bfloat163 s = {__hmul(mod,scale.x), __hmul(mod,scale.y), __hmul(mod,scale.z) };
	S[0][0] = s.x;
	S[1][1] = s.y;
	S[2][2] = s.z;

	__nv_bfloat16 M[3][3];
	mat3x3_mul_bf16(R, S, M);

	__nv_bfloat16 dL_dcov3D[6];
	for (int i = 0; i < 6; i++) {
		dL_dcov3D[i] = __float2bfloat16(dL_dcov3Ds[6 * idx + i]);
	}

	// Convert per-element covariance loss gradients to matrix form
	__nv_bfloat16 dL_dSigma[3][3] = {
		{dL_dcov3D[0], __hmul(BF_0P5,dL_dcov3D[1]), __hmul(BF_0P5,dL_dcov3D[2])},
		{__hmul(BF_0P5,dL_dcov3D[1]), dL_dcov3D[3], __hmul(BF_0P5,dL_dcov3D[4])},
		{__hmul(BF_0P5,dL_dcov3D[2]), __hmul(BF_0P5,dL_dcov3D[4]), dL_dcov3D[5]},
	};

	// Compute loss gradient w.r.t. matrix M
	// dSigma_dM = 2 * M
	for (int i = 0; i < 3; i++) {
		for (int j = 0; j < 3; j++) {
			M[i][j] = __hmul(BF_2,M[i][j]);
		}
	}
	__nv_bfloat16 dL_dM[3][3];
	mat3x3_mul_bf16(dL_dSigma, M, dL_dM);

	__nv_bfloat16 Rt[3][3];
	mat3x3_transpose_bf16(R, Rt);
	__nv_bfloat16 dL_dMt[3][3];
	mat3x3_transpose_bf16(dL_dM, dL_dMt);

	// Gradients of loss w.r.t. scale
	glm::vec3* dL_dscale = dL_dscales + idx;
	dL_dscale->x = __bfloat162float(vec3_dot_bf16(Rt[0],dL_dMt[0]));
	dL_dscale->y = __bfloat162float(vec3_dot_bf16(Rt[1],dL_dMt[1]));
	dL_dscale->z = __bfloat162float(vec3_dot_bf16(Rt[2],dL_dMt[2]));

	vec3_mul_bf16(dL_dMt[0], s.x);
	vec3_mul_bf16(dL_dMt[1], s.y);
	vec3_mul_bf16(dL_dMt[2], s.z);

	// Gradients of loss w.r.t. normalized quaternion
	__nv_bfloat164 dL_dq;
	// dL_dq.x = 2 * __bfloat162float(z) * (dL_dMt[0][1] - dL_dMt[1][0]) + 2 * __bfloat162float(y) * (dL_dMt[2][0] - dL_dMt[0][2]) + 2 * __bfloat162float(x) * (dL_dMt[1][2] - dL_dMt[2][1]);
	// dL_dq.y = 2 * __bfloat162float(y) * (dL_dMt[1][0] + dL_dMt[0][1]) + 2 * __bfloat162float(z) * (dL_dMt[2][0] + dL_dMt[0][2]) + 2 * __bfloat162float(r) * (dL_dMt[1][2] - dL_dMt[2][1]) - 4 * __bfloat162float(x) * (dL_dMt[2][2] + dL_dMt[1][1]);
	// dL_dq.z = 2 * __bfloat162float(x) * (dL_dMt[1][0] + dL_dMt[0][1]) + 2 * __bfloat162float(r) * (dL_dMt[2][0] - dL_dMt[0][2]) + 2 * __bfloat162float(z) * (dL_dMt[1][2] + dL_dMt[2][1]) - 4 * __bfloat162float(y) * (dL_dMt[2][2] + dL_dMt[0][0]);
	// dL_dq.w = 2 * __bfloat162float(r) * (dL_dMt[0][1] - dL_dMt[1][0]) + 2 * __bfloat162float(x) * (dL_dMt[2][0] + dL_dMt[0][2]) + 2 * __bfloat162float(y) * (dL_dMt[1][2] + dL_dMt[2][1]) - 4 * __bfloat162float(z) * (dL_dMt[1][1] + dL_dMt[0][0]);
	dL_dq.x = __hadd(__hadd(__hmul(__hmul(BF_2,z),__hsub(dL_dMt[0][1],dL_dMt[1][0])),__hmul(__hmul(BF_2,y),__hsub(dL_dMt[2][0],dL_dMt[0][2]))),__hmul(__hmul(BF_2,x),__hsub(dL_dMt[1][2],dL_dMt[2][1])));
	dL_dq.y = __hsub(__hadd(__hadd(__hmul(__hmul(BF_2,y),__hadd(dL_dMt[1][0],dL_dMt[0][1])),__hmul(__hmul(BF_2,z),__hadd(dL_dMt[2][0],dL_dMt[0][2]))),__hmul(__hmul(BF_2,r),__hsub(dL_dMt[1][2],dL_dMt[2][1]))),__hmul(__hmul(BF_2,x),__hadd(dL_dMt[2][2],dL_dMt[1][1])));
	dL_dq.z = __hsub(__hadd(__hadd(__hmul(__hmul(BF_2,x),__hadd(dL_dMt[1][0],dL_dMt[0][1])),__hmul(__hmul(BF_2,r),__hsub(dL_dMt[2][0],dL_dMt[0][2]))),__hmul(__hmul(BF_2,z),__hadd(dL_dMt[1][2],dL_dMt[2][1]))),__hmul(__hmul(BF_2,y),__hadd(dL_dMt[2][2],dL_dMt[0][0])));
	dL_dq.w = __hsub(__hadd(__hadd(__hmul(__hmul(BF_2,r),__hsub(dL_dMt[0][1],dL_dMt[1][0])),__hmul(__hmul(BF_2,x),__hadd(dL_dMt[2][0],dL_dMt[0][2]))),__hmul(__hmul(BF_2,y),__hadd(dL_dMt[1][2],dL_dMt[2][1]))),__hmul(__hmul(BF_2,z),__hadd(dL_dMt[1][1],dL_dMt[0][0])));

	// Gradients of loss w.r.t. unnormalized quaternion
	float4* dL_drot = (float4*)(dL_drots + idx);
	*dL_drot = { __bfloat162float(dL_dq.x), __bfloat162float(dL_dq.y), __bfloat162float(dL_dq.z), __bfloat162float(dL_dq.w) };//dnormvdv(float4{ rot.x, rot.y, rot.z, rot.w }, float4{ dL_dq.x, dL_dq.y, dL_dq.z, dL_dq.w });
}


// Backward pass of the preprocessing steps, except
// for the covariance computation and inversion
// (those are handled by a previous kernel call)
template<int C>
__global__ void preprocessCUDA(
	int P, int D, int M,
	const __nv_bfloat163* means,
	const int* radii,
	const float* shs,
	const bool* clamped,
	const __nv_bfloat163* scales,
	const __nv_bfloat164* rotations,
	const __nv_bfloat16 scale_modifier,
	const __nv_bfloat16* proj,
	const glm::vec3* campos,
	const float3* dL_dmean2D,
	glm::vec3* dL_dmeans,
	float* dL_dcolor,
	float* dL_dcov3D,
	float* dL_dsh,
	glm::vec3* dL_dscale,
	glm::vec4* dL_drot)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P || !(radii[idx] > 0))
		return;

	__nv_bfloat163 m = means[idx];

	// Taking care of gradients from the screenspace points
	__nv_bfloat164 m_hom = transformPoint4x4_bf16(m, proj);
	__nv_bfloat16 m_w = __hdiv(BF_1,__hadd(m_hom.w,BF_S0));

	// Compute loss gradient w.r.t. 3D means due to gradients of 2D means
	// from rendering procedure
	glm::vec3 dL_dmean;
	__nv_bfloat16 mul1 = __hmul(m_hom.x,__hmul(m_w,m_w));
	__nv_bfloat16 mul2 = __hmul(m_hom.y,__hmul(m_w,m_w));
	dL_dmean.x = __bfloat162float(__hsub(__hmul(proj[0],m_w),__hmul(proj[3],mul1))) * dL_dmean2D[idx].x + __bfloat162float(__hsub(__hmul(proj[1],m_w),__hmul(proj[3],mul2))) * dL_dmean2D[idx].y;
	dL_dmean.y = __bfloat162float(__hsub(__hmul(proj[4],m_w),__hmul(proj[7],mul1))) * dL_dmean2D[idx].x + __bfloat162float(__hsub(__hmul(proj[5],m_w),__hmul(proj[7],mul2))) * dL_dmean2D[idx].y;
	dL_dmean.z = __bfloat162float(__hsub(__hmul(proj[8],m_w),__hmul(proj[11],mul1))) * dL_dmean2D[idx].x + __bfloat162float(__hsub(__hmul(proj[9],m_w),__hmul(proj[11],mul2))) * dL_dmean2D[idx].y;

	// That's the second part of the mean gradient. Previous computation
	// of cov2D and following SH conversion also affects it.
	dL_dmeans[idx] += dL_dmean;

	// // Compute gradient updates due to computing colors from SHs
	// if (shs) {
	// 	computeColorFromSH(idx, D, M, means, *campos, shs, clamped, (glm::vec3*)dL_dcolor, (glm::vec3*)dL_dmeans, (glm::vec3*)dL_dsh);
	// }

	// Compute gradient updates due to computing covariance from scale/rotation
	if (scales) {
		computeCov3D(idx, scales[idx], scale_modifier, rotations[idx], dL_dcov3D, dL_dscale, dL_drot);
	}
}

// Backward version of the rendering procedure.
template <uint32_t C>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
renderCUDA(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	int W, int H,
	const __nv_bfloat16* __restrict__ bg_color,
	const float2* __restrict__ points_xy_image,
	const __nv_bfloat164* __restrict__ conic_opacity,
	const __nv_bfloat16* __restrict__ colors,
	const __nv_bfloat16* __restrict__ final_Ts,
	const uint32_t* __restrict__ n_contrib,
	const float* __restrict__ dL_dpixels,
	float3* __restrict__ dL_dmean2D,
	float4* __restrict__ dL_dconic2D,
	float* __restrict__ dL_dopacity,
	float* __restrict__ dL_dcolors)
{
	// We rasterize again. Compute necessary block info.
	auto block = cg::this_thread_block();
	const uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	const uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
	const uint2 pix_max = { min(pix_min.x + BLOCK_X, W), min(pix_min.y + BLOCK_Y , H) };
	const uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
	const uint32_t pix_id = W * pix.y + pix.x;

	const float2 pixf = { float(pix.x), float(pix.y) };

	const bool inside = pix.x < W&& pix.y < H;
	const uint2 range = ranges[block.group_index().y * horizontal_blocks + block.group_index().x];

	const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);

	bool done = !inside;
	int toDo = range.y - range.x;

	__shared__ int collected_id[BLOCK_SIZE];
	__shared__ float2 collected_xy[BLOCK_SIZE];
	__shared__ __nv_bfloat164 collected_conic_opacity[BLOCK_SIZE];
	__shared__ __nv_bfloat16 collected_colors[C * BLOCK_SIZE];

	// In the forward, we stored the final value for T, the
	// product of all (1 - alpha) factors.
	const __nv_bfloat16 T_final = inside ? final_Ts[pix_id] : BF_0;
	__nv_bfloat16 T = T_final;

	// We start from the back. The ID of the last contributing
	// Gaussian is known from each pixel from the forward.
	uint32_t contributor = toDo;
	const int last_contributor = inside ? n_contrib[pix_id] : 0;

	__nv_bfloat16 accum_rec[C];
	for (int i = 0; i < C; i++)
		accum_rec[i] = BF_0;
	__nv_bfloat16 dL_dpixel[C];
	if (inside)
		for (int i = 0; i < C; i++)
			dL_dpixel[i] = __float2bfloat16(dL_dpixels[i * H * W + pix_id]);

	__nv_bfloat16 last_alpha = BF_0;
	__nv_bfloat16 last_color[C];
	for (int i = 0; i < C; i++)
		last_color[i] = BF_0;

	// Gradient of pixel coordinate w.r.t. normalized
	// screen-space viewport corrdinates (-1 to 1)
	const __nv_bfloat16 ddelx_dx = __double2bfloat16(0.5 * W);
	const __nv_bfloat16 ddely_dy = __double2bfloat16(0.5 * H);

	// Traverse all Gaussians
	for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
	{
		// Load auxiliary data into shared memory, start in the BACK
		// and load them in revers order.
		block.sync();
		const int progress = i * BLOCK_SIZE + block.thread_rank();
		if (range.x + progress < range.y)
		{
			const int coll_id = point_list[range.y - progress - 1];
			collected_id[block.thread_rank()] = coll_id;
			collected_xy[block.thread_rank()] = points_xy_image[coll_id];
			collected_conic_opacity[block.thread_rank()] = conic_opacity[coll_id];
			for (int i = 0; i < C; i++)
				collected_colors[i * BLOCK_SIZE + block.thread_rank()] = colors[coll_id * C + i];
		}
		block.sync();

		// Iterate over Gaussians
		for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
		{
			// Keep track of current Gaussian ID. Skip, if this one
			// is behind the last contributor for this pixel.
			contributor--;
			if (contributor >= last_contributor)
				continue;

			// Compute blending values, as before.
			const float2 xy = collected_xy[j];
			const float2 d_f = {xy.x - pixf.x, xy.y - pixf.y};
			const __nv_bfloat162 d = __float22bfloat162_rn(d_f);
			const __nv_bfloat164 con_o = collected_conic_opacity[j];
			const __nv_bfloat162 terms = __hmul2(d,d);
			const __nv_bfloat16 power =
				__hsub(__hmul(BF_S0P5,__hadd(__hmul(con_o.x,terms.x),__hmul(con_o.z,terms.y))),
					__hmul(con_o.y,__hmul(d.x,d.y)));
			if (__hgt(power,BF_0))
				continue;

			const __nv_bfloat16 G = hexp(power);
			const __nv_bfloat16 alpha = __hmin(BF_0P99, __hmul(con_o.w,G));
			if (__hlt(alpha,BF_1D255))
				continue;

			T = __hdiv(T,__hsub(BF_1,alpha));
			const __nv_bfloat16 dchannel_dcolor = __hmul(alpha,T);

			__nv_bfloat16 dL_dalpha = BF_0;
			const int global_id = collected_id[j];
			for (int ch = 0; ch < C; ch++)
			{
				const __nv_bfloat16 c = collected_colors[ch * BLOCK_SIZE + j];
				accum_rec[ch] = __hadd(__hmul(last_alpha,last_color[ch]),
					__hmul(__hsub(BF_1,last_alpha),accum_rec[ch]));
				last_color[ch] = c;

				const __nv_bfloat16 dL_dchannel = dL_dpixel[ch];
				dL_dalpha = __hadd(dL_dalpha,__hmul(__hsub(c,accum_rec[ch]),dL_dchannel));
				atomicAdd(&(dL_dcolors[global_id * C + ch]),
					__bfloat162float(__hmul(dchannel_dcolor,dL_dchannel)));
			}
			dL_dalpha = __hmul(dL_dalpha,T);
			last_alpha = alpha;

			__nv_bfloat16 bg_dot_dpixel = BF_0;
			for (int i = 0; i < C; i++)
				bg_dot_dpixel = __hadd(bg_dot_dpixel,__hmul(bg_color[i],dL_dpixel[i]));
			dL_dalpha = __hadd(dL_dalpha,__hmul(__hdiv(__hneg(T_final),__hsub(BF_1,alpha)),bg_dot_dpixel));

			const __nv_bfloat16 dL_dG = __hmul(con_o.w,dL_dalpha);
			const __nv_bfloat16 gdx = __hmul(G,d.x);
			const __nv_bfloat16 gdy = __hmul(G,d.y);
			const __nv_bfloat16 dG_ddelx = __hneg(__hadd(__hmul(gdx,con_o.x),__hmul(gdy,con_o.y)));
			const __nv_bfloat16 dG_ddely = __hneg(__hadd(__hmul(gdy,con_o.z),__hmul(gdx,con_o.y)));

			atomicAdd(&dL_dmean2D[global_id].x, __bfloat162float(__hmul(__hmul(ddelx_dx,dG_ddelx),dL_dG)));
			atomicAdd(&dL_dmean2D[global_id].y, __bfloat162float(__hmul(__hmul(ddely_dy,dG_ddely),dL_dG)));

			atomicAdd(&dL_dconic2D[global_id].x, __bfloat162float(__hmul(__hmul(BF_S0P5,__hmul(gdx,d.x)),dL_dG)));
			atomicAdd(&dL_dconic2D[global_id].y, __bfloat162float(__hmul(__hmul(BF_S0P5,__hmul(gdx,d.y)),dL_dG)));
			atomicAdd(&dL_dconic2D[global_id].w, __bfloat162float(__hmul(__hmul(BF_S0P5,__hmul(gdy,d.y)),dL_dG)));

			atomicAdd(&(dL_dopacity[global_id]), __bfloat162float(__hmul(G,dL_dalpha)));
		}
	}
}


// // Backward version of the rendering procedure.
// template <uint32_t C>
// __global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
// renderCUDA(
// 	const uint2* __restrict__ ranges,
// 	const uint32_t* __restrict__ point_list,
// 	int W, int H,
// 	const __nv_bfloat16* __restrict__ bg_color_bf16,
// 	const __nv_bfloat162* __restrict__ points_xy_image_bf16,
// 	const __nv_bfloat164* __restrict__ conic_opacity_bf16,
// 	const __nv_bfloat16* __restrict__ colors_bf16,
// 	const __nv_bfloat16* __restrict__ final_Ts_bf16,
// 	const uint32_t* __restrict__ n_contrib,
// 	const float* __restrict__ dL_dpixels,
// 	float3* __restrict__ dL_dmean2D,
// 	float4* __restrict__ dL_dconic2D,
// 	float* __restrict__ dL_dopacity,
// 	float* __restrict__ dL_dcolors)
// {
// 	// We rasterize again. Compute necessary block info.
// 	auto block = cg::this_thread_block();
// 	const uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
// 	const uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
// 	const uint2 pix_max = { min(pix_min.x + BLOCK_X, W), min(pix_min.y + BLOCK_Y , H) };
// 	const uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
// 	const uint32_t pix_id = W * pix.y + pix.x;
// 	const float2 pixf = { (float)pix.x, (float)pix.y };
//
// 	const bool inside = pix.x < W&& pix.y < H;
// 	const uint2 range = ranges[block.group_index().y * horizontal_blocks + block.group_index().x];
//
// 	const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);
//
// 	bool done = !inside;
// 	int toDo = range.y - range.x;
//
// 	__shared__ int collected_id[BLOCK_SIZE];
// 	__shared__ float2 collected_xy[BLOCK_SIZE];
// 	__shared__ float4 collected_conic_opacity[BLOCK_SIZE];
// 	__shared__ float collected_colors[C * BLOCK_SIZE];
//
// 	// In the forward, we stored the final value for T, the
// 	// product of all (1 - alpha) factors.
// 	const float T_final = inside ? __bfloat162float(final_Ts_bf16[pix_id]) : 0;
// 	float T = T_final;
//
// 	// We start from the back. The ID of the last contributing
// 	// Gaussian is known from each pixel from the forward.
// 	uint32_t contributor = toDo;
// 	const int last_contributor = inside ? n_contrib[pix_id] : 0;
//
// 	float accum_rec[C] = { 0 };
// 	float dL_dpixel[C];
// 	if (inside)
// 		for (int i = 0; i < C; i++)
// 			dL_dpixel[i] = dL_dpixels[i * H * W + pix_id];
//
// 	float last_alpha = 0;
// 	float last_color[C] = { 0 };
//
// 	// Gradient of pixel coordinate w.r.t. normalized
// 	// screen-space viewport corrdinates (-1 to 1)
// 	const float ddelx_dx = 0.5 * W;
// 	const float ddely_dy = 0.5 * H;
//
// 	// Traverse all Gaussians
// 	for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
// 	{
// 		// Load auxiliary data into shared memory, start in the BACK
// 		// and load them in revers order.
// 		block.sync();
// 		const int progress = i * BLOCK_SIZE + block.thread_rank();
// 		if (range.x + progress < range.y)
// 		{
// 			const int coll_id = point_list[range.y - progress - 1];
// 			collected_id[block.thread_rank()] = coll_id;
// 			collected_xy[block.thread_rank()] = __bfloat1622float2(points_xy_image_bf16[coll_id]);
// 			collected_conic_opacity[block.thread_rank()] = {__bfloat162float(conic_opacity_bf16[coll_id].x), __bfloat162float(conic_opacity_bf16[coll_id].y), __bfloat162float(conic_opacity_bf16[coll_id].z), __bfloat162float(conic_opacity_bf16[coll_id].w)};
// 			for (int i = 0; i < C; i++)
// 				collected_colors[i * BLOCK_SIZE + block.thread_rank()] = __bfloat162float(colors_bf16[coll_id * C + i]);
// 		}
// 		block.sync();
//
// 		// Iterate over Gaussians
// 		for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
// 		{
// 			// Keep track of current Gaussian ID. Skip, if this one
// 			// is behind the last contributor for this pixel.
// 			contributor--;
// 			if (contributor >= last_contributor)
// 				continue;
//
// 			// Compute blending values, as before.
// 			const float2 xy = collected_xy[j];
// 			const float2 d = { xy.x - pixf.x, xy.y - pixf.y };
// 			const float4 con_o = collected_conic_opacity[j];
// 			const float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
// 			if (power > 0.0f)
// 				continue;
//
// 			const float G = exp(power);
// 			const float alpha = min(0.99f, con_o.w * G);
// 			if (alpha < 1.0f / 255.0f)
// 				continue;
//
// 			T = T / (1.f - alpha);
// 			const float dchannel_dcolor = alpha * T;
//
// 			// Propagate gradients to per-Gaussian colors and keep
// 			// gradients w.r.t. alpha (blending factor for a Gaussian/pixel
// 			// pair).
// 			float dL_dalpha = 0.0f;
// 			const int global_id = collected_id[j];
// 			for (int ch = 0; ch < C; ch++)
// 			{
// 				const float c = collected_colors[ch * BLOCK_SIZE + j];
// 				// Update last color (to be used in the next iteration)
// 				accum_rec[ch] = last_alpha * last_color[ch] + (1.f - last_alpha) * accum_rec[ch];
// 				last_color[ch] = c;
//
// 				const float dL_dchannel = dL_dpixel[ch];
// 				dL_dalpha += (c - accum_rec[ch]) * dL_dchannel;
// 				// Update the gradients w.r.t. color of the Gaussian.
// 				// Atomic, since this pixel is just one of potentially
// 				// many that were affected by this Gaussian.
// 				atomicAdd(&(dL_dcolors[global_id * C + ch]), dchannel_dcolor * dL_dchannel);
// 			}
// 			dL_dalpha *= T;
// 			// Update last alpha (to be used in the next iteration)
// 			last_alpha = alpha;
//
// 			// Account for fact that alpha also influences how much of
// 			// the background color is added if nothing left to blend
// 			float bg_dot_dpixel = 0;
// 			for (int i = 0; i < C; i++)
// 				bg_dot_dpixel += __bfloat162float(bg_color_bf16[i]) * dL_dpixel[i];
// 			dL_dalpha += (-T_final / (1.f - alpha)) * bg_dot_dpixel;
//
//
// 			// Helpful reusable temporary variables
// 			const float dL_dG = con_o.w * dL_dalpha;
// 			const float gdx = G * d.x;
// 			const float gdy = G * d.y;
// 			const float dG_ddelx = -gdx * con_o.x - gdy * con_o.y;
// 			const float dG_ddely = -gdy * con_o.z - gdx * con_o.y;
//
// 			// Update gradients w.r.t. 2D mean position of the Gaussian
// 			atomicAdd(&dL_dmean2D[global_id].x, dL_dG * dG_ddelx * ddelx_dx);
// 			atomicAdd(&dL_dmean2D[global_id].y, dL_dG * dG_ddely * ddely_dy);
//
// 			// Update gradients w.r.t. 2D covariance (2x2 matrix, symmetric)
// 			atomicAdd(&dL_dconic2D[global_id].x, -0.5f * gdx * d.x * dL_dG);
// 			atomicAdd(&dL_dconic2D[global_id].y, -0.5f * gdx * d.y * dL_dG);
// 			atomicAdd(&dL_dconic2D[global_id].w, -0.5f * gdy * d.y * dL_dG);
//
// 			// Update gradients w.r.t. opacity of the Gaussian
// 			atomicAdd(&(dL_dopacity[global_id]), G * dL_dalpha);
// 		}
// 	}
// }

void BACKWARD::preprocess(
	int P, int D, int M,
	const __nv_bfloat163* means3D,
	const int* radii,
	const float* shs,
	const bool* clamped,
	const __nv_bfloat163* scales,
	const __nv_bfloat164* rotations,
	const __nv_bfloat16 scale_modifier,
	const __nv_bfloat16* cov3Ds,
	const __nv_bfloat16* viewmatrix,
	const __nv_bfloat16* projmatrix,
	const __nv_bfloat16 focal_x, __nv_bfloat16 focal_y,
	const __nv_bfloat16 tan_fovx, __nv_bfloat16 tan_fovy,
	const glm::vec3* campos,
	const float3* dL_dmean2D,
	const float* dL_dconic,
	glm::vec3* dL_dmean3D,
	float* dL_dcolor,
	float* dL_dcov3D,
	float* dL_dsh,
	glm::vec3* dL_dscale,
	glm::vec4* dL_drot)
{
	// Propagate gradients for the path of 2D conic matrix computation. 
	// Somewhat long, thus it is its own kernel rather than being part of 
	// "preprocess". When done, loss gradient w.r.t. 3D means has been
	// modified and gradient w.r.t. 3D covariance matrix has been computed.
	computeCov2DCUDA << <(P + 255) / 256, 256 >> > (
		P,
		means3D,
		radii,
		cov3Ds,
		focal_x,
		focal_y,
		tan_fovx,
		tan_fovy,
		viewmatrix,
		dL_dconic,
		(float3*)dL_dmean3D,
		dL_dcov3D);

	// Propagate gradients for remaining steps: finish 3D mean gradients,
	// propagate color gradients to SH (if desireD), propagate 3D covariance
	// matrix gradients to scale and rotation.
	preprocessCUDA<NUM_CHANNELS> << < (P + 255) / 256, 256 >> > (
		P, D, M,
		means3D,
		radii,
		shs,
		clamped,
		(__nv_bfloat163*)scales,
		(__nv_bfloat164*)rotations,
		scale_modifier,
		projmatrix,
		campos,
		(float3*)dL_dmean2D,
		(glm::vec3*)dL_dmean3D,
		dL_dcolor,
		dL_dcov3D,
		dL_dsh,
		dL_dscale,
		dL_drot);
}

void BACKWARD::render(
	const dim3 grid, const dim3 block,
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
	float* dL_dcolors)
{
	renderCUDA<NUM_CHANNELS> << <grid, block >> >(
		ranges,
		point_list,
		W, H,
		bg_color,
		means2D,
		conic_opacity,
		colors,
		final_Ts,
		n_contrib,
		dL_dpixels,
		dL_dmean2D,
		dL_dconic2D,
		dL_dopacity,
		dL_dcolors
		);
}