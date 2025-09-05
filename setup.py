#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension
import os
import torch
os.path.dirname(os.path.abspath(__file__))

# 替换 arch_flags 部分
arch_flags = [
    "-gencode=arch=compute_89,code=sm_89",    # RTX 40xx
    "-gencode=arch=compute_89,code=compute_89"
]

setup(
    name="diff_gaussian_rasterization",
    packages=['diff_gaussian_rasterization'],
    ext_modules=[
        CUDAExtension(
            name="diff_gaussian_rasterization._C",
            sources=[
            "cuda_rasterizer/rasterizer_impl.cu",
            "cuda_rasterizer/forward.cu",
            "cuda_rasterizer/backward.cu",
            "rasterize_points.cu",
            "ext.cpp"],
            extra_compile_args={
                "nvcc": [
                    "-O3",
                    "--use_fast_math",  # 启用快速数学优化
                    "--fmad=true",  # 强制FP16 FMAD指令
                    "--ftz=true",  # 刷新非规格化数到零
                    "--prec-div=false",  # 低精度除法
                    "--prec-sqrt=false",  # 低精度平方根
                    "-U__CUDA_NO_BFLOAT16__",  # 启用基础bfloat16类型
                    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",  # 启用bfloat16转换函数
                    "-I" + os.path.join(os.path.dirname(os.path.abspath(__file__)), "third_party/glm/"),
                    *arch_flags
                ]
            })
        ],
    cmdclass={
        'build_ext': BuildExtension
    }
)