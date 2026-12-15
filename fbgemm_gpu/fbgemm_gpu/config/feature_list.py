# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

from enum import auto, Enum

import torch

try:
    torch.ops.load_library("//deeplearning/fbgemm/fbgemm_gpu:config_cpp_torch_op")
except Exception:
    import fbgemm_gpu  # noqa F401


# Note: ENUM name must match EXACTLY with the JK knob name in the UI
class FeatureGateName(Enum):
    """
    FBGEMM_GPU feature gates enum (Python).

    **Code Example:**

    .. code-block:: python

        from fbgemm_gpu.config import FeatureGateName

        def foo():
            if FeatureGateName.TBE_V2.is_enabled():

                # Do something if feature is enabled
                ...
            else:
                # Do something different if feature is disabled
                ...

    Note:
        While not required, it is best to mirror the enum values in C++,
        in `fbgemm_gpu/config/feature_gates.h`.

        For fbcode: The ENUM name must match EXACTLY with the JK knob name in the UI
        For OSS: The environment variable will be evaluated as f"FBGEMM_{ENUM}"

    """

    # Enable TBE V2 APIs
    TBE_V2 = auto()

    # Enable Ensemble Rowwise Adagrad (D60189486 stack)
    TBE_ENSEMBLE_ROWWISE_ADAGRAD = auto()

    # Enable ROCm packed bags optimization in TBE inference
    TBE_ROCM_INFERENCE_PACKED_BAGS = auto()

    # Enable HIP-based backward kernels in TBE training
    TBE_ROCM_HIP_BACKWARD_KERNEL = auto()

    # Enable bounds_check_indices_v2
    BOUNDS_CHECK_INDICES_V2 = auto()

    # Enable TBE input parameters extraction
    TBE_REPORT_INPUT_PARAMS = auto()

    # Enable tuned max segment length per CTA for B200
    TBE_USE_TUNED_SEGMENT_LENGTHS_CTA_B200 = auto()

    # Enable warp-parallel kernel for populate_bucketized_permute
    BUCKETIZED_PERMUTE_WARP_KERNEL = auto()

    # Gate raw embedding streaming (RES) of DEVICE-placed rows
    RES_HBM_STREAMING = auto()

    # Gate shipping MPZCH identities on the RES HBM lane; runtime_meta only
    # ships with identities, so it shares this gate
    RES_HBM_ZCH_IDENTITIES = auto()

    # Gate the bounds_check_indices offsets-adjustment assertions
    DISABLE_OFFSETS_ADJUSTMENT = auto()

    # Store global weight decay's `prev_iter` as int64 instead of float32
    TBE_GWD_PREV_ITER_INT64 = auto()

    # Gate the in-place FP16 clamp fast path in fp32_to_fp16_with_clamp
    FP16_COMM_INPLACE_CLAMP = auto()

    # Parallelise the CPU NOBAG inference TBE over row ranges, not whole tables
    TBE_NOBAG_ROW_PARALLELISM = auto()

    # Enable the thread-per-bag kernel in the NVIDIA V2 bounds check
    BOUNDS_CHECK_THREAD_PER_BAG = auto()

    # Enable the gfx942 INT4 D64 no-bag long-L kernel in TBE inference
    TBE_ROCM_INFERENCE_NOBAG_LONG_L = auto()

    # Enable the gfx942/gfx950 INT8 D128 no-bag long-L kernel in TBE inference
    TBE_ROCM_INFERENCE_NOBAG_LONG_L_INT8 = auto()

    TBE_CUDA_INFERENCE_NOBAG_LONG_L = auto()

    # Use four-lane groups in the CUDA V2 prefetch bounds check for short bags
    BOUNDS_CHECK_PREFETCH_FOUR_LANE = auto()

    def is_enabled(self) -> bool:
        return FeatureGate.is_enabled(self)


class FeatureGate:
    """
    FBGEMM_GPU feature gate.

    This class exists because methods defined on enums cannot be invoked when
    the enum is packaged into a model (the mechanism is unclear).

    **Code Example:**

    .. code-block:: python

        from deeplearning.fbgemm.fbgemm_gpu.config import FeatureGate, FeatureGateName

        FeatureGate.is_enabled(FeatureGateName.TBE_V2)
    """

    @classmethod
    def is_enabled(cls, feature: FeatureGateName) -> bool:
        return torch.ops.fbgemm.check_feature_gate_key(feature.name)
