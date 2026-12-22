# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import importlib
import os
import runpy
from pathlib import Path

import __manifest__


def main():
    entrypoint = __manifest__.fbgemm_mi45x
    os.environ.update(entrypoint.get("env", {}))
    os.environ["HSA_HOTSWAP_ENABLE"] = "1"
    hip = Path(__file__).with_name("_fbgemm_mi45x_runtime") / "lib/libamdhip64.so"
    if not hip.is_file():
        raise RuntimeError(f"Missing packaged TheRock HIP runtime: {hip}")
    configured = os.environ.get("TRITON_LIBHIP_PATH")
    if configured is not None and Path(configured).resolve() != hip.resolve():
        raise RuntimeError("conflicting TRITON_LIBHIP_PATH for an MI45x FBGEMM binary")
    os.environ["TRITON_LIBHIP_PATH"] = str(hip)
    if "main_module" in entrypoint:
        runpy.run_module(entrypoint["main_module"], run_name="__main__", alter_sys=True)
        return
    module, _, function = entrypoint["main_function"].rpartition(".")
    return getattr(importlib.import_module(module), function)()
