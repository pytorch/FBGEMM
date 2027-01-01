#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Exit on failure
set -e

verbose=0
python_version=""

usage () {
  # shellcheck disable=SC2086
  echo "Usage: bash $(basename ${BASH_SOURCE[0]}) -p PYTHON_VERSION -b BUILD_ENV [-v] [-h]"
  echo "-v                  : verbose"
  echo "-h                  : help"
  echo "PYTHON_VERSION      : Python version (e.g., 3.10)"
  echo "BUILD_ENV           : build environment name (e.g., build_env)"
  echo "Example: Run torchrec tests with Python 3.10 and dist/*.wfl fbgemm wheel"
  # shellcheck disable=SC2086
  echo "       bash $(basename ${BASH_SOURCE[0]}) -v -o torchrec_nightly -p 3.10 -P pytorch-nightly -c 11.7 -w dist/fbgemm_gpu_nightly.whl"
}

while getopts vho:p:P:b: flag
do
    case "$flag" in
        v) verbose="1";;
        p) python_version="${OPTARG}";;
        b) build_env="${OPTARG}";;
        h) usage
           exit 0;;
        *) usage
           exit 1;;
    esac
done

if [ "$python_version" == "" ] || [ "$build_env" == "" ]; then
  usage
  exit 1
fi

env_name=$build_env
python_tag="${python_version//\./}"

if [ "$verbose" == "1" ]; then
  # Print each line verbosely
  set -x -e
fi

################################################################################
echo "## 0. Minimal check"
################################################################################

if [ ! -d "torchrec" ]; then
  echo "Error: this script must be executed in torchrec/"
  exit 1
fi

conda run -n "$env_name" python -c "import torch"
torchrec_torch_version=$(conda run -n "$env_name" python -c 'from importlib.metadata import version; print(version("torch"))')
torchrec_constraints=
torchrec_test_log=
torchrec_cleanup_status=
for torchrec_signal in 1 2 3 13 15; do
  eval "trap 'exit $((torchrec_signal + 128))' $torchrec_signal"
done
trap 'torchrec_cleanup_status=$?; set +e; rm -f "$torchrec_constraints" "$torchrec_test_log"; exit "$torchrec_cleanup_status"' EXIT
torchrec_constraints=$(mktemp)
printf 'torch==%s\n' "$torchrec_torch_version" > "$torchrec_constraints"

# Import torch.distributed
conda run -n "$env_name" python -c "import torch.distributed"

# Import fbgemm_gpu

echo "Importing FBGEMM-GPU..."
conda run -n "$env_name" python -c "import fbgemm_gpu"

################################################################################
echo "## 1. Install TorchRec Requirements"
################################################################################
# Comment out FBGEMM_GPU since we should pre-install it from the downloaded wheel file
sed -i 's/fbgemm-gpu/#fbgemm-gpu/g' requirements.txt
conda run -n "$env_name" python -m pip install -r requirements.txt --constraint "$torchrec_constraints"
torchrec_resolved_torch_version=$(conda run -n "$env_name" python -c 'from importlib.metadata import version; print(version("torch"))')
if [ "$torchrec_resolved_torch_version" != "$torchrec_torch_version" ]; then
  echo "Error: TorchRec requirements changed the selected PyTorch version." >&2
  exit 1
fi


################################################################################
echo "## 2. Build TorchRec"
################################################################################

rm -rf dist
conda run -n "$env_name" python setup.py bdist_wheel --python-tag="py${python_tag}"

################################################################################
echo "## 3. Import TorchRec"
################################################################################

conda run -n "$env_name" python -c "import torchrec"

echo "Test succeeded"

################################################################################
echo "## 4. Run TorchRec tests"
################################################################################

conda install -n "$env_name" -y pytest

torchrec_test_log=$(mktemp)
set +e
conda run -n "$env_name" \
  python -m pytest torchrec -v -s -W ignore::pytest.PytestCollectionWarning --continue-on-collection-errors \
  --import-mode=importlib \
  --ignore-glob=**/test_utils/ \
  --ignore-glob='**/test_*_gpu.py' \
  -k "not _disabled_in_oss_compatibility" 2>&1 | tee "$torchrec_test_log"
torchrec_test_status=${PIPESTATUS[0]}
set -e

if [ "$torchrec_test_status" -ne 0 ]; then
  echo "=========================== short test summary info ============================"
  printf 'FAILED TorchRec CPU tests - pytest exited with status %s\n' "$torchrec_test_status"
  conda run -n "$env_name" python -c '
import json
import sys
import torch
print("TORCHREC_FAILURE_ENV " + json.dumps({
    "python": sys.version,
    "torch_version": torch.__version__,
    "torch_file": torch.__file__,
    "torch_jit_file": getattr(torch.jit, "__file__", None),
    "torch_jit_script_present": hasattr(torch.jit, "script"),
}), flush=True)
' || true
  awk '
    /^(ERROR|FAILED) / && !summary { summary = $0 }
    /ERROR collecting/ && !collection_seen { collection_seen = 1; collecting = 1 }
    /short test summary info/ { collecting = 0 }
    collecting && collected < 18 { collection[collected++] = $0 }
    /Fatal Python error:|terminate called|what\(\):/ && !fatal { fatal = $0 }
    END {
      if (summary) print summary
      for (i = 0; i < collected; i++) print collection[i]
      if (fatal) print fatal
    }
  ' "$torchrec_test_log"
fi

exit "$torchrec_test_status"
