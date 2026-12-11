#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import itertools
import json
import logging
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from typing import Any

logging.basicConfig(level=logging.INFO)

TARGET_DEFAULT = "default"
TARGET_GENAI = "genai"
TARGET_HSTU = "hstu"
ALL_TARGETS = [TARGET_DEFAULT, TARGET_GENAI, TARGET_HSTU]

VARIANT_CPU = "cpu"
VARIANT_CUDA = "cuda"
VARIANT_ROCM = "rocm"
ALL_VARIANTS = [VARIANT_CPU, VARIANT_CUDA, VARIANT_ROCM]

JOBTYPE_BUILD = "build"
JOBTYPE_TEST = "test"
JOBTYPE_INSTALL = "install"
ALL_JOB_TYPES = [JOBTYPE_BUILD, JOBTYPE_TEST, JOBTYPE_INSTALL]

REPO_OWNER_PYTORCH = "pytorch"
REPO_OWNER_FACEBOOKRESEARCH = "facebookresearch"
ALL_REPO_OWNERS = [REPO_OWNER_PYTORCH, REPO_OWNER_FACEBOOKRESEARCH]

REFS_MAIN = "refs/heads/main"

EVENT_NAME_PUSH = "push"

ROCM_BASE_IMAGE = "ubuntu:22.04"
# Fallback when callers do not pass --rocm-versions (e.g. older workflows).
# Prefer versions from pytorch/test-infra generate_binary_build_matrix.
ROCM_CONTAINER_IMAGES = {
    "10.0": ROCM_BASE_IMAGE,
    "10.1": ROCM_BASE_IMAGE,
}


class GitRepo:
    @classmethod
    def ref(cls) -> str:
        ref_ = os.getenv("GITHUB_REF") or ""
        logging.debug(f"Fetched git ref: {ref_}")
        return ref_

    @classmethod
    def event_name(cls) -> str:
        event_name = os.getenv("GITHUB_EVENT_NAME") or ""
        logging.debug(f"Fetched git event name: {event_name}")
        return event_name

    @classmethod
    def is_pr_merge_ref(cls) -> bool:
        """
        Determine whether the current ref is a PR merge commit
        """

        try:
            return re.match(r"^refs/pull/\d+/merge$", cls.ref()) is not None

        except Exception as e:
            logging.error(f"Error fetching git ref: {e}")
            return False

    @classmethod
    def files_changed(cls) -> list[str]:
        """
        Lists the files that have changed on HEAD
        """

        # In CI, use environment to determine base ref
        if "GITHUB_ACTIONS" in os.environ:
            # Get the base ref (e.g., main, or the PR base)
            base_ref = os.getenv("GITHUB_BASE_REF")

            if base_ref:
                # PR: compare base branch with current head
                range_spec = f"origin/{base_ref}...HEAD"
            else:
                # Push or schedule: compare last commit on this branch
                # Fallback: compare with parent of HEAD
                range_spec = "HEAD~1...HEAD"

            cmd = ["git", "diff", "--name-only", range_spec]

        else:
            # Local: just compare with last commit
            cmd = ["git", "diff-tree", "--no-commit-id", "--name-only", "-r", "HEAD"]

        try:
            # Get list of changed files in the latest commit
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)

            files = result.stdout.strip().split("\n")
            logging.debug(f"Changed files on HEAD: {files}")
            # Filter out empty lines
            return [f for f in files if f]

        except subprocess.CalledProcessError as e:
            logging.error(f"Error fetching list of changed files on HEAD: {e}")
            return []

    @classmethod
    def relevant_build_target(cls, target: str) -> bool:
        """
        Filter the build targets based on what files have changed on HEAD.
        """

        # Always build if we're not on a PR merge commit
        if not cls.is_pr_merge_ref():
            logging.info(f"Not a PR merge commit, will build target: {target}")
            return True

        filepaths = cls.files_changed()
        relevant_target_regexes = {
            TARGET_HSTU: [
                "fbgemm_gpu/experimental/hstu",
            ],
        }

        regexes = relevant_target_regexes.get(target, [])
        if not regexes:
            # If no designated regexes exist for the target, then pass and
            # declare the target as relevant for the CI run
            logging.info(f"Will build target: {target}")
            return True
        else:
            # Else, declare the target as relevant for the CI run only if any
            # of the filepaths of the files changed in HEAD match any of the
            # regexes for the target
            result = any(
                [
                    (re.match(r, f) is not None)
                    for r, f in itertools.product(regexes, filepaths)
                ]
            )
            logging.info(f"{'Will' if result else 'Will NOT'} build target: {target}")
            return result


def _rocm_rows_from_env() -> tuple[tuple[str, str, str, str], ...]:
    """Rows from pytorch/test-infra's generate_binary_build_matrix, if passed.

    Each tuple is (gpu_arch_version, python_version, container_image, installation).
    """
    raw = os.environ.get("ROCM_BINARY_MATRIX", "").strip()
    if not raw:
        return ()
    data = json.loads(raw)
    seen: dict[str, tuple[str, str, str, str]] = {}
    for row in data.get("include", []):
        version = row["gpu_arch_version"]
        seen[version] = (
            version,
            row["python_version"],
            row["container_image"],
            row["installation"],
        )
    return tuple(
        seen[version]
        for version in sorted(seen, key=lambda v: tuple(map(int, v.split("."))))
    )


@dataclass(frozen=True)
class BuildConfigScheme:
    """
    Immutable generator that produces matrix entries for a given build target,
    variant, and job type.
    """

    target: str
    variant: str
    jobtype: str
    repo_owner: str
    # Optional overrides from pytorch/test-infra generate_binary_build_matrix.
    # Empty means use the hardcoded defaults.
    rocm_versions_override: tuple[str, ...] = ()
    python_versions_override: tuple[str, ...] = ()
    # (gpu_arch_version, python_version, container_image, installation)
    # from pytorch/test-infra. Empty when the caller did not pass the matrix.
    rocm_from_matrix: tuple[tuple[str, str, str, str], ...] = ()

    @classmethod
    def _create_parser(cls) -> argparse.ArgumentParser:
        """
        Create and return the argument parser for this class.
        """
        parser = argparse.ArgumentParser(
            description="Generate GitHub CI build matrix based on target, variant, and job type."
        )
        parser.add_argument(
            "--targets",
            "--target",
            dest="targets",
            required=True,
            type=str,
            help=f"Comma-separated build targets: {', '.join(ALL_TARGETS)}",
        )
        parser.add_argument(
            "--variant",
            required=True,
            choices=ALL_VARIANTS,
            help="Build variant: cpu, cuda, or rocm",
        )
        parser.add_argument(
            "--jobtype",
            required=True,
            choices=ALL_JOB_TYPES,
            help="Job type",
        )
        parser.add_argument(
            "--repo-owner",
            required=False,
            choices=[REPO_OWNER_PYTORCH, REPO_OWNER_FACEBOOKRESEARCH],
            default=REPO_OWNER_PYTORCH,
            help=f"Repository owner: {', '.join(ALL_REPO_OWNERS)}",
        )
        parser.add_argument(
            "--rocm-versions",
            required=False,
            default="",
            type=str,
            help=(
                "Optional comma-separated ROCm versions from test-infra "
                "generate_binary_build_matrix (overrides ROCM_CONTAINER_IMAGES keys)."
            ),
        )
        parser.add_argument(
            "--python-versions",
            required=False,
            default="",
            type=str,
            help=(
                "Optional comma-separated Python versions from test-infra "
                "generate_binary_build_matrix (overrides default Python selection)."
            ),
        )
        return parser

    @classmethod
    def from_args(cls) -> list["BuildConfigScheme"]:
        """
        Construct a BuildConfigScheme from command-line arguments.
        Parses args if not provided.
        """
        parser = cls._create_parser()
        args = parser.parse_args()

        targets = [t.strip() for t in args.targets.strip().split(",") if t.strip()]

        if not targets:
            raise ValueError("Target string cannot be empty")

        # Validate each target
        for t in targets:
            if t not in ALL_TARGETS:
                raise argparse.ArgumentTypeError(
                    f"Invalid target: '{t}'. Allowed: {ALL_TARGETS}"
                )

        rocm_override = tuple(
            v.strip() for v in args.rocm_versions.split(",") if v.strip()
        )
        python_override = tuple(
            v.strip() for v in args.python_versions.split(",") if v.strip()
        )
        rocm_from_matrix = _rocm_rows_from_env()
        if rocm_from_matrix:
            rocm_override = tuple(row[0] for row in rocm_from_matrix)
            python_override = tuple(dict.fromkeys(row[1] for row in rocm_from_matrix))

        return [
            cls(
                target=t,
                variant=args.variant,
                jobtype=args.jobtype,
                repo_owner=args.repo_owner,
                rocm_versions_override=rocm_override,
                python_versions_override=python_override,
                rocm_from_matrix=rocm_from_matrix,
            ).validated()
            for t in targets
            # Filter out targets that are not relevant for the PR merge commit
            # to save on CI resources expenditure
            if GitRepo.relevant_build_target(t)
        ]

    def _dict_cartesian_product(
        self, table: dict[str, list[Any]]
    ) -> list[dict[str, Any]]:
        """
        Compute the Cartesian product of a dictionary of lists, e.g.:

        { "x": [1, 2], "y": [3, 4] }
        -> [
            { "x": 1, "y": 3 },
            { "x": 1, "y": 4 },
            { "x": 2, "y": 3 },
            { "x": 2, "y": 4 }
        ]

        :param table: Dictionary where each value is a list
        :return: List of dictionaries, each representing one combination
        """
        keys = table.keys()
        # Create list of value lists, ordered by keys
        value_lists = [table[key] for key in keys]

        # Compute Cartesian product of the value lists
        product_combinations = itertools.product(*value_lists)

        # Reconstruct dicts
        return [dict(zip(keys, combination)) for combination in product_combinations]

    def validated(self) -> "BuildConfigScheme":
        """
        Validate the build config scheme.
        """
        if self.target not in ALL_TARGETS:
            raise ValueError(f"Invalid target: {self.target}")
        if self.variant not in ALL_VARIANTS:
            raise ValueError(f"Invalid variant: {self.variant}")
        if self.jobtype not in ALL_JOB_TYPES:
            raise ValueError(f"Invalid job type: {self.jobtype}")

        if self.target == TARGET_GENAI and self.variant not in [
            VARIANT_CUDA,
            VARIANT_ROCM,
        ]:
            raise ValueError("GenAI target must be CUDA or ROCM")
        if self.target == TARGET_HSTU and self.variant != VARIANT_CUDA:
            raise ValueError("HSTU target must be CUDA")

        return self

    def python_versions(self) -> list[str]:
        if self.python_versions_override:
            return list(self.python_versions_override)
        if GitRepo.ref() == REFS_MAIN and GitRepo.event_name() == EVENT_NAME_PUSH:
            return ["3.14"]
        if self.repo_owner != REPO_OWNER_PYTORCH:
            return ["3.14"]
        if self.target == TARGET_HSTU:
            # FBGEMM HSTU is expensive, so conserve CI resources
            return ["3.14"]
        if self.variant == VARIANT_ROCM and self.jobtype != JOBTYPE_INSTALL:
            return ["3.14"]
        return ["3.10", "3.11", "3.12", "3.13", "3.14"]

    def compilers(self) -> list[str]:
        if GitRepo.ref() == REFS_MAIN and GitRepo.event_name() == EVENT_NAME_PUSH:
            return ["gcc"]
        if self.repo_owner != REPO_OWNER_PYTORCH:
            return ["gcc"]
        if self.target == TARGET_HSTU:
            return ["gcc"]
        else:
            return ["gcc", "clang"]

    def cuda_versions(self) -> list[str]:
        if GitRepo.ref() == REFS_MAIN and GitRepo.event_name() == EVENT_NAME_PUSH:
            return ["12.8.1"]
        if self.repo_owner != REPO_OWNER_PYTORCH:
            return ["12.8.1"]
        if self.target == TARGET_HSTU:
            # FBGEMM HSTU is expensive, so conserve CI resources
            return ["12.8.1"]
        elif self.target == TARGET_GENAI:
            return ["12.6.3", "12.8.1", "13.0.2"]
        else:
            # GenAI is unable to support 11.8.0 anymore as of https://github.com/pytorch/FBGEMM/pull/4138
            return ["12.6.3", "12.8.1", "13.0.2"]

    def rocm_versions(self) -> list[str]:
        # Versions from pytorch/test-infra are the nightly list. Keep every
        # one, for build and test, the same way pytorch/ao does. Do not slice
        # to the latest.
        if self.rocm_versions_override:
            return sorted(
                self.rocm_versions_override,
                key=lambda v: tuple(map(int, v.split("."))),
            )
        versions = sorted(
            ROCM_CONTAINER_IMAGES,
            key=lambda v: tuple(map(int, v.split("."))),
        )
        if GitRepo.ref() == REFS_MAIN and GitRepo.event_name() == EVENT_NAME_PUSH:
            return versions[-1:]
        if self.jobtype != JOBTYPE_BUILD:
            # ROCm machines are limited, so run GPU jobs on the latest ROCm only
            return versions[-1:]
        return versions

    def host_machines(self) -> list[dict[str, str]]:
        # For the list of available instance types:
        # https://github.com/pytorch/test-infra/blob/main/.github/scale-config.yml

        if self.repo_owner != REPO_OWNER_PYTORCH:
            if self.jobtype == JOBTYPE_BUILD:
                return [{"arch": "x86", "instance": "32-core-ubuntu"}]
            else:
                return [{"arch": "x86", "instance": "ubuntu-latest"}]

        if self.variant == VARIANT_CPU:
            return [
                {"arch": "x86", "instance": "mt-l-x86iavx512-16-128"},
                # Use Graviton 3 instances for FP16FML support
                {"arch": "arm", "instance": "mt-l-arm64g3-16-62"},
            ]

        elif self.variant == VARIANT_CUDA:
            # TODO: Enable when A100 machine queues are reasonably small enough for doing per-PR CI
            # https://hud.pytorch.org/metrics
            # { arch: x86, instance: "linux.gcp.a100" },
            if self.jobtype == JOBTYPE_BUILD:
                table = {
                    TARGET_DEFAULT: [
                        {"arch": "x86", "instance": "mt-l-x86iavx512-94-192"}
                    ],
                    TARGET_GENAI: [
                        {"arch": "x86", "instance": "mt-l-x86iavx512-48-384"}
                    ],
                    TARGET_HSTU: [
                        {"arch": "x86", "instance": "mt-l-x86iavx512-94-768"}
                    ],
                }
                return table[self.target]
            else:
                # NOTE: Move to linux.aws.h100 at a later date when the queue is
                # small enough (https://hud.pytorch.org/metrics)
                return [{"arch": "x86", "instance": "mt-l-x86aavx2-11-41-a10g"}]

        elif self.variant == VARIANT_ROCM:
            if self.jobtype == JOBTYPE_BUILD:
                return [{"arch": "x86", "instance": "mt-l-x86iavx512-94-192"}]
            else:
                return [{"arch": "x86", "instance": "linux.rocm.gpu.ecosystem.mi350.1"}]

        else:
            return []

    def generate(self) -> list[dict[str, Any]]:
        # Build a table of dimensions to values for each dimension
        table: dict[str, list[Any]] = {
            "python-version": self.python_versions(),
            "host-machine": self.host_machines(),
            "build-target": [self.target],
        }

        if self.jobtype != JOBTYPE_INSTALL:
            # The choice of compiler irrelevant for package installation tetss
            table |= {"compiler": self.compilers()}

        if self.variant == VARIANT_CUDA:
            table |= {"cuda-version": self.cuda_versions()}

        if self.variant == VARIANT_ROCM:
            table |= {"rocm-version": self.rocm_versions()}

        # Generate the Cartesian product matrix from the table
        rows = self._dict_cartesian_product(table)
        by_version = {row[0]: row for row in self.rocm_from_matrix}
        if not by_version or self.variant != VARIANT_ROCM:
            return rows
        stamped = []
        for row in rows:
            info = by_version.get(row.get("rocm-version"))
            if info is None:
                stamped.append(row)
                continue
            row = dict(row)
            # Docker image, GPU arch, and the torch install command come from
            # the test-infra matrix. Python is already rocm_from_matrix's
            # python_version via python_versions_override. The GPU runner is
            # chosen in host_machines(), not from the matrix.
            row["gpu-arch-version"] = info[0]
            row["container-image"] = info[2]
            row["installation"] = info[3]
            stamped.append(row)
        return stamped


def main():
    try:
        logging.info(f"Current working directory: {os.getcwd()}")
        configs = BuildConfigScheme.from_args()

        matrix = []
        for c in configs:
            matrix.extend(c.generate())

        print(json.dumps({"include": matrix}))

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
