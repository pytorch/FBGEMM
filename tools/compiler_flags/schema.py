# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Basic validation for portable build-data documents."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import cast


class SchemaError(ValueError):
    pass


def record(value: object, keys: Sequence[str]) -> Mapping[str, object]:
    if not isinstance(value, dict) or set(value) != set(keys):
        raise SchemaError(f"expected exactly these record fields: {', '.join(keys)}")
    return cast(Mapping[str, object], value)


def text(value: object) -> str:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise SchemaError("expected a nonempty string without NUL characters")
    return value


def choice(value: object, choices: Sequence[str]) -> str:
    result = text(value)
    if result not in choices:
        raise SchemaError(
            f"invalid value {result!r}; expected one of {', '.join(choices)}"
        )
    return result


def items(value: object) -> list[object]:
    if not isinstance(value, list):
        raise SchemaError("expected an array")
    return cast(list[object], value)


def unique_ids(rows: Sequence[Mapping[str, object]]) -> None:
    seen: set[str] = set()
    for row in rows:
        identifier = text(row.get("id"))
        if identifier in seen:
            raise SchemaError(f"duplicate id: {identifier}")
        seen.add(identifier)
