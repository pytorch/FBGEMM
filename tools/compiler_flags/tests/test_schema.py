# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import unittest

from ..schema import choice, items, record, SchemaError, text, unique_ids


class SchemaTest(unittest.TestCase):
    def test_closed_records_reject_typo_and_missing_field(self) -> None:
        with self.assertRaisesRegex(SchemaError, "exactly"):
            record({"fronted": "clang"}, ("frontend",))
        with self.assertRaisesRegex(SchemaError, "exactly"):
            record({"frontend": "clang", "extra": True}, ("frontend",))

    def test_duplicate_identifiers(self) -> None:
        with self.assertRaisesRegex(SchemaError, "duplicate id: shortening"):
            unique_ids([{"id": "shortening"}, {"id": "shortening"}])

    def test_missing_and_invalid_identifiers_raise_schema_errors(self) -> None:
        for row in ({}, {"id": None}, {"id": True}, {"id": 1}, {"id": ""}):
            with self.subTest(row=row), self.assertRaises(SchemaError):
                unique_ids([row])

    def test_invalid_text(self) -> None:
        for value in (None, True, 1, "", "nul\x00value"):
            with self.subTest(value=value), self.assertRaises(SchemaError):
                text(value)
        self.assertEqual("-Wall", text("-Wall"))

    def test_closed_choices(self) -> None:
        self.assertEqual("cmake", choice("cmake", ("buck", "cmake")))
        with self.assertRaisesRegex(SchemaError, "invalid value"):
            choice("cmkae", ("buck", "cmake"))

    def test_array_values(self) -> None:
        self.assertEqual(["-Wall", "-Wall"], items(["-Wall", "-Wall"]))
        for value in (None, True, "-Wall", ("-Wall",), {"flag": "-Wall"}):
            with self.subTest(value=value), self.assertRaises(SchemaError):
                items(value)
