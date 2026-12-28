"""Column evidence must identify layout cost, executed widths and padded-lane work."""
import unittest
from summarize_kernels import COLUMN_ARMS, validate
from test_kernels import fixture


def columns_fixture():
    records = fixture()
    records[0].update(arms=list(COLUMN_ARMS), column_float_bits=128, column_double_bits=256)
    names = dict(zip(("off", "current", "packed-query", "gather128", "sidecar"), COLUMN_ARMS))
    for row in records:
        if "arm" not in row:
            continue
        row["arm"] = names[row["arm"]]
        if row["kind"] == "build":
            column = row["arm"].startswith("columns-")
            row["stored_rows"] = 132 if column else 128 if row["arm"] == "sidecar" else 0
            row["map_bytes"] = 1024 if column else 0
            row["sidecar_payload_bytes"] = row["stored_rows"] * row["keys"] * 4
        if row["kind"] == "profile":
            row["physical_coordinates"] = row["coordinates"]
            if row["arm"] == "columns-simd":
                row["physical_coordinates"] += row["keys"]
    return records


class ColumnEvidenceTest(unittest.TestCase):
    def test_layout_and_padding_are_explicit(self):
        _, rows = validate(columns_fixture(), smoke=True, arms=COLUMN_ARMS)
        row = next(r for r in rows if r["keys"] == 4 and r["arm"] == "columns-simd")
        self.assertEqual(2112, row["sidecar_payload_bytes"])
        self.assertEqual(1024, row["map_bytes"])
        self.assertEqual(260, row["physical_coordinates"])

    def test_wrong_experiment_or_width_is_rejected(self):
        with self.assertRaises(ValueError):
            validate(columns_fixture(), smoke=True)
        for field, value in (("column_double_bits", 128), ("column_float_bits", 256),
                             ("arms", ["off", "current"])):
            records = columns_fixture()
            records[0][field] = value
            with self.assertRaises(ValueError):
                validate(records, smoke=True, arms=COLUMN_ARMS)

    def test_bad_map_or_padding_is_rejected(self):
        for field, value in (("map_bytes", 0), ("stored_rows", 127),
                             ("stored_rows", 130), ("stored_rows", 180),
                             ("sidecar_payload_bytes", 1)):
            records = columns_fixture()
            row = next(r for r in records if r["kind"] == "build" and r["arm"] == "columns-simd")
            row[field] = value
            with self.assertRaises(ValueError):
                validate(records, smoke=True, arms=COLUMN_ARMS)

    def test_physical_work_cannot_be_omitted_or_fabricated(self):
        for arm, delta in (("columns-scalar", 1), ("columns-simd", -1),
                           ("columns-simd", 100000), ("current", 1)):
            records = columns_fixture()
            row = next(r for r in records if r["kind"] == "profile" and r["arm"] == arm)
            row["physical_coordinates"] = row["coordinates"] + delta
            with self.assertRaises(ValueError):
                validate(records, smoke=True, arms=COLUMN_ARMS)


if __name__ == "__main__":
    unittest.main()
