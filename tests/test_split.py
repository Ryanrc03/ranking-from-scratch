import polars as pl

from kurec.split import SPLIT_CODES, split_expr


def test_split_codes_are_stable():
    assert SPLIT_CODES == {"train": 0, "valid": 1, "test": 2, "random": 3}


def test_split_by_date_then_random_overrides(tiny_log):
    out = tiny_log.with_columns(split_expr())
    assert out["split"].to_list() == [0, 0, 1, 2, 2, 3]
    assert out["split"].dtype == pl.UInt8
