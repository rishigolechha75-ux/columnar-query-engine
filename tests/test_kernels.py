import numpy as np

from qengine.types import Column, DType, dictionary_encode, unify_dictionaries
from qengine.vector.kernels import (JoinKeyEncoder, factorize, first_index_per_group, group_ids,
                                    join_pairs)


def dict_col(items):
    plain = Column.from_pylist(DType.STR, items)
    codes, d = dictionary_encode(plain.values)
    return Column(DType.STR, codes, plain.valid, d)


def test_factorize_orders_values_and_puts_nulls_last():
    c = Column.from_pylist(DType.INT, [30, None, 10, 30, 20])
    codes, k = factorize(c)
    assert k == 3 and codes.tolist() == [2, 3, 0, 2, 1]


def test_factorize_wide_int_range_falls_back_to_sort():
    c = Column(DType.INT, np.array([10**15, -(10**15), 7], dtype=np.int64))
    codes, k = factorize(c)
    assert k == 3 and codes.tolist() == [2, 0, 1]


def test_factorize_dictionary_column_uses_string_order():
    c = dict_col(["b", "a", None, "c", "a"])
    codes, k = factorize(c)
    assert k == 3 and codes.tolist() == [1, 0, 3, 2, 0]


def test_unify_dictionaries_and_concat():
    a, b = dict_col(["x", "y"]), dict_col(["z", "x", None])
    d, codes = unify_dictionaries([a, b])
    assert {"x", "y", "z"} <= set(d.tolist()) and d.tolist() == sorted(set(d.tolist()))
    assert [d[c] for c in codes[0]] == ["x", "y"] and d[codes[1][0]] == "z"
    cat = Column.concat(DType.STR, [a, b])
    assert cat.to_pylist() == ["x", "y", "z", "x", None]
    assert cat.dictionary is not None


def test_concat_mixed_plain_and_dictionary():
    cat = Column.concat(DType.STR, [dict_col(["a"]), Column.from_pylist(DType.STR, ["b", None])])
    assert cat.dictionary is None and cat.to_pylist() == ["a", "b", None]


def test_group_ids_multi_column():
    a = Column.from_pylist(DType.INT, [1, 1, 2, None, 1])
    b = dict_col(["x", "y", "x", "x", "x"])
    gid, n = group_ids([a, b], 5)
    assert n == 4
    assert gid[0] == gid[4] and len({gid[0], gid[1], gid[2], gid[3]}) == 4
    first = first_index_per_group(gid, n)
    assert sorted(first.tolist()) == [0, 1, 2, 3]


def test_join_pairs_with_duplicates_and_misses():
    build = np.array([5, 3, 5, 9], dtype=np.int64)
    probe = np.array([5, 1, 9, -1, 3], dtype=np.int64)
    pi, bi = join_pairs(build, probe)
    pairs = sorted(zip(pi.tolist(), bi.tolist()))
    assert pairs == [(0, 0), (0, 2), (2, 3), (4, 1)]


def test_join_key_encoder_nulls_never_match_and_dictionary_probe():
    build = [dict_col(["a", "b", None])]
    enc = JoinKeyEncoder(build)
    assert enc.build_codes[2] == -1
    probe = enc.encode([dict_col(["b", "zz", None, "a"])])
    assert probe[1] == -1 and probe[2] == -1
    assert probe[0] == enc.build_codes[1] and probe[3] == enc.build_codes[0]


def test_full_string_column_is_dictionary_encoded():
    c = Column.full(DType.STR, "k", 3)
    assert c.dictionary is not None and c.to_pylist() == ["k", "k", "k"]
    assert Column.full(DType.STR, None, 2).to_pylist() == [None, None]
