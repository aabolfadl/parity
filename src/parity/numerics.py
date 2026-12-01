"""Comparing floats exactly: bit patterns and units in the last place (ULP).

The reference path uses these to check that the reference agrees with itself; the comparator
uses them to measure how far a served score is from the reference.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray


def bitwise_differences(a: NDArray[Any], b: NDArray[Any]) -> int:
    """Rows whose values differ in any bit (NaN equals NaN with the same payload)."""
    if a.dtype != b.dtype or a.shape != b.shape:
        raise ValueError("arrays must share dtype and shape")
    uint = {2: np.uint16, 4: np.uint32, 8: np.uint64}[a.dtype.itemsize]
    av = np.ascontiguousarray(a).view(uint).reshape(a.shape[0], -1)
    bv = np.ascontiguousarray(b).view(uint).reshape(b.shape[0], -1)
    return int((av != bv).any(axis=1).sum())


def ulp_distance(a: NDArray[np.floating[Any]], b: NDArray[np.floating[Any]]) -> NDArray[np.int64]:
    """Distance in units in the last place: how many representable floats lie between a and b.

    Both arrays must share a float dtype. Uses the standard trick of mapping each float's bit
    pattern to an integer that increases monotonically with the float's value.
    """
    if a.dtype != b.dtype or a.dtype.kind != "f":
        raise ValueError("arrays must share a float dtype")
    itype = {4: np.int32, 8: np.int64}[a.dtype.itemsize]
    lowest = np.iinfo(itype).min

    def ordered(x: NDArray[Any]) -> NDArray[np.int64]:
        i = np.ascontiguousarray(x).view(itype).astype(np.int64)
        return np.where(i < 0, lowest - i, i)

    return np.abs(ordered(a) - ordered(b))
