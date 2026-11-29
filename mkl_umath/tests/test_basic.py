# Copyright (c) 2019, Intel Corporation
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
#     * Redistributions of source code must retain the above copyright notice,
#       this list of conditions and the following disclaimer.
#     * Redistributions in binary form must reproduce the above copyright
#       notice, this list of conditions and the following disclaimer in the
#       documentation and/or other materials provided with the distribution.
#     * Neither the name of Intel Corporation nor the names of its contributors
#       may be used to endorse or promote products derived from this software
#       without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import warnings

import numpy as np
import pytest

import mkl_umath
import mkl_umath._ufuncs as mu

np.random.seed(42)


def get_args(args_str, size, low, high):
    args = []
    a = np.random.uniform(low, high, size)
    b = np.random.uniform(low, high, size)
    for s in args_str:
        if s == "f":
            args.append(np.single(a))
        elif s == "d":
            args.append(np.double(a))
        elif s == "F":
            args.append(np.single(a) + np.single(b) * 1j)
        elif s == "D":
            args.append(np.double(a) + np.double(b) * 1j)
        elif s == "i":
            args.append(np.int_(np.random.randint(low=1, high=10)))
        elif s == "l":
            args.append(
                np.dtype("long").type(np.random.randint(low=1, high=10))
            )
        elif s == "q":
            args.append(np.int64(np.random.randint(low=1, high=10)))
        else:
            raise ValueError("Unexpected type specified!")
    return tuple(args)


umaths = [i for i in dir(mu) if isinstance(getattr(mu, i), np.ufunc)]

mkl_cases = {}
fall_back_cases = {}
for umath in umaths:
    _mkl_umath = getattr(mu, umath)
    types = _mkl_umath.types
    size_mkl = 8192 + 1
    for type_ in types:
        args_str = type_[: type_.find("->")]
        if umath in ["arccos", "arcsin", "arctanh"]:
            low = -1
            high = 1
        elif umath in ["log", "log10", "log1p", "log2", "power", "sqrt"]:
            low = 0
            high = 10
        elif umath == "arccosh":
            low = 1
            high = 10
        else:
            low = -10
            high = 10

        if umath in ["add", "subtract", "multiply"]:
            size_mkl = 10**5 + 1
        # when size > size_mkl, mkl is used (if supported),
        # otherwise it falls back on numpy algorithm
        args_mkl = get_args(args_str, size_mkl, low, high)
        args_fall_back = get_args(args_str, 100, low, high)
        mkl_cases[(umath, type_)] = args_mkl
        fall_back_cases[(umath, type_)] = args_fall_back

test_mkl = {**mkl_cases}
test_fall_back = {**fall_back_cases}


def get_id(val):
    return val.__str__()


@pytest.mark.parametrize("case", test_mkl, ids=get_id)
def test_mkl_umath(case):
    umath, _ = case
    args = test_mkl[case]
    _mkl_umath = getattr(mu, umath)
    np_umath = getattr(np, umath)

    mkl_res = _mkl_umath(*args)
    np_res = np_umath(*args)

    assert np.allclose(mkl_res, np_res), f"Results for '{umath}' do not match"


@pytest.mark.parametrize("case", test_fall_back, ids=get_id)
def test_fall_back_umath(case):
    umath, _ = case
    args = test_fall_back[case]
    _mkl_umath = getattr(mu, umath)
    np_umath = getattr(np, umath)

    mkl_res = _mkl_umath(*args)
    np_res = np_umath(*args)

    assert np.allclose(mkl_res, np_res), f"Results for '{umath}' do not match"


@pytest.mark.parametrize("func", ["add", "subtract", "multiply", "divide"])
@pytest.mark.parametrize("size", [10**5 + 1, 100])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_scalar(func, size, dtype):
    a = np.random.uniform(-10, 10, size).astype(dtype)

    # testing implementation in IS_BINARY_CONT_S1 branch
    mkl_res = getattr(mu, func)(a, 1.0)
    np_res = getattr(np, func)(a, 1.0)
    assert np.allclose(
        mkl_res, np_res
    ), f"Results for '{func}(array, scalar)' do not match"

    # testing implementation in IS_BINARY_CONT_S2 branch
    mkl_res = getattr(mu, func)(1.0, a)
    np_res = getattr(np, func)(1.0, a)
    assert np.allclose(
        mkl_res, np_res
    ), f"Results for '{func}(scalar, array)' do not match"


@pytest.mark.parametrize("func", ["add", "subtract", "multiply", "divide"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_strided(func, dtype):
    # testing implementation in rthe final else branch
    a = np.random.uniform(-10, 10, 100)[::2].astype(dtype)
    b = np.random.uniform(-10, 10, 100)[::2].astype(dtype)

    mkl_res = getattr(mu, func)(a, b)
    np_res = getattr(np, func)(a, b)
    assert np.allclose(
        mkl_res, np_res
    ), f"Results for '{func}[strided]' do not match"


@pytest.mark.parametrize(
    "func", ["add", "subtract", "multiply", "divide", "fmax", "fmin"]
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_reduce_float(func, dtype):
    # testing implementation in IS_BINARY_REDUCE branch
    a = np.random.uniform(-10, 10, 50).astype(dtype)
    mkl_func = getattr(mu, func)
    np_func = getattr(np, func)

    mkl_res = mkl_func.reduce(a)
    np_res = np_func.reduce(a)
    assert np.allclose(
        mkl_res, np_res
    ), f"Results for '{func}[reduce]' do not match"


@pytest.mark.parametrize("func", ["add", "subtract"])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_reduce_complex(func, dtype):
    # testing implementation in IS_BINARY_REDUCE branch
    a = np.random.uniform(-10, 10, 100) + 1j * np.random.uniform(-10, 10, 100)
    a = a.astype(dtype)
    mkl_func = getattr(mu, func)
    np_func = getattr(np, func)

    mkl_res = mkl_func.reduce(a)
    np_res = np_func.reduce(a)
    assert np.allclose(
        mkl_res, np_res
    ), f"Results for '{func}[reduce]' do not match"


@pytest.mark.parametrize("size", [100, 8192 + 1])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_absolute_nan_signbit(size, dtype):
    # size 100 takes the fallback loop, 8193 takes MKL's vAbs
    for nan in (np.nan, -np.nan):
        a = np.full(size, nan, dtype=dtype)
        sign = "-" if np.signbit(nan) else "+"
        assert not np.signbit(mu.absolute(a)).any(), (
            f"absolute({sign}nan) must be +nan for "
            f"{dtype.__name__} at size {size}"
        )


_power_specials = [0.0, -0.0, 0.5, -0.5, 1.0, -1.0, 1.5, -1.5, 2.0, -2.0]
_power_specials += [3.0, -3.0, 1e-30, 1e30, np.inf, -np.inf, np.nan]


def _assert_power_equal(mkl_res, np_res):
    # MKL may differ from libm by 1 ULP, also for subnormal results (NumPy on
    # Windows returns 0 for float32 1e-30 ** 1.5), special values must match
    # exactly
    one = np_res.dtype.type(1)
    eps, tiny = np.spacing(one), np.nextafter(0 * one, one)
    np.testing.assert_allclose(
        mkl_res, np_res, rtol=2 * eps, atol=tiny, equal_nan=True
    )
    assert (np.signbit(mkl_res) == np.signbit(np_res))[~np.isnan(np_res)].all()


def _power_warnings(func, *args):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        func(*args)
    return sorted(str(x.message).split(" encountered")[0] for x in w)


@pytest.mark.parametrize("size", [100, 8192 + 1])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_power_special_values(size, dtype):
    # size 100 takes the fallback loop, 8193 takes MKL's v?Pow and v?PowI
    specials = np.array(_power_specials, dtype=dtype)
    x, y = (a.ravel() for a in np.meshgrid(specials, specials))
    with np.errstate(all="ignore"):
        x = np.resize(x, max(size, x.size))
        y = np.resize(y, max(size, y.size))
        _assert_power_equal(mu.power(x, y), np.power(x, y))
        for e in specials:
            _assert_power_equal(mu.power(x, e), np.power(x, e))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("exponent", [None, 2.5, 1.5, -0.5])
def test_power_inplace(dtype, exponent):
    x = np.random.uniform(0, 10, 10**5 + 1).astype(dtype)
    y = np.random.uniform(-3, 3, 10**5 + 1).astype(dtype)
    if exponent is not None:
        y = dtype(exponent)
    np_res = np.power(x, y)

    mkl_res = x.copy()
    mu.power(mkl_res, y, out=mkl_res)
    _assert_power_equal(mkl_res, np_res)
    if exponent is None:
        mkl_res = y.copy()
        mu.power(x, mkl_res, out=mkl_res)
        _assert_power_equal(mkl_res, np_res)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "base, exponent, expected",
    [
        (2.0, 1.5, []),
        (-1.0, 1.5, ["invalid value"]),
        (0.0, -1.0, ["divide by zero"]),
        (-0.0, -0.5, ["divide by zero"]),
        (1e30, 20.0, ["overflow"]),
        # C99 allows, but does not require, divide by zero here
        (0.0, -np.inf, []),
    ],
)
@pytest.mark.parametrize("pos", [0, -1])
def test_power_warnings(dtype, base, exponent, expected, pos):
    # The flags C99 requires, as glibc raises them. They are spelled out since
    # NumPy's own loops do not raise them the same way on every CPU. MKL raises
    # spurious flags for some of these, and flags raised in its worker threads
    # (for the element at the end) never reach the caller.
    x = np.full(10**6, 2.0, dtype=dtype)
    y = np.full(10**6, 1.5, dtype=dtype)
    x[pos], y[pos] = base, exponent
    for args in ((x, y), (x, y[pos])):
        got = _power_warnings(mu.power, *args)
        assert got == expected, f"power{(base, exponent)} warned {got}"


@pytest.mark.parametrize("func", umaths)
def test_docstring(func):
    # the ufunc must carry the docstring text, not the name of its C macro
    doc = getattr(mu, func).__doc__
    assert "DOC_" not in doc, f"'{func}' docstring is an unexpanded macro"
    assert "Parameters" in doc, f"'{func}' docstring is missing its body"


@pytest.mark.parametrize("func", umaths)
def test_exported(func):
    # every ufunc of _ufuncs is part of the public API
    assert func in mkl_umath.__all__, f"'{func}' is missing from __all__"
    assert getattr(mkl_umath, func, None) is getattr(mu, func)
