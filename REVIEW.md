# Review instructions for mkl_umath

Patched loops replace NumPy's own for every NumPy user in the process, so a wrong result is silent and global.

## Severity in this repository
- **Critical**: a patched loop returns a result stock NumPy does not (wrong value, NaN sign, -0.0, inf
  handling, dtype); an MKL VM call on non-contiguous memory, or with `n` above `MKL_INT_MAX` without the
  `CHUNKED_VML_*` macros; a refcount, free or NULL error in `_patch_numpy.pyx` or `ufuncsmodule.c` that can
  crash the interpreter; patching that cannot be restored or leaves `is_patched()` wrong; removing a
  precision or hardening flag from `meson.build`.
- **High**: a new MKL call in `mkl_umath_loops.c.src` without its `DISJOINT_OR_SAME` gate; a type signature in
  `generate_umath.py` with no matching NumPy loop (patching raises `RuntimeError`); a ufunc added in fewer
  than its four hand-kept lists; removal or rename of a public function, `__all__` entry, deprecated alias,
  meson option or `python -m mkl_umath` flag without a deprecation path or CHANGELOG note; a bug fix with
  no regression test; a `meson.build` change that breaks the GCC- or MSVC-syntax branch, drops a
  generated-source dependency, or a linker/rpath setting the installed package needs to import; a recipe
  or `pyproject.toml` change that lets the package install against a NumPy or runtime it was not built
  for; losing `freethreading_compatible=True` or `Py_MOD_GIL_NOT_USED`.
- **Medium**: a user-visible change with no `## [dev]` CHANGELOG entry with a gh-NNN link, or an entry in a
  released section; a test that does not reach the path it claims to cover; docs or AGENTS.md left untrue by the change (file,
  workflow, option or branch name, CI coverage).
- **Low (nit)**: at most 3 per review.

## Always check
1. Where MKL semantics differ from NumPy (C-style `v?Remainder` vs Python floor-mod) or the loop is slower
   than NumPy (`maximum`/`minimum`), the accepted fix is to drop the loop so NumPy's runs, not to
   approximate it.
2. A signature added to `generate_umath.py` needs a NumPy loop with the same signature for that ufunc on
   every platform (Windows `long` is 32-bit). A new ufunc needs all four hand-kept lists: the `defdict`
   entry, the loop and declaration in `mkl_umath_loops.{c,h}.src`, the docstring in
   `ufunc_docstrings_numpy2.py`, and the import and `__all__` entry in `__init__.py`.
3. Flag a bug fix whose test would pass without the fix or uses a size that misses the fixed path: 100
   elements for the fallback; above the threshold for MKL (`test_basic.py` uses 8193, or `10**5 + 1` for
   add/subtract/multiply). A new or changed threshold must still be crossed by those sizes. `np.allclose`
   does not check NaN sign or -0.0: test those explicitly.

## Do not report
- Formatting and lint that pre-commit or zizmor enforce: black, isort, flake8 (+docstrings, bugbear),
  clang-format, cython-lint, codespell, pylint `--errors-only`, shellcheck, gitleaks, actionlint,
  pretty-format-toml; action SHA pins and `persist-credentials`.
- "No tests added" on PRs that only change CI, workflows, config, benchmarks or docs.
- Guesses about why the Intel-internal `CI` status failed when its log is not visible; say it is
  unavailable.
- On Dependabot or pre-commit bumps, anything but a concrete problem the bump causes (a failing job, a hook
  that now rewrites or rejects files).

## Evidence bar
- For numerical claims, name the ufunc, dtype, input (e.g. `+NaN`, `-0.0`, size 100 vs 8193) and the result
  stock NumPy gives.
- For a build or packaging claim, name the compiler branch (GCC or MSVC syntax) or platform affected.
