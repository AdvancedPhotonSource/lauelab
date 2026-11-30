# Changelog

## 0.2.0

First release on PyPI, with a binary wheel for Linux x86-64.

The native CPU code no longer requires GSL. Peak fits use MINPACK's Levenberg–Marquardt routines. Fitted values differ from pre-0.2.0 builds at the rounding level. Reconstruction and orientation refinement results are unchanged. See [Numerical solvers in the native code](https://advancedphotonsource.github.io/lauelab/development/index.html#numerical-solvers-in-the-native-code).
