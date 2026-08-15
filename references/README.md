# References

`run4_cpp_runtime/` is the archived predecessor native runtime kept as an
implementation reference for protocol handling, public state, tactical
resolution, SIMD dispatch, SHA-256, parity, and benchmarking.

It is not an LG-45 actor. Its model is a patch-only FP16-on-disk design that
dequantizes and repacks FP32 weights, and several checks hard-code the old
4,920,276-parameter shape. Reuse the infrastructure ideas; rewrite the model,
q8 format, packed kernels, exporter, and parameter/MAC validation.
