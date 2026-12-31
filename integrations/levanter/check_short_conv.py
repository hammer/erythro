"""Check packed causal taps against Marin's pinned short_conv_reference."""

import jax
import jax.numpy as jnp
import numpy as np
from levanter.kernels.pallas.short_conv import short_conv_reference

from host import jit


def compare(weight, x, segments, cot):
    y, pullback = jax.vjp(lambda w, z: short_conv_reference(w, z, segments), weight, x)
    dw, dx = pullback(cot)
    return dict(y=y, dx=dx, dw=dw)


def main():
    reference = jax.jit(compare, compiler_options={"xla_allow_excess_precision": False})
    segments = np.array([[0, 0, 1, 2, 2, 2, 3], [1, 1, 1, 1, 1, 1, 1]], np.int32)
    for program, dtype in (("sconv", jnp.float32), ("sconv-bf16", jnp.bfloat16)):
        model = jit(program, strict=True)
        for seed in range(32):
            rng = np.random.default_rng(seed)
            data = {
                p.name: segments
                if p.name == "segments"
                else rng.normal(size=p.shape).astype(dtype)
                for p in model.inputs
            }
            actual, expected = model(data), reference(**data)
            for name, value in expected.items():
                np.testing.assert_array_equal(
                    actual[name], value, err_msg=f"{program} {seed=} {name}"
                )
        print(f"{program} matched Levanter on 32 packed forward and backward calls")


if __name__ == "__main__":
    main()
