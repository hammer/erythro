"""Bind a replacement embedding derivative without Marin or Grug."""

import json
import unittest

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np

from host import Runtime, emit, load_module
from linker import link_module


class LinkTests(unittest.TestCase):
    def test_independent_embedding_derivative(self):
        spec = json.loads(
            emit(
                "embedding-vjp", '{"model":{"width":4,"vocab":8,"batch":1,"length":3}}'
            )
        )
        ids = np.asarray([[2, 5, 2]], np.int32)
        cot = np.arange(12, dtype=ml_dtypes.bfloat16).reshape(1, 3, 4)

        @jax.jit
        def scatter(indices, gradients):
            return (
                jnp.zeros((8, 4), jnp.float32)
                .at[indices]
                .add(gradients.astype(jnp.float32))
                .astype(gradients.dtype)
            )

        linked = link_module(spec, {"embedding_vjp": scatter.lower(ids, cot)})
        with self.assertRaisesRegex(ValueError, "embedding_vjp"):
            link_module(spec, {})
        self.assertNotIn("declarations", linked)
        step = load_module(linked, Runtime())
        table = np.ones((8, 4), dtype=cot.dtype)
        result = step(dict(tokens=ids, hidden=cot, table=table))
        expected = np.zeros_like(table)
        np.add.at(expected, ids, cot)
        np.testing.assert_array_equal(result["dw"], expected)
        with self.assertRaisesRegex(TypeError, "embedding_vjp"):
            link_module(
                spec, {"embedding_vjp": scatter.lower(ids, cot.astype(np.float32))}
            )
