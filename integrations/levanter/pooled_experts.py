"""Static, differentiable all-to-all dispatch for Blood's routed expert block."""

import math

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P


def _slots(group, count, capacity):
    """Rank within each group in input order. Use an out-of-range slot for drops."""
    # The sentinel group at count represents padding received from a peer.
    order = jnp.argsort(group, stable=True)
    index = jnp.arange(group.size, dtype=jnp.int32)
    start = jnp.full(count + 1, group.size, jnp.int32).at[group[order]].min(index)
    rank = jnp.zeros_like(index).at[order].set(index) - start[group]
    return jnp.where(
        (group < count) & (rank < capacity), group * capacity + rank, count * capacity
    )


def _exchange(rows):
    return jax.lax.all_to_all(rows, "expert", split_axis=0, concat_axis=0)


def _pack(rows, slots, count, capacity):
    size = (count * capacity, rows.shape[-1])
    packed = jnp.zeros(size, rows.dtype).at[slots].add(rows, mode="drop")
    return packed.reshape(count, capacity, -1)


def _unpack(rows, slots):
    return rows.reshape(-1, rows.shape[-1]).at[slots].get(mode="fill", fill_value=0)


def pooled_bank(mesh, capacity_factor, activation):
    """Shard tokens and experts together. Only activations and expert IDs travel."""
    devices = mesh.size

    @jax.shard_map(
        mesh=mesh,
        in_specs=(P("expert"),) * 5,
        out_specs=(P("expert"), P()),
    )
    def bank(x, routes, weights, gate_up, down):
        experts = gate_up.shape[0]
        tokens, k = routes.shape
        width = x.shape[-1]
        # A sender has only tokens * k assignments. Top-k never selects the
        # same expert twice per token, so an expert sees at most all tokens.
        demand = capacity_factor * tokens * k
        pool = max(1, math.ceil(min(demand / devices, tokens * k)))
        capacity = max(1, math.ceil(min(demand / experts, tokens * devices)))
        if max(devices * pool, experts * capacity) >= 2**31:
            raise ValueError("expert buffers exceed the i32 slot index range")

        # Each sender fills its pool for each destination in token, top-k order.
        ids = routes.reshape(-1)
        sender = _slots(ids // experts, devices, pool)
        header = jnp.full(devices * pool, experts, jnp.int32)
        header = header.at[sender].set(ids % experts, mode="drop")
        # Transposing the broadcast sums all route gradients into each input.
        # Accumulate in FP32 even when the wire format is BF16.
        copies = jnp.repeat(x.astype(jnp.float32), k, axis=0).astype(x.dtype)
        packed = _pack(copies, sender, devices, pool)

        # Visit a given pool position on all senders before moving to the next.
        # This prevents an overloaded expert from preferring one entire sender.
        incoming = _exchange(header.reshape(devices, pool)).T.reshape(-1)
        rows = _exchange(packed).swapaxes(0, 1).reshape(-1, width)
        receiver = _slots(incoming, experts, capacity)
        inputs = _pack(rows, receiver, experts, capacity)
        kept = jnp.sum(receiver < experts * capacity, dtype=jnp.int32)
        dropped = devices * tokens * k - jax.lax.psum(kept, "expert")

        hidden = inputs @ gate_up
        if activation == "swiglu":
            gate, up = jnp.split(hidden, 2, axis=-1)
            hidden = jax.nn.silu(gate) * up
        else:
            hidden = jax.nn.relu(hidden) ** 2
        results = _unpack(hidden @ down, receiver)
        returned = _exchange(results.reshape(pool, devices, width).swapaxes(0, 1))
        values = _unpack(returned, sender).reshape(tokens, k, width)
        # Capacity applies after routing. Keep the original normalized weights.
        combined = (values.astype(jnp.float32) * weights[..., None]).sum(axis=1)
        return combined.astype(x.dtype), dropped

    return bank
