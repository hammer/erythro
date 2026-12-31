"""Exchange a dense AdamW training segment with Grug using device arrays."""

import dataclasses

import jax
import jax.numpy as jnp
import optax

import belay


def state_projection(params, scan):
    """Invert the dense parameter permutation by transposing its linear map."""

    def project(model):
        return belay.named(model, scan)

    names = tuple(jax.eval_shape(project, params))

    def inverse(model, values):
        cotangent = jax.tree.map(
            lambda x, ref: jax.sharding.reshard(x, jax.typeof(ref).sharding),
            values,
            project(model),
        )
        return jax.linear_transpose(project, model)(cotangent)[0]

    return names, jax.jit(
        inverse, out_shardings=jax.tree.map(lambda x: x.sharding, params)
    )


class ResidentStep:
    """Keep the compiled Blood layout between updates and consume donated buffers."""

    def __init__(self, step, microbatches):
        self.step = step
        self.microbatches = microbatches
        self.slots = {p.name: i for i, p in enumerate(step.inputs)}
        self.updates = [
            (self.slots[p.name], i)
            for i, p in enumerate(step.outputs)
            if p.name in self.slots
        ]

    def place(self, weights, first):
        return self.step.place(weights | belay.batch_inputs(first, self.microbatches))

    def run(self, args, batches):
        """Consume the resident buffers. The first batch must match place()."""
        if not batches:
            raise ValueError("a segment needs at least one batch")
        for i, batch in enumerate(batches):
            if i:
                for index, buf in belay.place_batch(
                    batch, self.microbatches, self.slots, self.step
                ):
                    args[index] = buf
            result = self.step.execute(args)
            for slot, index in self.updates:
                args[slot] = result[index]
        return {
            port.name: value
            for port, value in zip(self.step.outputs, result, strict=True)
        }


class AdamSegment:
    """Advance the pinned dense Grug AdamW state through a compiled Blood step."""

    def __init__(self, step, options, template):
        if options.optimizer != "adamw" or options.runtime_scale:
            raise ValueError("requires dense AdamW with a static scale")
        state = template.opt_state
        if not isinstance(state.inner_state[1], optax.ScaleByAdamState) or set(
            state.hyperparams
        ) != {"learning_rate"}:
            raise ValueError("expected the pinned Grug AdamW state")
        scan = options.scan_layers
        self.resident = ResidentStep(step, options.microbatches)
        self.pack = jax.jit(lambda s: belay.named_state(s, scan))
        names, restore = state_projection(template.params, scan)

        def unpack(previous, values):
            def bank(prefix, model):
                return restore(model, {name: values[prefix + name] for name in names})

            count = values["step"].astype(jnp.int32)
            opt = previous.opt_state
            inner = list(opt.inner_state)
            adam = inner[1]
            inner[1] = adam._replace(
                count=count, mu=bank("mu/", adam.mu), nu=bank("nu/", adam.nu)
            )
            schedule = opt.hyperparams_states["learning_rate"]._replace(count=count)
            opt = opt._replace(
                count=count,
                inner_state=tuple(inner),
                hyperparams={"learning_rate": values["lr"]},
                hyperparams_states={"learning_rate": schedule},
            )
            return dataclasses.replace(
                previous, step=count, params=bank("", previous.params), opt_state=opt
            )

        self.unpack = jax.jit(
            unpack, out_shardings=jax.tree.map(lambda x: x.sharding, template)
        )

    def __call__(self, state, batches):
        """Return a Grug-compatible state plus the final loss, rate and gradient norm."""
        if not batches:
            raise ValueError("a segment needs at least one batch")
        weights = self.pack(state)
        args = self.resident.place(weights, batches[0])
        result = self.resident.run(args, batches)
        return self.unpack(state, result), {
            k: result[k] for k in ("loss", "lr", "grad_norm")
        }
