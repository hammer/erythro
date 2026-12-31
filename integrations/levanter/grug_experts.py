"""Optional Marin adapter for the expert bank and its distributed derivative."""

from levanter.grug.grug_moe import moe_mlp
from levanter.utils.activation import ActivationFunctionEnum


def grug_bank(mesh, implementation, capacity_factor, activation):
    nonlinearity = {
        "swiglu": ActivationFunctionEnum.silu,
        "relu2": ActivationFunctionEnum.relu2,
    }[activation]

    def bank(inputs, routes, scales, up_proj, down_proj):
        y, counts = moe_mlp(
            inputs,
            routes,
            scales,
            up_proj,
            down_proj,
            implementation=implementation,
            activation=nonlinearity,
            mesh=mesh.abstract_mesh,
            capacity_factor=capacity_factor,
            pooled_transport_capacity_factor=capacity_factor,
            report_capacity_overflow=True,
        )
        return y, counts.dropped

    return bank
