"""Link JAX-lowered functions to typed Blood declarations before XLA compilation."""

from jax._src.interpreters import mlir
from jaxlib.mlir import ir

from host import bytecode


def link_module(spec, functions):
    """Bind a mapping of symbol names to JAX Lowered functions in a fresh module."""
    with mlir.make_ir_context(), ir.Location.unknown():
        module = ir.Module.parse(spec["mlir"])
        return bind_kernels(spec, module, functions)


def bind_kernels(spec, module, functions):
    """Bind functions after inspecting optional declarations in an open module."""
    for name, lowered in functions.items():
        merge_kernel(module, name, lowered)
    if not module.operation.verify():
        raise ValueError("invalid linked module")
    linked = spec | {"mlir": bytecode(module)}
    missing = {
        decl["symbol"] for decl in linked.pop("declarations", [])
    } - functions.keys()
    if missing:
        raise ValueError(f"unresolved kernel declarations {sorted(missing)}")
    return linked


def merge_kernel(module, name, lowered):
    """Replace a typed declaration. Share only the identical named device mesh."""
    kernel = ir.Module.parse(bytecode(lowered.compiler_ir("stablehlo")))
    symbols = ir.SymbolTable(module.operation)
    if name not in symbols:
        raise ValueError(f"unknown kernel declaration {name}")
    declaration = symbols[name]
    if declaration.operation.name != "func.func" or len(declaration.regions[0].blocks):
        raise ValueError(f"{name} is already defined")
    function = ir.SymbolTable(kernel.operation)["main"]
    if function.attributes["function_type"] != declaration.attributes["function_type"]:
        raise TypeError(f"kernel signature differs at {name}")
    declaration.erase()
    for op in list(kernel.body.operations):
        if op.operation.name != "sdy.mesh":
            continue
        symbol = op.sym_name.value
        if symbol in symbols:
            if symbols[symbol].attributes["mesh"] != op.attributes["mesh"]:
                raise ValueError("incompatible meshes")
            op.operation.erase()
        else:
            module.body.append(op)
    if mlir.merge_mlir_modules(module, name, kernel) != name:
        raise ValueError(f"duplicate linked function {name}")
