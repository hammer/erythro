"""Create a Rill training recipe with the four grouped projection bindings."""

import argparse
import json
from pathlib import Path


def bindings(library):
    return [
        dict(
            symbol=op + suffix,
            ffi=dict(
                platform="cuda",
                library=str(library.resolve()),
                handler="erythro_group" + suffix,
            ),
        )
        for op in ("expert_expand", "expert_contract")
        for suffix in ("", "_vjp")
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("recipe", type=Path)
    args = parser.parse_args()
    recipe = json.loads(args.recipe.read_text())
    config = recipe["training"]
    config["linked_experts"] = True
    config.setdefault("kernels", []).extend(bindings(args.library))
    print(json.dumps(recipe))


if __name__ == "__main__":
    main()
