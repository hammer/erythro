#!/usr/bin/env bash
# Build and run a new package with just the Erythro graph and runtime library.
set -euo pipefail

root=$(cd -- "$(dirname -- "$0")" && pwd -P)
plugin=$(realpath -- "${1:?usage: check_core.sh PJRT_DIR}")
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
git init -q "$scratch"
cd "$scratch"
mkdir core
cp "$root"/core/*.blood core/
cat > workspace.blood <<'EOF'
Workspace { members: [".", "core"] }
EOF
cat > package.blood <<'EOF'
Package {
    name: "square"
    entry: "square.main"
    deps: [Dep { name: "erythro_core", allow_ffi: true }]
    ffi: Ffi { symbols: ["@indirect"] }
}
EOF
cat > main.blood <<'EOF'
namespace square

pub fn main() needs { std.sys.Env, std.sys.Stdio } fails { erythro.PjrtError, std.Malformed } {
    provide { std.mem.Arena, std.Unsafe, erythro.PjrtLib } {
        let client = erythro.open_pjrt(std.sys.Env.arg(0) ?? "")?
        defer erythro.close_pjrt(move client)
        let program = provide { erythro.Trace.Local } {
            let x = erythro.input("x", [2], .F32)
            let dx = erythro.grad(x.mul(x).total(), [x])[0]
            client.prepare(erythro.freeze([dx.named("gradient")]).lower())?
        }
        let feed: Map<str, u64> = Map.new()
        feed.insert("x", client.put_f32([2], [3.0, -2.0])?)
        let result = client.execute(program, feed)?
        assert client.read_f32(erythro.get_buffer(result, "gradient")?, [2])? == [6.0, -4.0]
    }
}
EOF
blood check
blood test
blood build --release
./square "$plugin"
