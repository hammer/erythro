#!/usr/bin/env bash
# Build and run a new package with just the Erythro graph and runtime library.
set -euo pipefail

root=$(cd -- "$(dirname -- "$0")/../.." && pwd -P)
plugin=$(realpath -- "${1:?usage: check_core.sh PJRT_DIR}")
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
git init -q "$scratch"
cd "$scratch"
mkdir core pjrt pure plugins
cp "$root"/core/*.blood core/
cp "$root"/pjrt/*.blood pjrt/
cat > workspace.blood <<'EOF'
Workspace { members: [".", "pure", "core", "pjrt"] }
EOF
cat > pure/package.blood <<'EOF'
Package {
    name: "pure_trace"
    deps: [Dep { name: "erythro_core" }]
}
EOF
cat > pure/trace_test.blood <<'EOF'
namespace pure_trace

test "pure erythro_core traces and lowers without FFI" {
    let a = provide { erythro.Trace.Local } {
        let x = erythro.input("x", [2], .F32)
        let dx = erythro.grad(x.mul(x).total(), [x])[0]
        erythro.freeze([dx.named("gradient")]).lower()
    }
    assert a.mlir.contains("stablehlo.multiply")
}
EOF
cat > package.blood <<'EOF'
Package {
    name: "square"
    entry: "square.main"
    deps: [Dep { name: "erythro_core" }, Dep { name: "erythro_pjrt", allow_ffi: true }]
    ffi: Ffi { symbols: ["@indirect"] }
}
EOF
cat > main.blood <<'EOF'
namespace square

pub fn main() needs { std.sys.Env, std.sys.Stdio } fails { erythro.PjrtError, std.Malformed } {
    provide { std.mem.Arena, std.Unsafe, erythro.PjrtLib } {
        let directory = std.sys.Env.arg(0) ?? ""
        let client = erythro.open_pjrt(directory)?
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

        // Round-trip dense and strided rows over two logical devices. Use
        // independent byte widths to catch element-count or dtype mixups.
        let mesh = erythro.open_cpu_mesh(directory, 2)?
        defer erythro.close_pjrt(move mesh)
        let shape: Vec<u64> = [2, 4, 3]
        for dtype in ["f32", "i32", "i64", "ui32", "ui8", "i1", "bf16", "f8E4M3FN", "f8E8M0FNU"] {
            let bytes = match dtype {
                "f32" | "i32" | "ui32" => 96u64
                "i64" => 192u64
                "bf16" => 48u64
                _ => 24u64
            }
            let data = [if dtype == "i1" { ((i / 3) % 2).to_u8() } else { (i + 1).to_u8() } for i in 0..bytes]
            for axis in [-1i64, 0i64, 1i64] {
                let id = mesh.put_bytes(shape, data, axis, dtype)?
                assert mesh.matches_buffer(id, dtype, shape)
                assert !mesh.matches_buffer(id, dtype, [4, 2, 3])
                assert mesh.read_bytes(id, shape, dtype)? == data
            }
            let uneven = try {
                let _ = mesh.put_bytes(shape, data, 2, dtype)?
                false
            } catch {
                erythro.PjrtError.InvalidFeed => true
                _ => ?
            }
            assert uneven
        }
    }
}
EOF
blood check
blood test
blood build --release
ln -s -- "$plugin/pjrt_cpu.so" plugins/pjrt_cpu.so
env -i PATH=/nonexistent ./square "$PWD/plugins"
