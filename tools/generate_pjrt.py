"""Generate Linux x86-64 Blood bindings for the pinned PJRT C API."""

import argparse
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CALLS = (
    "Error_Destroy",
    "Error_Message",
    "Plugin_Initialize",
    "Client_Create",
    "Client_Destroy",
    "Client_PlatformName",
    "Client_ProcessIndex",
    "Client_PlatformVersion",
    "Client_Devices",
    "Client_AddressableDevices",
    "Client_Compile",
    "Client_BufferFromHostBuffer",
    "Client_DmaMap",
    "Client_DmaUnmap",
    "Device_GetDescription",
    "DeviceDescription_Id",
    "DeviceDescription_Kind",
    "Device_MemoryStats",
    "LoadedExecutable_Execute",
    "LoadedExecutable_Destroy",
    "LoadedExecutable_AddressableDevices",
    "LoadedExecutable_GetExecutable",
    "Executable_NumOutputs",
    "Executable_Destroy",
    "Executable_Serialize",
    "Executable_DeserializeAndLoad",
    "Buffer_ToHostBuffer",
    "Buffer_Destroy",
    "Buffer_Dimensions",
    "Buffer_IsDeleted",
    "Buffer_ElementType",
    "Buffer_CopyToDevice",
    "Buffer_Device",
    "Event_Await",
    "Event_Destroy",
)
OPTIONAL = {
    "Device_MemoryStats",
    "Client_DmaMap",
    "Client_DmaUnmap",
    "Executable_Serialize",
    "Executable_DeserializeAndLoad",
}
RECORDS = ("Program", "NamedValue", "Buffer_MemoryLayout_Tiled", "FfiRegisterHandler")
WIDTH = {"bool": 1, "i32": 4, "u32": 4, "i64": 8, "u64": 8}
C_TYPES = {
    "PJRT_KeyValueGetCallback": "u64",
    "PJRT_KeyValuePutCallback": "u64",
    "PJRT_KeyValueTryGetCallback": "u64",
    "bool": "bool",
    "int": "i32",
    "size_t": "u64",
    "int64_t": "i64",
    "PJRT_Buffer_Type": "u32",
    "PJRT_NamedValue_Type": "u32",
    "PJRT_HostBufferSemantics": "u32",
}

# The FFI extension ships separately. Keep the prefix ending at registration
# from pjrt_c_api_ffi_extension.h at the XLA revision pinned by scripts/pjrt/pjrt_artifacts.sh.
FFI = """
struct PJRT_FfiRegisterHandler {
  size_t struct_size;
  const char* target_name;
  size_t target_name_size;
  void* handler;
  const char* platform_name;
  size_t platform_name_size;
  int traits;
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_FfiRegisterHandler, traits);
struct FfiExtension {
  PJRT_Extension_Base base;
  void (*type_register)();
  void (*user_data_add)();
  PJRT_Error* (*register_handler)(PJRT_FfiRegisterHandler*);
};
"""
# Execution options, tiled layouts and libc stat records are addressed in
# C-allocated storage. Logical PJRT sizes can exclude ABI padding.
SIZES = {
    "EXECUTE_ALLOCATION": "sizeof(PJRT_ExecuteOptions)",
    "EXECUTE_SIZE": "PJRT_ExecuteOptions_STRUCT_SIZE",
    "EXECUTE_NON_DONATABLE": "offsetof(PJRT_ExecuteOptions, non_donatable_input_indices)",
    "EXECUTE_NUM_NON_DONATABLE": "offsetof(PJRT_ExecuteOptions, num_non_donatable_input_indices)",
    "LAYOUT_ALLOCATION": "sizeof(PJRT_Buffer_MemoryLayout)",
    "LAYOUT_SIZE": "PJRT_Buffer_MemoryLayout_STRUCT_SIZE",
    "LAYOUT_TILED_OFFSET": "offsetof(PJRT_Buffer_MemoryLayout, tiled)",
    "LAYOUT_TYPE_OFFSET": "offsetof(PJRT_Buffer_MemoryLayout, type)",
    "STAT_ALLOCATION": "sizeof(struct stat)",
    **{
        f"STAT_{name.upper()}": f"offsetof(struct stat, st_{name})"
        for name in ("dev", "ino", "mode", "uid", "size")
    },
    "STAT_CTIM_SEC": "offsetof(struct stat, st_ctim.tv_sec)",
    "STAT_CTIM_NSEC": "offsetof(struct stat, st_ctim.tv_nsec)",
}
ENUMS = {
    "PJRT_NAMED_INT64": "PJRT_NamedValue_kInt64",
    "PJRT_NAMED_BOOL": "PJRT_NamedValue_kBool",
    "PJRT_HOST_DURING_CALL": "PJRT_HostBufferSemantics_kImmutableOnlyDuringCall",
    "PJRT_HOST_UNTIL_COMPLETE": "PJRT_HostBufferSemantics_kImmutableUntilTransferCompletes",
    "PJRT_LAYOUT_TILED": "PJRT_Buffer_MemoryLayout_Type_Tiled",
    **{
        f"PJRT_BUFFER_TYPE_{d}": f"PJRT_Buffer_Type_{d}"
        for d in "F32 S32 BF16 S64 U32 U8 PRED F8E4M3FN F8E8M0FNU".split()
    },
}
LOADER = """extern service PjrtLib {
    fn load(path: std.ffi.CStr, flags: i32) -> u64 = "dlopen"
    fn symbol(lib: u64, name: std.ffi.CStr) -> u64 = "dlsym"
    fn error() -> Option<std.ffi.CStr> = "dlerror"
    fn unload(lib: u64) -> i32 = "dlclose"
    fn allocate(count: u64, size: u64) -> u64 = "calloc"
    fn free(address: u64) = "free"
    fn aligned_alloc(alignment: u64, size: u64) -> u64 = "aligned_alloc"
    fn memcpy(dst: u64, src: u64, size: u64) -> u64 = "memcpy"
    fn copy_from_bytes(dst: u64, @ptr src: [u8], size: u64) -> u64 = "memcpy"
    fn copy_to_bytes(@ptr mut dst: [u8], src: u64, size: u64) -> u64 = "memcpy"
    fn copy_in_f32(dst: u64, @ptr src: [f32], size: u64) -> u64 = "memcpy"
    fn copy_in_i32(dst: u64, @ptr src: [i32], size: u64) -> u64 = "memcpy"
    fn copy_out_f32(@ptr mut dst: [f32], src: u64, size: u64) -> u64 = "memcpy"
    fn copy_out_i32(@ptr mut dst: [i32], src: u64, size: u64) -> u64 = "memcpy"
    fn env(name: std.ffi.CStr) -> Option<std.ffi.CStr> = "getenv"
    fn realpath(path: std.ffi.CStr, out: u64) -> Option<std.ffi.CStr> = "realpath"
    fn lstat(path: std.ffi.CStr, out: u64) -> i32 = "lstat"
    fn geteuid() -> u32 = "geteuid"
    fn mkdir(path: std.ffi.CStr, mode: u32) -> i32 = "mkdir"
    fn file_open(path: std.ffi.CStr, flags: i32, mode: u32) -> i32 = "open"
    fn file_close(fd: i32) -> i32 = "close"
    fn flock(fd: i32, op: i32) -> i32 = "flock"
    fn file_read(fd: i32, ptr: u64, size: u64) -> i64 = "read"
    fn file_write(fd: i32, ptr: u64, size: u64) -> i64 = "write"
    fn rename(from: std.ffi.CStr, to: std.ffi.CStr) -> i32 = "rename"
    fn unlink(path: std.ffi.CStr) -> i32 = "unlink"
    fn errno_location() -> u64 = "__errno_location"
    fn kv_server_start(bind_host: std.ffi.CStr, port: u32, mut actual_port: u32) -> u64 = "hemax_kv_server_start"
    fn kv_server_stop(handle: u64) = "hemax_kv_server_stop"
    fn kv_client_new(host: std.ffi.CStr, port: u32) -> u64 = "hemax_kv_client_new"
    fn kv_client_free(handle: u64) = "hemax_kv_client_free"
    fn kv_client_put(handle: u64, key: [u8], val: [u8]) -> i32 = "hemax_kv_client_put"
    fn kv_client_get(handle: u64, key: [u8], timeout_ms: i32, mut out_ptr: u64, mut out_len: u64) -> i32 = "hemax_kv_client_get"
    fn kv_client_try_get(handle: u64, key: [u8], mut out_ptr: u64, mut out_len: u64) -> i32 = "hemax_kv_client_try_get"
    fn kv_client_del(handle: u64, key: [u8]) -> i32 = "hemax_kv_client_del"
    fn kv_get_callback_ptr() -> u64 = "hemax_kv_get_callback_ptr"
    fn kv_try_get_callback_ptr() -> u64 = "hemax_kv_try_get_callback_ptr"
    fn kv_put_callback_ptr() -> u64 = "hemax_kv_put_callback_ptr"
    @indirect fn get_api(fp: u64) -> u64
    @indirect fn delete_serialized(fp: u64, payload: u64)
    @indirect fn sha256(fp: u64, ptr: u64, size: u64, @ptr mut out: [u8]) -> u64
    @indirect fn api_ffi_register_handler(fp: u64, mut args: RawFfiRegisterHandler) -> u64"""


def c_struct(name):
    return "PJRT_" + name + ("" if name in RECORDS else "_Args")


def fields(text, name):
    """Project the int64 union member used by cpu_device_count and reject unknown C types."""
    body = re.search(rf"struct {name}\s*\{{(.*?)\n\}};", text, re.S)[1]
    if name == "PJRT_NamedValue":
        body = re.sub(
            r"union\s*\{.*?(int64_t int64_value;).*?\};", r"\1", body, flags=re.S
        )
    for decl in body.split(";"):
        decl = " ".join(decl.split())
        if not decl:
            continue
        if decl.startswith("void (*serialized_executable_deleter)"):
            yield "serialized_executable_deleter", "u64"
            continue
        typ, field = decl.rsplit(" ", 1)
        yield field, "u64" if "*" in typ else C_TYPES[typ]


def layout(header):
    """Check the Blood record layout against the installed C header with clang."""
    text = re.sub(r"//.*", "", header.read_text()) + FFI
    checks = [
        "sizeof(void*) == 8",
        "sizeof(size_t) == 8",
        "sizeof(int) == 4",
        "offsetof(PJRT_Api, struct_size) == 0",
        "offsetof(PJRT_ExecuteOptions, struct_size) == 0",
        "offsetof(PJRT_Buffer_MemoryLayout, struct_size) == 0",
        "sizeof(PJRT_Buffer_MemoryLayout::type) == 4",
        "sizeof(PJRT_Extension_Base::type) == 4",
        "sizeof(decltype(PJRT_Api_Version::major_version)) == 4",
        "__is_same(decltype(PJRT_Executable_Serialize_Args::serialized_executable_deleter), void (*)(PJRT_SerializedExecutable*))",
        "sizeof(struct stat) == 144",
    ]
    values = {
        **SIZES,
        **ENUMS,
        "major": "PJRT_API_MAJOR",
        "minor": "PJRT_API_MINOR",
        "size": "PJRT_Api_STRUCT_SIZE",
        "major_off": "offsetof(PJRT_Api, pjrt_api_version.major_version)",
        "minor_off": "offsetof(PJRT_Api, pjrt_api_version.minor_version)",
        "extensions": "offsetof(PJRT_Api, extension_start)",
        "extension_kind": "offsetof(PJRT_Extension_Base, type)",
        "extension_next": "offsetof(PJRT_Extension_Base, next)",
        "extension_size": "PJRT_Extension_Base_STRUCT_SIZE",
        "ffi_kind": "PJRT_Extension_Type_FFI",
        "ffi_end": "PJRT_STRUCT_SIZE(FfiExtension, register_handler)",
        "ffi_slot": "offsetof(FfiExtension, register_handler)",
    }
    records = {}
    for call in (*RECORDS, *CALLS):
        name = c_struct(call)
        record = dict(fields(text, name))
        if next(iter(record)) != "struct_size":
            raise ValueError(f"{name} lacks leading struct_size")
        offset = 0
        for field, typ in record.items():
            width = WIDTH[typ]
            offset = (offset + width - 1) // width * width
            checks += [
                f"sizeof({name}::{field}) == {width}",
                f"offsetof({name}, {field}) == {offset}",
            ]
            offset += width
        checks.append(f"sizeof({name}) == {(offset + 7) // 8 * 8}")
        records[call] = record
        values[name] = name + "_STRUCT_SIZE"
        if call in CALLS:
            ret = "void" if call.startswith("Error_") else "PJRT_Error*"
            checks.append(f"__is_same(PJRT_{call}, {ret}({name}*))")
            values[call] = f"offsetof(PJRT_Api, PJRT_{call})"
    source = (
        '#include "pjrt_c_api.h"\n#include <sys/stat.h>\n#include <stdio.h>\n' + FFI
    )
    source += "".join(f"static_assert({check});\n" for check in checks)
    source += (
        "int main() {\n"
        + "".join(f'printf("%zu\\n", size_t({e}));\n' for e in values.values())
        + "}\n"
    )
    with tempfile.TemporaryDirectory() as directory:
        binary = Path(directory) / "layout"
        subprocess.run(
            [
                "clang++",
                "-nostdlib++",
                "-std=c++17",
                "-I",
                header.parent,
                "-x",
                "c++",
                "-",
                "-o",
                binary,
            ],
            input=source,
            text=True,
            check=True,
        )
        output = subprocess.check_output([binary], text=True).splitlines()
    return records, dict(zip(values, map(int, output), strict=True))


def generate(header):
    records, v = layout(header)
    lines = [
        "// Generated by generate_pjrt.py from the pinned OpenXLA C API. Do not edit.",
        "namespace hemax",
        "",
    ]
    for kind, constants in (("u64", SIZES), ("u32", ENUMS)):
        lines.extend(f"priv const {key}: {kind} = {v[key]}" for key in constants)
    functions = []
    methods = []
    reads = []
    for call, record in records.items():
        name = "Raw" + call.replace("_", "")
        size = v[c_struct(call)]
        lines.append("")
        if size <= 64:
            lines.append("@derive(Copy)")
        lines.extend(["@repr(C)", f"priv struct {name} {{"])
        for field, typ in record.items():
            default = (
                size if field == "struct_size" else "false" if typ == "bool" else 0
            )
            key = "kind" if field == "type" else field
            lines.append(f"    {key}: {typ} = {default}")
        lines.append("}")
        if call in RECORDS:
            continue
        method = "api_" + re.sub(r"([a-z])([A-Z])", r"\1_\2", call).lower()
        ret = "" if call.startswith("Error_") else " -> u64"
        functions.append(f"    @indirect fn {method}(fp: u64, mut args: {name}){ret}")
        methods.append(f"    {method}: u64")
        slot = f"ptr, {v[call]}"
        expr = f"optional_slot({slot})" if call in OPTIONAL else f"api_slot({slot})?"
        reads.append(f"        {method}: {expr},")
    lookup = (
        """
priv fn optional_slot(ptr: u64, offset: u64) -> u64 needs { std.Unsafe } {
    std.ffi.Ptr.from_raw<u64>(ptr + offset).read()
}

priv fn ffi_slot(ptr: u64) -> u64 needs { std.Unsafe } {
    let ext = optional_slot(ptr, %(extensions)d)
    while ext != 0 {
        let size = optional_slot(ext, 0)
        if size < %(extension_size)d { return 0 }
        if std.ffi.Ptr.from_raw<u32>(ext + %(extension_kind)d).read() == %(ffi_kind)d {
            if size < %(ffi_end)d { return 0 }
            return optional_slot(ext, %(ffi_slot)d)
        }
        ext = optional_slot(ext, %(extension_next)d)
    }
    0
}

priv fn api_table(ptr: u64) -> RawApi needs { std.Unsafe } fails { PjrtError } {
    if ptr == 0 || optional_slot(ptr, 0) < %(size)d { fail PjrtError.Loader }
    if std.ffi.Ptr.from_raw<i32>(ptr + %(major_off)d).read() != %(major)d || std.ffi.Ptr.from_raw<i32>(ptr + %(minor_off)d).read() < %(minor)d {
        fail PjrtError.Loader
    }
    RawApi {
        api_ffi_register_handler: ffi_slot(ptr),"""
        % v
    )
    lines.extend(
        [
            "",
            "priv struct RawApi {",
            "    api_ffi_register_handler: u64",
            *methods,
            "}",
            lookup,
            *reads,
            "    }",
            "}",
            "",
            LOADER,
            *functions,
            "}",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("header", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    header = args.header.resolve()
    if header.name != "pjrt_c_api.h":
        parser.error("expected pjrt_c_api.h from the pinned install")
    subprocess.run(
        [ROOT / "scripts/pjrt/pjrt_artifacts.sh", "--check-header", header.parent],
        check=True,
    )
    contents = generate(header)
    output = ROOT / "pjrt" / "pjrt_bindings.blood"
    if args.check:
        if not output.exists() or output.read_text() != contents:
            parser.error(
                f"regenerate {output.name} with python tools/generate_pjrt.py {header}"
            )
    else:
        output.write_text(contents)


if __name__ == "__main__":
    main()
