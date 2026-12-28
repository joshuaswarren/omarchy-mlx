# SPDX-License-Identifier: MIT
"""Compile the fixed-window retrieval head into a resident H13 bundle."""

import datetime
import hashlib
import platform
import struct
import subprocess

from h13_package_to_bundle import adapt, sha256

WINDOW = 16
WIDTH = 2048
# Only this geometry has a single, bounded H13 matvec program. Do not
# generalize to arbitrary M/K/N: other layouts can expand to thousands of tiles.
GRAPH = f"""program(1.3)
[buildInfo = dict<string, string>({{}})]
{{
  func main<ios18>(tensor<fp16, [{WINDOW}, {WIDTH}]> x) {{
    tensor<fp16, [{WIDTH}, {WIDTH}]> w = const()[name = string("w"), val = tensor<fp16, [{WIDTH}, {WIDTH}]>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64(64)))];
    bool tx = const()[name = string("tx"), val = bool(false)];
    bool ty = const()[name = string("ty"), val = bool(true)];
    tensor<fp16, [{WINDOW}, {WIDTH}]> y = matmul(transpose_x = tx, transpose_y = ty, x = x, y = w)[name = string("y")];
  }} -> (y);
}}
"""


def compile_projection(
    directory, weights, compiler, compiler_sha256, compiler_commit, source_commit
):
    """Weights are exactly the same little-endian FP16 bytes used by Vulkan."""
    if len(weights) != 2 * WIDTH * WIDTH:
        raise ValueError("expected a 2048x2048 FP16 retrieval projection")
    if sha256(compiler) != compiler_sha256:
        raise ValueError("unexpected mil-hwxc executable digest")
    graph = directory / "head.mil"
    graph.write_text(GRAPH)
    header = bytearray(64 + 4096 * 24)
    struct.pack_into("<II", header, 0, 1, 2)
    struct.pack_into("<IIQQ", header, 64, 0xDEADBEEF, 1, len(weights), len(header))
    (directory / "weights.bin").write_bytes(header + weights)
    package = directory / "package"
    package.mkdir()
    subprocess.run(
        [
            str(compiler),
            "--mil",
            str(graph),
            "--model-root",
            str(directory),
            "--target",
            "H13",
            "--format",
            "anec",
            "--output",
            str(package),
        ],
        check=True,
        timeout=60,
        stdout=subprocess.DEVNULL,
    )
    bundle = directory / "bundle"
    manifest = adapt(
        package,
        bundle,
        {
            "name": "draft-projection",
            "model": "prompt-retrieval-fp16",
            "graph_hash": hashlib.sha256(GRAPH.encode() + weights).hexdigest(),
            "compiler_host_build": f"{platform.system()} {platform.machine()}",
            "compiler_toolchain": f"mil-hwxc {compiler_commit} sha256:{compiler_sha256}",
            "source_repo": "joshuaswarren/omarchy-mlx",
            "source_commit": source_commit,
            "exported_at": datetime.date.today().isoformat(),
        },
    )
    for role, name in (("inputs", "x"), ("outputs", "y")):
        surfaces = manifest[role]
        if (
            len(surfaces) != 1
            or surfaces[0]["name"] != name
            or surfaces[0]["shape"] != [WINDOW, WIDTH]
            or surfaces[0]["dtype"] != "float16"
        ):
            raise ValueError(f"unexpected projection {role}")
    if (
        len(manifest["programs"]) != 1
        or manifest["programs"][0]["encoder"] != "apple-parity-matvec"
    ):
        raise ValueError("expected one H13 matvec program")
    pins = {p["path"]: p["sha256"] for p in manifest["payloads"]}
    pins["manifest.json"] = sha256(bundle / "manifest.json")
    return bundle, pins
