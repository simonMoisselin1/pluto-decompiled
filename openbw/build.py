"""Build the native OpenBW BWAPI::AIModule (FullPluto.so / FullPluto.dylib)."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
CONTROLLER = HERE / 'controller'
CORE_SOURCES = (
    'build_support.cpp',
    'bwapi_adapter.cpp',
    'bwapi_category_capture.cpp',
    'bwapi_approx_capture.cpp',
    'bwapi_approx_game.cpp',
    'pluto_wire.cpp',
    'request_builder.cpp',
    'unit_category.cpp',
    'unit_continuous.cpp',
    'observation_assemble.cpp',
    'pseudo_unit.cpp',
    'global_features.cpp',
    'spatial_features.cpp',
    'virtual_controller.cpp',
    'retained_order.cpp',
    'decision_cadence.cpp',
    'command_decode.cpp',
    'bwapi_command_executor.cpp',
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def source_snapshot(root: Path = CONTROLLER) -> dict:
    root = root.resolve(strict=True)
    for name in CORE_SOURCES:
        if not (root / name).is_file():
            raise FileNotFoundError(f'Controller source missing: {root / name}')
    paths = sorted([*root.glob('*.cpp'), *root.glob('*.h')])
    sources = {p.name: sha256(p) for p in paths}
    profile = hashlib.sha256(
        json.dumps(sources, sort_keys=True, separators=(',', ':')).encode()
    ).hexdigest()
    return {
        'format': 'pluto-openbw-controller-source-v1',
        'source_sha256': sources,
        'source_profile_sha256': profile,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--includes', type=Path, required=True,
        help='OpenBW BWAPI include directory containing BWAPI.h',
    )
    parser.add_argument(
        '--output', type=Path, required=True,
        help='Output directory for compiled objects, archive, and FullPluto.so/.dylib',
    )
    parser.add_argument(
        '--bwapi-lib-dir', type=Path,
        help='Link FullPluto.dylib/.so against libBWAPILIB in this directory',
    )
    parser.add_argument(
        '--openbw-terrain-cache', type=Path, metavar='BWAPI_SOURCE',
        help='Optional: enable native OpenBW terrain cache using the matching OpenBW BWAPI source tree',
    )
    parser.add_argument(
        '--jobs', type=int, default=os.cpu_count() or 2,
        help='Parallel compilation jobs (default: CPU count)',
    )
    args = parser.parse_args(argv)

    if not (args.includes / 'BWAPI.h').is_file():
        parser.error('--includes must contain BWAPI.h')
    if args.openbw_terrain_cache:
        bwapi = args.openbw_terrain_cache.resolve()
        if args.includes.resolve() != bwapi / 'include' or not (bwapi / 'BWAPI/Source/BWAPI/GameImpl.h').is_file():
            parser.error('--openbw-terrain-cache must match the BWAPI source tree used by --includes')

    args.output.mkdir(parents=True, exist_ok=True)
    identity = source_snapshot()
    files = [CONTROLLER / name for name in CORE_SOURCES] + [HERE / 'module.cpp']
    compiler = os.environ.get('CXX', 'clang++' if sys.platform == 'darwin' else 'g++')
    flags = [compiler, '-std=c++17', '-O2', '-fPIC', '-I', str(CONTROLLER), '-I', str(args.includes)]

    if args.openbw_terrain_cache:
        flags.extend(('-DPLUTO_OPENBW_TERRAIN_CACHE', '-include', 'memory'))
        for subdir in ('Util/Source', 'Shared', 'BWAPICore', 'BWAPI/Source', 'OpenBWData'):
            flags.extend(('-I', str(bwapi / subdir)))

    def compile_one(source: Path) -> Path:
        target = args.output / source.with_suffix('.o').name
        subprocess.run([*flags, '-c', str(source), '-o', str(target)], check=True)
        return target

    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        objects = list(pool.map(compile_one, files))

    archive = args.output / 'libpluto_openbw.a'
    subprocess.run(['ar', 'rcs', str(archive), *map(str, objects)], check=True)
    artifacts = [archive]

    if args.bwapi_lib_dir:
        suffix = '.dylib' if sys.platform == 'darwin' else '.so'
        module = args.output / ('FullPluto' + suffix)
        link = ['-dynamiclib'] if sys.platform == 'darwin' else ['-shared']
        subprocess.run(
            [
                compiler, *link, *map(str, objects),
                '-L' + str(args.bwapi_lib_dir), '-lBWAPILIB',
                '-Wl,-rpath,' + str(args.bwapi_lib_dir),
                '-o', str(module),
            ],
            check=True,
        )
        artifacts.append(module)

    receipt = {
        'openbw_terrain_cache': bool(args.openbw_terrain_cache),
        'controller': identity,
        'entrypoint': str(files[-1].name),
        'entrypoint_sha256': sha256(files[-1]),
        'artifacts': {p.name: sha256(p) for p in artifacts},
    }
    (args.output / 'build-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
