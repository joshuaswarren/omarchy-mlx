#!/usr/bin/env python3
"""Run from a trusted checkout on a Linux CI host with Darkhorse Crew installed.

    python3 scripts/ci/darkhorse_build.py

Uses a T3 scheduling tier, not a T3 Code agent. The worker builds the committed
HEAD in a fresh directory. No PR text, remote commands or model calls.
"""
import asyncio
import fcntl
import os
import shlex
import subprocess
import tempfile
import time
from pathlib import Path

from darkhorse.packs.crew import dispatch, pool_picker, pools, registry
from darkhorse.packs.crew.adapters.omp import OmpWorkerAdapter

HERE = Path(__file__).resolve().parent
REPO = 'joshuaswarren/omarchy-mlx'


def pick(config, sha):
    request = {'repo': REPO, 'sha': sha, 'tier': 'T3', 'actor': 'worker'}
    rejected = {}
    pool = pool_picker.PoolPicker(pools.load(config)).choose(
        request, route='worker', rejections=rejected)
    if not pool or pool['runner'] != 'omp' or pool['provider'] != 'local':
        raise RuntimeError(f'No eligible local T3 build pool: {rejected}')
    return pool


async def build(pool, sha, run):
    worker = pool['id']
    command = shlex.join(['bash', str(HERE / 'darkhorse-worker.sh'), sha, str(run)])
    # Keep this single-job roster separate from interactive crew assignments.
    adapter = OmpWorkerAdapter()
    crew = registry.Registry(run / 'workers.json', roster=run / 'kinds.json',
                             adapters={'omp': adapter})
    crew.register(worker, pool['runner'], cmd=command, repos=[REPO])
    crew.open(worker, assignment=f'A{time.time_ns()}')
    message = f'build {REPO} {sha} tier=T3'
    print(f'{message} pool={worker}', flush=True)
    try:
        reply = await dispatch.dispatch(crew, worker, message)
        if reply != f'accepted {sha}':
            raise RuntimeError(f'Build not accepted: {reply!r}')
        while await adapter.probe(crew.get(worker)) != 'gone':
            await asyncio.sleep(1)
        marker = run / 'passed'
        if not marker.is_file() or marker.read_text().strip() != sha:
            raise RuntimeError(f'Build failed for {sha}')
    finally:
        await crew.close()
        if (run / 'build.log').exists():
            print((run / 'build.log').read_text(errors='replace'), flush=True)
    print(f'PASS {message} pool={worker}')


def main():
    os.chdir(HERE.parents[1])
    sha = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    pool = pick(HERE / 'darkhorse-pools.json', sha)
    state = dispatch.journal_path().parent
    state.mkdir(parents=True, exist_ok=True)
    with (state / 'mlx-build.lock').open('a') as lock, tempfile.TemporaryDirectory() as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        asyncio.run(asyncio.wait_for(build(pool, sha, Path(tmp)), timeout=1500))


if __name__ == '__main__':
    main()
