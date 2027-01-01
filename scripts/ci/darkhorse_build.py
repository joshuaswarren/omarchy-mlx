#!/usr/bin/env python3
"""Build trusted omarchy-mlx main through the Darkhorse T3 pool, never in a PR job.

Run on the trusted CI host only (the one running darkhorse-t3.service), from a
clone of this repository:

    git clone https://github.com/joshuaswarren/omarchy-mlx.git ~/src/omarchy-mlx-ci
    DARKHORSE_T3_PROJECT=<project id> python3 scripts/ci/darkhorse_build.py

The dispatcher fetches the pinned main commit from GitHub, hands the Darkhorse
T3 pool one fixed command (scripts/ci/darkhorse-worker.sh), and verifies the
completion marker and the build output hashes itself: the worker's word is
never the acceptance. The pool comes from the host's Darkhorse Crew pools.json: a T3 Code runner
(runner=t3) that is unmetered and names an endpoint, at the T1 scheduling tier
for a fixed build command (scoped work; T3 is the planning/hard reasoning
tier). A cloud coder cannot reach the dispatcher's build directory, so without
DARKHORSE_T3_POOL the pick narrows to the launcher's own local coder
(provider opencode); set DARKHORSE_T3_POOL to a pool id to pin the one pool
whose threads are known to execute on this host.

Exit nonzero on dispatch, build, test or receipt failure.

Every run lands its receipt twice: a JSON copy under DARKHORSE_CI_RECEIPTS when
that directory is set, and a darkhorse-ci-receipt workflow dispatch that pins
the commit, the outcome and the output hashes, and sets the ci/darkhorse-t3
commit status on the built commit. The recurring unit is
tools/ci/omarchy-mlx-t3.timer; see its comments for setup.

DARKHORSE_CI_STATE records the last attempted SHA so a bad build cannot loop;
run without it for a manual retry. DARKHORSE_CI_TIMEOUT bounds one dispatch in
seconds (default 2400; the systemd unit keeps its own TimeoutStartSec above it),
and DARKHORSE_CI_POLL is the time between two looks at the worker (default 30).
"""

import asyncio
import contextlib
import fcntl
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import uuid
from datetime import UTC, datetime
from pathlib import Path

REPO = 'joshuaswarren/omarchy-mlx'
REPO_URL = f'https://github.com/{REPO}.git'
RECEIPT_WORKFLOW = 'darkhorse-ci-receipt.yml'
LOG_TAIL_CHARS = 4000
DEFAULT_TIMEOUT_S = 2400.0
DEFAULT_POLL_S = 30.0
SEND_WAIT_S = 1815.0  # just above the 1800 s that the adapter's send waits by itself
BUILD = Path(__file__).with_name('darkhorse-worker.sh')
# prepare-mlx.sh overlays the sources into .work/mlx before CMake configures
# that tree, so the per-directory build dirs mirror it 1:1 under .work/build
# and the outputs drop the overlay/ segment entirely.
OUTPUTS = (
    '.work/build/tests/omarchy/omarchy_m2v_route_tests',
    '.work/build/tests/omarchy/sparse_format/sparse_format_names.inc',
    '.work/build/mlx/backend/omarchy/shaders/kernel_names.h',
    '.work/build/mlx/backend/omarchy/shaders/translation_version.h',
)


def main_revision():
    # Only the official main branch is trusted to run on the build host.
    line = subprocess.check_output(['git', 'ls-remote', '--exit-code', REPO_URL, 'refs/heads/main'], text=True)
    sha, ref = line.split()
    if ref != 'refs/heads/main' or not re.fullmatch('[0-9a-f]{40}', sha):
        raise RuntimeError('unexpected main ref')
    return sha


def select_pool(configured, picker, pool_id=None):
    candidates = [p for p in configured
                  if p['runner'] == 't3' and p.get('endpoint') and not p['metered']]
    # T3 Code is the runner. The independent workload tier for a fixed
    # build command is T1 (scoped work), not T3 (planning/hard reasoning).
    # The picked pool's threads must execute on this host: a cloud coder runs
    # the command in its own sandbox and the dispatcher's marker never appears.
    # Without a pin, the only documented host-side coder is the launcher's
    # own (provider opencode).
    if pool_id:
        candidates = [p for p in candidates if p['id'] == pool_id]
    else:
        candidates = [p for p in candidates if p['provider'] == 'opencode']
    pool = picker(candidates).choose({'tier': 'T1'}, route='worker')
    if not pool:
        raise SystemExit('No eligible unmetered Darkhorse T3 pool')
    return pool


def prepare(directory, sha):
    # Never switch the project's checkout or mix source files with CI receipts.
    # The fetch lands the pinned commit in the working clone's object store
    # without moving any branch.
    source = directory / 'src'
    source.mkdir()
    subprocess.run(['git', 'fetch', '--no-write-fetch-head', '--no-tags',
                    '--no-recurse-submodules', REPO_URL, sha], check=True)
    with tempfile.TemporaryFile() as archive:
        subprocess.run(['git', 'archive', sha], stdout=archive, check=True)
        archive.seek(0)
        subprocess.run(['tar', '-xf', '-', '-C', source], stdin=archive, check=True)
    shutil.copyfile(BUILD, directory / 'build.sh')
    command = f'cd {shlex.quote(str(source))} && bash ../build.sh >../build.log 2>&1 && echo {sha} >../passed'
    return f'Run exactly this CI command once, without edits, retries, or other actions. Report its exit code.\n{command}'


def verify(directory, sha):
    if (directory / 'passed').read_text().strip() != sha:
        raise RuntimeError('missing or mismatched CI completion')
    hashes = {}
    for name in OUTPUTS:
        data = (directory / 'src' / name).read_bytes()
        if not data:
            raise RuntimeError(f'empty build output: {name}')
        digest = hashlib.sha256(data).hexdigest()
        hashes[name] = digest
        print(digest, name)
    return hashes


def receipt(pool_id, worker_id, sha, outputs, failure, log_tail):
    return {
        'sha': sha,
        'runner': 't3',
        'pool': pool_id,
        'worker': worker_id,
        'finished': datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ'),
        'outcome': 'FAIL' if failure else 'PASS',
        'error': failure or '',
        'outputs': outputs,
        'log_tail': (log_tail or '')[-LOG_TAIL_CHARS:],
    }


def save_receipt(receipt):
    directory = os.environ.get('DARKHORSE_CI_RECEIPTS', '')
    if not directory:
        return None
    path = Path(directory) / f"{receipt['finished']}-{receipt['sha'][:12]}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(receipt, indent=2) + '\n')
    return path


def land(receipt):
    """Dispatch the receipt workflow so the run lands on GitHub without a manual step.

    Only the commit, the outcome and the output hashes leave the host:
    the workflow log and its artifacts are public, and a log tail, worker or
    pool id says which machine and account built main. DARKHORSE_CI_RECEIPTS
    keeps the full receipt.
    """
    subprocess.run([
        'gh', 'workflow', 'run', RECEIPT_WORKFLOW, '--repo', REPO, '--ref', 'main',
        '-f', f"sha={receipt['sha']}",
        '-f', f"outcome={receipt['outcome']}",
        '-f', f"outputs={json.dumps(receipt['outputs'], sort_keys=True)}",
    ], check=True)


async def dispatch(pool, project, sha, message, directory):
    from darkhorse.packs.crew.adapters.t3 import T3WorkerAdapter

    adapter = T3WorkerAdapter()
    worker = {
        'id': f'mlx-ci-{sha[:12]}-{uuid.uuid4().hex[:12]}',
        'thread': f"t3 {pool['endpoint']} {project}",
    }
    print(f'commit={sha} runner=t3 pool={pool["id"]} worker={worker["id"]}', flush=True)
    try:
        # One deadline covers the whole run. A return of send does not mean that
        # the worker is done: its own wait can end first ('delivered (working)',
        # 'awaiting approval'), and it can also miss the end of a run that passed.
        # The completion marker is the acceptance contract: verify() rereads and
        # hashes it, so a finished run whose provider never reports completion
        # still lands its PASS receipt (observed live on the pi pool,
        # darkhorse#2983: the server kept the run "running" long after the
        # agent's final turn). The thread state only bounds a worker that never
        # writes the marker; an idle thread with no marker still fails in
        # verify().
        loop = asyncio.get_running_loop()
        limit = seconds_from_env('DARKHORSE_CI_TIMEOUT', DEFAULT_TIMEOUT_S)
        poll = seconds_from_env('DARKHORSE_CI_POLL', DEFAULT_POLL_S)
        deadline = loop.time() + limit
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(min(limit, SEND_WAIT_S)):
                await adapter.send(worker, message, model_selection=f"{pool['provider']}/{pool['model']}",
                                   runtime_mode=pool.get('runtimeMode'), auto_approve=pool.get('autoApprove'))
        while not (directory / 'passed').is_file():
            state = await adapter.probe(worker)
            if state in (None, 'gone'):  # None: no thread was ever started
                raise RuntimeError('the T3 worker thread is gone')
            if state == 'idle':
                break
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise RuntimeError('the deadline passed before the T3 worker finished')
            await asyncio.sleep(min(poll, remaining))
    except BaseException:
        await adapter.stop(worker)
        raise
    return worker['id']


def seconds_from_env(name, default):
    try:
        return float(os.environ.get(name, '') or default)
    except ValueError:
        return default


def pick_pool():
    from darkhorse.packs.crew import pool_picker, pools

    return select_pool(pools.load(pools.pools_path()), pool_picker.PoolPicker,
                       os.environ.get('DARKHORSE_T3_POOL') or None)


def build(sha, pool=None, project=None):
    if project is None:
        project = check_project()
    failure = None       # the receipt's one-line cause
    failure_exc = None   # the original exception, re-raised after landing
    worker_id = ''
    outputs = {}
    log_text = ''
    # The receipt records which provisioned worker script produced the run,
    # so a drifted or edited copy is visible in the audit trail.
    script_digest = hashlib.sha256(BUILD.read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory(prefix='mlx-ci-') as tmp:
        directory = Path(tmp)
        try:
            if pool is None:
                pool = pick_pool()
            message = prepare(directory, sha)
            worker_id = asyncio.run(dispatch(pool, project, sha, message, directory))
            outputs = verify(directory, sha)
        except (Exception, SystemExit) as error:  # noqa: BLE001 — a failed run still lands its receipt
            failure = f'{type(error).__name__}: {error}'
            failure_exc = error
        finally:
            log = directory / 'build.log'
            if log.is_file():
                log_text = log.read_text(errors='replace')
                print(log_text)
        record = receipt(pool['id'] if pool else '', worker_id, sha, outputs, failure, log_text)
        record['script_sha256'] = script_digest
        save_receipt(record)
        land(record)
        if not failure:
            print(f'PASS {sha}')
    if failure_exc is not None:
        raise failure_exc


def check_project():
    """The project id is config, not an attempt: validate it before main()
    records the commit, so a bad value costs nothing and retries next tick."""
    project = os.environ.get('DARKHORSE_T3_PROJECT', '')
    # A project created through the MCP carries an "mcp:" prefix on its id;
    # a project created in the desktop app carries a bare uuid. Both reach
    # t3_thread_launch as one whitespace-free token.
    if not re.fullmatch(r'[\w:-]+', project):
        raise SystemExit('Set DARKHORSE_T3_PROJECT to the repository\'s T3 project ID')
    return project


def main():
    state = os.environ.get('DARKHORSE_CI_STATE')
    if not state:
        return build(main_revision())
    with open(state, 'a+') as fp:
        fcntl.flock(fp, fcntl.LOCK_EX)
        sha = main_revision()
        fp.seek(0)
        if fp.read().strip() == sha:
            return
        # The pool choice and the project id are the only purely transient
        # pre-flights: fail them before the attempt is recorded, so the next
        # tick retries instead of skipping the commit. Once they pass, the
        # attempt is final - the state file keeps a bad build from looping
        # (a red receipt is landed for it; to retry a sha, run once without
        # DARKHORSE_CI_STATE).
        pool = pick_pool()
        project = check_project()
        fp.truncate(0)
        fp.write(sha + '\n')
        fp.flush()
        build(sha, pool, project)


if __name__ == '__main__':
    main()
