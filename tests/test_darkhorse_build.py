"""No worker, build, GitHub access or Darkhorse install needed for the routing checks."""
import asyncio
import contextlib
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.ci import darkhorse_build as build_module

SHA = 'a' * 40
OTHER = 'b' * 40
REMOTE = f'https://github.com/{build_module.REPO}.git'


def stub_picker(recorded):
    """Stands in for pool_picker.PoolPicker and records what it was given."""

    class Picker:
        def __init__(self, candidates):
            recorded['candidates'] = list(candidates)

        def choose(self, assignment, *, route):
            recorded['assignment'] = dict(assignment)
            recorded['route'] = route
            return {'id': 'stub-pick', 'tiers': assignment['tier']} if recorded['candidates'] else None

    return Picker


def fixture_origin(tmp):
    """A local main whose tip SHA the offline fetch can advertise."""
    origin = Path(tmp) / 'origin'
    subprocess.run(['git', 'init', '-q', '-b', 'main', origin], check=True)
    git = ['git', '-C', origin]
    subprocess.run([*git, 'config', 'user.email', 'ci@example.invalid'], check=True)
    subprocess.run([*git, 'config', 'user.name', 'ci'], check=True)
    subprocess.run([*git, 'config', 'uploadpack.allowReachableSHA1InWant', 'true'], check=True)
    (origin / 'README.md').write_text('fixture\n')
    subprocess.run([*git, 'add', 'README.md'], check=True)
    subprocess.run([*git, 'commit', '-qm', 'initial'], check=True)
    head = subprocess.check_output([*git, 'rev-parse', 'HEAD'], text=True).strip()
    return origin, head


def run_dispatch(send, probes, timeout='30', poll='0'):
    """Runs dispatch against a stand-in T3 adapter; returns the adapter and the worker id or the error."""
    adapter = AsyncMock()
    adapter.send.side_effect = send
    adapter.probe.side_effect = probes
    name = 'darkhorse.packs.crew.adapters.t3'
    modules = {'.'.join(name.split('.')[:n]): types.ModuleType('stub') for n in range(1, 6)}
    modules[name].T3WorkerAdapter = Mock(return_value=adapter)
    pool = {'id': 'ci-host-pool', 'endpoint': 'local', 'provider': 'opencode', 'model': 'small'}
    with patch.dict(sys.modules, modules), \
         patch.dict(os.environ, {'DARKHORSE_CI_TIMEOUT': timeout, 'DARKHORSE_CI_POLL': poll}):
        try:
            return adapter, asyncio.run(build_module.dispatch(pool, 'proj', SHA, 'build'))
        except RuntimeError as error:
            return adapter, error


class DarkhorseBuild(unittest.TestCase):
    def test_dispatch_waits_until_the_worker_is_idle(self):
        # send returns normally when its own wait ends, and it can also outlive
        # its slice. Neither says that the worker is done; only probe does.
        for send in (['delivered (working)'], ['awaiting approval: 7'], TimeoutError):
            with self.subTest(send=send):
                adapter, worker = run_dispatch(send, ['working', 'working', 'idle'])
                self.assertTrue(str(worker).startswith('mlx-ci-'), worker)
                self.assertEqual(adapter.probe.await_count, 3)
                adapter.stop.assert_not_awaited()

    def test_dispatch_stops_a_worker_that_is_lost_or_late(self):
        late = lambda worker: 'working'
        for probes, timeout, message in ((['gone'], '30', 'is gone'), ([None], '30', 'is gone'),
                                         (late, '0.05', 'deadline')):
            with self.subTest(message=message, probes=probes):
                adapter, error = run_dispatch(TimeoutError, probes, timeout, '0.01')
                self.assertIsInstance(error, RuntimeError)
                self.assertIn(message, str(error))
                adapter.stop.assert_awaited_once()
    def test_select_pool_keeps_only_local_unmetered_t3(self):
        pools = [
            {'id': 'cloud-metered', 'runner': 't3', 'metered': True,
             'endpoint': 'http://127.0.0.1/mcp'},
            {'id': 'no-endpoint', 'runner': 't3', 'metered': False},
            {'id': 'omp-worker', 'runner': 'omp', 'metered': False,
             'endpoint': 'http://127.0.0.1/mcp'},
            {'id': 'cloud-sandbox', 'runner': 't3', 'metered': False,
             'provider': 'devin', 'endpoint': 'http://127.0.0.1/mcp'},
            {'id': 'mlx-t3', 'runner': 't3', 'metered': False, 'provider': 'opencode',
             'endpoint': 'http://127.0.0.1/mcp'},
        ]
        recorded = {}
        self.assertEqual(build_module.select_pool(pools, stub_picker(recorded))['id'], 'stub-pick')
        # A cloud coder runs the command in its own sandbox: without a pin,
        # only the launcher's local coder survives the filter.
        self.assertEqual([p['id'] for p in recorded['candidates']], ['mlx-t3'])
        # A fixed build command is scoped work: tier T1, worker route.
        self.assertEqual(recorded['assignment']['tier'], 'T1')
        self.assertEqual(recorded['route'], 'worker')
        with self.assertRaises(SystemExit):
            build_module.select_pool(pools[:4], stub_picker({}))

    def test_select_pool_pins_the_ci_host_pool(self):
        # DARKHORSE_T3_POOL pins one pool whose threads are known to execute
        # on the CI host, whatever provider backs it.
        pools = [
            {'id': 'cloud-sandbox', 'runner': 't3', 'metered': False,
             'provider': 'devin', 'endpoint': 'http://127.0.0.1/mcp'},
            {'id': 'ci-host-pool', 'runner': 't3', 'metered': False,
             'provider': 'pi', 'endpoint': 'http://127.0.0.1/mcp'},
        ]
        recorded = {}
        picked = build_module.select_pool(pools, stub_picker(recorded), 'ci-host-pool')
        self.assertEqual(picked['id'], 'stub-pick')
        self.assertEqual([p['id'] for p in recorded['candidates']], ['ci-host-pool'])
        with self.assertRaises(SystemExit):
            build_module.select_pool(pools, stub_picker({}), 'missing-pool')

    @unittest.skipUnless(importlib.util.find_spec('darkhorse'), 'requires Darkhorse Crew')
    def test_select_pool_uses_the_crew_picker(self):
        from darkhorse.packs.crew import pool_picker
        pool = build_module.select_pool([
            {'id': 'mlx-t3', 'runner': 't3', 'provider': 'opencode', 'model': 'local-coder',
             'family': 'qwen', 'tiers': ['T0', 'T1'], 'max_concurrency': 1,
             'metered': False, 'endpoint': 'http://127.0.0.1/mcp'},
        ], pool_picker.PoolPicker)
        self.assertEqual(pool['id'], 'mlx-t3')

    def test_prepare_binds_one_fixed_command_to_the_pinned_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            origin, head = fixture_origin(run)
            # prepare() fetches and archives from its working directory, the
            # way the unit's WorkingDirectory clone does; keep that scratch
            # repo inside the test tree.
            work = run / 'workrepo'
            subprocess.run(['git', 'init', '-q', work], check=True)
            with patch.dict(os.environ, {
                'GIT_CONFIG_COUNT': '1',
                'GIT_CONFIG_KEY_0': f'url.{origin.as_uri()}.insteadOf',
                'GIT_CONFIG_VALUE_0': REMOTE,
                'GIT_ALLOW_PROTOCOL': 'file',
            }), contextlib.chdir(work):
                message = build_module.prepare(run, head)
            # The extracted tree holds the pinned commit, the worker script is
            # copied beside it, and the prompt is one fixed command whose only
            # success path writes the commit into ../passed.
            self.assertTrue((run / 'src' / 'README.md').is_file())
            self.assertTrue((run / 'build.sh').is_file())
            self.assertTrue(message.startswith(
                'Run exactly this CI command once, without edits, retries, or other actions.'))
            command = message.splitlines()[1]
            self.assertIn(head, command)
            self.assertIn(f'echo {head} >../passed', command)
            self.assertNotIn('git ', command)

    def test_verify_demands_the_marker_and_nonempty_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / 'passed').write_text(OTHER + '\n')
            with self.assertRaisesRegex(RuntimeError, 'missing or mismatched'):
                build_module.verify(run, SHA)
            (run / 'passed').write_text(SHA + '\n')
            (run / 'src' / build_module.OUTPUTS[0]).parent.mkdir(parents=True)
            (run / 'src' / build_module.OUTPUTS[0]).write_bytes(b'')
            with self.assertRaisesRegex(RuntimeError, 'empty build output'):
                build_module.verify(run, SHA)
            for name in build_module.OUTPUTS:
                path = run / 'src' / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b'omarchy\n')
            hashes = build_module.verify(run, SHA)
            self.assertEqual(sorted(hashes), sorted(build_module.OUTPUTS))
            for digest in hashes.values():
                self.assertRegex(digest, '[0-9a-f]{64}')

    def test_receipt_pins_the_run_and_truncates_the_log(self):
        record = build_module.receipt('mlx-t3', 'mlx-ci-w', SHA, {'out': 'd' * 64}, None, 'x' * 9000)
        self.assertEqual(record['runner'], 't3')
        self.assertEqual(record['outcome'], 'PASS')
        self.assertEqual(record['error'], '')
        self.assertEqual(len(record['log_tail']), build_module.LOG_TAIL_CHARS)
        failed = build_module.receipt('mlx-t3', 'mlx-ci-w', SHA, {}, 'RuntimeError: x', '')
        self.assertEqual(failed['outcome'], 'FAIL')
        self.assertEqual(failed['error'], 'RuntimeError: x')

    def test_build_stamps_the_script_digest_on_the_receipt(self):
        async def fake_dispatch(pool, project, sha, message, directory):
            return 'worker'

        captured = {}
        with patch.dict(os.environ, {'DARKHORSE_T3_PROJECT': 'proj'}), \
             patch.object(build_module, 'pick_pool', return_value={'id': 'ci-host-pool'}), \
             patch.object(build_module, 'prepare', return_value='message'), \
             patch.object(build_module, 'dispatch', fake_dispatch), \
             patch.object(build_module, 'verify', return_value={'out': 'd' * 64}), \
             patch.object(build_module, 'save_receipt',
                          lambda record: captured.setdefault('record', record)), \
             patch.object(build_module, 'land', lambda record: None):
            build_module.build(SHA)
        record = captured['record']
        self.assertEqual(record['outcome'], 'PASS')
        self.assertEqual(record['pool'], 'ci-host-pool')
        # The receipt pins the exact provisioned worker script that produced
        # the run, so a drifted or edited copy is visible in the audit trail.
        self.assertEqual(record['script_sha256'],
                         hashlib.sha256(build_module.BUILD.read_bytes()).hexdigest())

    def test_a_failed_fetch_lands_a_red_receipt_not_a_silent_skip(self):
        captured = {}
        with patch.dict(os.environ, {'DARKHORSE_T3_PROJECT': 'proj'}), \
             patch.object(build_module, 'pick_pool', return_value={'id': 'ci-host-pool'}), \
             patch.object(build_module, 'prepare',
                          side_effect=subprocess.CalledProcessError(128, 'git fetch')), \
             patch.object(build_module, 'save_receipt',
                          lambda record: captured.setdefault('record', record)), \
             patch.object(build_module, 'land', lambda record: None), \
             self.assertRaises(subprocess.CalledProcessError):
            build_module.build(SHA)
        record = captured['record']
        self.assertEqual(record['outcome'], 'FAIL')
        self.assertIn('CalledProcessError', record['error'])
        self.assertEqual(record['sha'], SHA)
        self.assertEqual(record['pool'], 'ci-host-pool')
        self.assertEqual(record['worker'], '')

    def test_project_id_accepts_bare_and_mcp_prefixed_ids(self):
        # A desktop-created project carries a bare uuid; one created through
        # the MCP carries an "mcp:" prefix. Both must pass the config gate;
        # a whitespace-bearing value trips the gate before the pool pick.
        for project in ('1f2e3d4c-5b6a-4788-9aab-bbccddeeff00',
                        'mcp:0f1e2d3c-4b5a-4667-8998-aabbccddeeff',
                        'not "a project"'):
            with self.subTest(project=project), \
                 patch.dict(os.environ, {'DARKHORSE_T3_PROJECT': project}), \
                 patch.object(build_module, 'pick_pool',
                              side_effect=SystemExit('pool sentinel')), \
                 self.assertRaises(SystemExit) as raised:
                build_module.build(SHA)
            gate = 'Set DARKHORSE_T3_PROJECT' if ' ' in project else 'pool sentinel'
            self.assertIn(gate, str(raised.exception))

    def _fake_t3_modules(self, adapter):
        """Stand-ins for the darkhorse modules dispatch() imports lazily."""
        import types
        t3 = types.ModuleType('darkhorse.packs.crew.adapters.t3')
        t3.T3WorkerAdapter = adapter
        adapters = types.ModuleType('darkhorse.packs.crew.adapters')
        adapters.t3 = t3
        crew = types.ModuleType('darkhorse.packs.crew')
        crew.adapters = adapters
        packs = types.ModuleType('darkhorse.packs')
        packs.crew = crew
        darkhorse = types.ModuleType('darkhorse')
        darkhorse.packs = packs
        return {'darkhorse': darkhorse, 'darkhorse.packs': packs,
                'darkhorse.packs.crew': crew,
                'darkhorse.packs.crew.adapters': adapters,
                'darkhorse.packs.crew.adapters.t3': t3}

    def test_a_bad_project_value_records_no_attempt(self):
        # The project id is config, not an attempt: main() validates it next
        # to the pool pick, before the state write, so a bad value costs no
        # commit and the next tick retries instead of skipping silently.
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / 'main.sha'
            with patch.dict(os.environ, {
                'DARKHORSE_CI_STATE': str(state),
                'DARKHORSE_T3_PROJECT': 'not "a project"',
            }), patch.object(build_module, 'main_revision', return_value=SHA), \
               patch.object(build_module, 'pick_pool', return_value={'id': 'p'}), \
               self.assertRaises(SystemExit):
                build_module.main()
            self.assertNotIn(SHA, state.read_text())

    def test_dispatch_completes_on_the_marker_without_an_idle_thread(self):
        # A provider that never reports completion (observed live on the pi
        # pool: the server keeps the run "running" after the agent's final
        # turn) must not turn a finished build into a timeout FAIL. The
        # marker is the acceptance contract; verify() judges its content.
        import asyncio

        calls = {'probes': 0, 'stopped': 0, 'sent': None}

        class FakeAdapter:
            async def send(self, worker, message, **kwargs):
                calls['sent'] = worker['id']

            async def probe(self, worker):
                calls['probes'] += 1
                return 'running'

            async def stop(self, worker):
                calls['stopped'] += 1

        with tempfile.TemporaryDirectory() as tmp, \
             patch.dict(sys.modules, self._fake_t3_modules(FakeAdapter)), \
             patch.object(build_module, 'PROBE_INTERVAL_S', 0.01):
            directory = Path(tmp)
            (directory / 'passed').write_text(SHA)
            worker_id = asyncio.run(build_module.dispatch(
                {'id': 'ci-host-pool', 'endpoint': 'http://127.0.0.1:3773/mcp',
                 'provider': 'pi', 'model': 'default'},
                'proj', SHA, 'message', directory))
        self.assertEqual(worker_id, calls['sent'])
        self.assertEqual(calls['stopped'], 0)

    def test_dispatch_bounds_a_worker_that_never_finishes(self):
        import asyncio

        calls = {'stopped': 0}

        class FakeAdapter:
            async def send(self, worker, message, **kwargs):
                pass

            async def probe(self, worker):
                return 'running'

            async def stop(self, worker):
                calls['stopped'] += 1

        with tempfile.TemporaryDirectory() as tmp, \
             patch.dict(sys.modules, self._fake_t3_modules(FakeAdapter)), \
             patch.object(build_module, 'PROBE_INTERVAL_S', 0.01), \
             patch.object(build_module, 'DEFAULT_TIMEOUT_S', 0.05), \
             self.assertRaises(TimeoutError):
            asyncio.run(build_module.dispatch(
                {'id': 'ci-host-pool', 'endpoint': 'http://127.0.0.1:3773/mcp',
                 'provider': 'pi', 'model': 'default'},
                'proj', SHA, 'message', Path(tmp)))
        # The deadline stops the worker, so a hung worker cannot hold a slot.
        self.assertEqual(calls['stopped'], 1)

    def test_land_dispatches_only_the_public_fields(self):
        record = build_module.receipt('mlx-t3', 'mlx-ci-worker-id', SHA,
                                      {'out': 'd' * 64}, None, 'build log tail')
        with patch.object(build_module.subprocess, 'run') as run:
            build_module.land(record)
        argv = run.call_args.args[0]
        self.assertEqual(argv[:4], ['gh', 'workflow', 'run', build_module.RECEIPT_WORKFLOW])
        self.assertIn('--repo', argv)
        self.assertEqual(argv[argv.index('--repo') + 1], build_module.REPO)
        self.assertEqual(argv[argv.index('--ref') + 1], 'main')
        inputs = dict(pair.split('=', 1) for pair in argv if pair.startswith(('sha=', 'outcome=', 'outputs=')))
        self.assertEqual(inputs['sha'], SHA)
        self.assertEqual(inputs['outcome'], 'PASS')
        # The worker id and the log tail never leave the host.
        self.assertNotIn('worker', json.dumps(inputs))
        self.assertNotIn('build log tail', json.dumps(inputs))

    def test_worker_never_writes_the_marker_when_a_gate_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            src = run / 'src'
            (src / 'scripts').mkdir(parents=True)
            (src / 'scripts' / 'prepare-mlx.sh').write_text('#!/bin/bash\nexit 3\n')
            proc = subprocess.run(['bash', build_module.BUILD], cwd=src,
                                  check=False, capture_output=True, timeout=60)
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse((run / 'passed').exists())

    def test_state_file_skips_the_attempted_head(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            origin, head = fixture_origin(run)
            state = run / 'state'
            state.write_text(head + '\n')
            with patch.dict(os.environ, {
                'GIT_CONFIG_COUNT': '1',
                'GIT_CONFIG_KEY_0': f'url.{origin.as_uri()}.insteadOf',
                'GIT_CONFIG_VALUE_0': REMOTE,
                'GIT_ALLOW_PROTOCOL': 'file',
                'DARKHORSE_CI_STATE': str(state),
                'DARKHORSE_T3_PROJECT': 'proj',
            }), patch.object(build_module, 'pick_pool',
                             return_value={'id': 'ci-host-pool'}) as pick, \
               patch.object(build_module, 'build') as build:
                self.assertIsNone(build_module.main())
                build.assert_not_called()
                # A new head picks the pool first (a transient pool outage
                # retries on the next tick, before anything is recorded),
                # builds exactly once, and records the attempt.
                subprocess.run(['git', '-C', origin, 'commit', '--allow-empty', '-qm', 'next'], check=True)
                nxt = subprocess.check_output(['git', '-C', origin, 'rev-parse', 'HEAD'], text=True).strip()
                build_module.main()
                pick.assert_called_once_with()
                build.assert_called_once_with(nxt, {'id': 'ci-host-pool'}, 'proj')
                self.assertEqual(state.read_text().strip(), nxt)

    def test_a_pool_outage_records_nothing_and_retries_next_tick(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            origin, head = fixture_origin(run)
            state = run / 'state'
            with patch.dict(os.environ, {
                'GIT_CONFIG_COUNT': '1',
                'GIT_CONFIG_KEY_0': f'url.{origin.as_uri()}.insteadOf',
                'GIT_CONFIG_VALUE_0': REMOTE,
                'GIT_ALLOW_PROTOCOL': 'file',
                'DARKHORSE_CI_STATE': str(state),
                'DARKHORSE_T3_PROJECT': 'proj',
            }), patch.object(build_module, 'pick_pool',
                             side_effect=SystemExit('No eligible unmetered Darkhorse T3 pool')), \
               patch.object(build_module, 'build') as build:
                with self.assertRaises(SystemExit):
                    build_module.main()
                build.assert_not_called()
                # The outage is not an attempt: nothing was written, so the
                # next tick must pick and dispatch the same commit rather
                # than skipping it as already tried.
                self.assertEqual(state.read_text(), '')
                with patch.object(build_module, 'pick_pool',
                                  return_value={'id': 'ci-host-pool'}):
                    build_module.main()
                    build.assert_called_once_with(head, {'id': 'ci-host-pool'}, 'proj')
                self.assertEqual(state.read_text().strip(), head)


if __name__ == '__main__':
    unittest.main()
