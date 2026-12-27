"""No external worker, build, or GitHub access needed for the routing checks."""
import importlib.util
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

CI = Path(__file__).resolve().parents[1] / 'scripts' / 'ci'
POOLS = CI / 'darkhorse-pools.json'
SHA = 'a' * 40


class DarkhorseBuild(unittest.TestCase):
    def test_worker_pool_only(self):
        pool, = json.loads(POOLS.read_text())['pools']
        self.assertEqual(pool['tiers'], ['T3'])
        self.assertEqual(pool['route'], 'worker')
        self.assertEqual(pool['provider'], 'local')
        self.assertEqual(pool['runner'], 'omp')
        self.assertEqual(pool['max_concurrency'], 1)

    def test_wrong_revision_is_never_accepted(self):
        with tempfile.TemporaryDirectory() as run:
            proc = subprocess.run(
                ['bash', CI / 'darkhorse-worker.sh', SHA, run],
                check=False, input=f'crew: build joshuaswarren/omarchy-mlx {"b" * 40} tier=T3\n',
                text=True, capture_output=True, timeout=5)
            self.assertNotEqual(proc.returncode, 0)
            self.assertEqual(proc.stdout, '')
            self.assertFalse((Path(run) / 'build.log').exists())

    @unittest.skipUnless(importlib.util.find_spec('darkhorse'), 'requires Darkhorse Crew')
    def test_timer_fetches_main_and_skips_only_successful_heads(self):
        from scripts.ci.darkhorse_build import REPO, upstream

        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            origin = run / 'origin'
            subprocess.run(['git', 'init', '-q', '-b', 'main', origin], check=True)
            git = ['git', '-C', origin]
            subprocess.run([*git, 'commit', '--allow-empty', '-qm', 'initial'], check=True)
            head = subprocess.check_output([*git, 'rev-parse', 'HEAD'], text=True)
            last_pass = run / 'last-pass'
            last_pass.write_text(SHA)
            # Exercise real ls-remote and a shallow clone without network access.
            with patch.dict(os.environ, {
                'GIT_CONFIG_COUNT': '1',
                'GIT_CONFIG_KEY_0': f'url.{origin.as_uri()}.insteadOf',
                'GIT_CONFIG_VALUE_0': f'https://github.com/{REPO}.git',
                'GIT_ALLOW_PROTOCOL': 'file',
            }):
                checkout = upstream(run, last_pass)
                self.assertEqual(subprocess.check_output(
                    ['git', '-C', checkout, 'rev-parse', 'HEAD'], text=True), head)
                self.assertEqual(last_pass.read_text(), SHA)
                last_pass.write_text(head)
                self.assertIsNone(upstream(run, last_pass))

    @unittest.skipUnless(importlib.util.find_spec('darkhorse'), 'requires Darkhorse Crew')
    def test_picker_fails_closed(self):
        from scripts.ci.darkhorse_build import pick

        self.assertEqual(pick(POOLS, SHA)['id'], 'mlx-build-t3')
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / 'pools.json'
            for override in ({'tiers': ['T2']}, {'policy_tags': ['main_only']},
                             {'route': 'reasoner'}, {'runner': 'pane'}):
                with self.subTest(override=override):
                    data = json.loads(POOLS.read_text())
                    data['pools'][0].update(override)
                    config.write_text(json.dumps(data))
                    with self.assertRaises(RuntimeError):
                        pick(config, SHA)
