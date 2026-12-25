#!/usr/bin/env python3
"""Run the release qualification on one OS; use the same random ID on both."""
import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import math
import os
import platform
import re
import subprocess
import sys
import tarfile
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from qualification_reference import comparison

from scripts.bench_decode import ids_digest

ROOT = Path(__file__).resolve().parent
PER_FILE_TIMEOUT = int(os.environ.get('QUALIFY_PER_FILE_TIMEOUT', '300'))
TAG = 'qualification-r7'
WHEEL_TAG = 'qualification-r7'
VENDOR_RELEASE = 'v0.7.47'
SOURCE = '60ed49829b8e9c580843f692189736eda4c55e65'
WHEEL = 'mlx_omarchy-0.32.4.dev202611221646+60ed498-cp314-cp314-linux_aarch64.whl'
VENDOR = 'omarchy-mlx-vendor-wheels-v0.7.47-cp314-aarch64.tar'
ASSETS = {WHEEL: '19ff8998be619efcb5b07776ccda121c141c5bbb4c0d8ed6acbf98ed90e70d23',
          VENDOR: '31a9ed2075865d41e84729b850c1bdf9f66530f9b12df7bfb50cd80c472555f4'}
PATCH_SERIES = ROOT.parent / 'scripts' / 'apply-mlx-lm-patches.sh'
PATCH_RECORD = '.omarchy-serve-patches'
PATCH_MARKER = '_EAGER_SWIGLU'
MODEL = 'mlx-community/Qwen3-4B-Instruct-2507-4bit'
REV = '50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b'
PROMPT = 'Explain how a transistor can function as a switch in a simple circuit.'
TOKENS = 64
BENCH = ROOT / 'scripts/bench_decode.py'
SCHEMA = 'omarchy-mlx-qualification-v4'
WORKLOAD = {'model': MODEL, 'revision': REV, 'prompt': PROMPT,
            'tokens': TOKENS, 'warmup': 4, 'temp': 0, 'seed': 0}
PACKAGED_VULKAN_DIR = '/usr/lib/omarchy-mlx/vulkan'
# Copied from serve/mlx_omarchy_paths.py, not imported: the sealed kit runs without serve/.
PACKAGED_ICD_NAMES = ('borealis_icd.aarch64.json', 'honeykrisp_icd.aarch64.json')


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def command(argv, env, seconds, cwd=None):
    try:
        p = subprocess.run(argv, env=env, cwd=cwd, text=True, errors='replace',
                           capture_output=True, timeout=seconds, check=False)
        if p.returncode and (log := env.get('QUALIFY_PRIVATE_LOG')):
            with open(log, 'a', encoding='utf-8') as f:
                f.write(f'\n{Path(argv[0]).name} exit {p.returncode}\n{p.stdout}\n{p.stderr}')
        return p.returncode, p.stdout
    except subprocess.TimeoutExpired:
        return 124, ''
    except OSError:
        return 127, ''


def text(argv):
    rc, out = command(argv, os.environ, 10)
    return out.strip() if rc == 0 else None


def read_json(out):
    try:
        result = json.loads(out.strip().splitlines()[-1])
        return result if isinstance(result, dict) else {}
    except (IndexError, ValueError):
        return {}


def counts(xml):
    try:
        root = ET.fromstring(xml)
        suites = [root] if root.tag == 'testsuite' else root.findall('testsuite')
        n, fail, err, skip = (sum(int(s.get(k, '0')) for s in suites)
                              for k in ('tests', 'failures', 'errors', 'skipped'))
        if min(n, fail, err, skip) < 0 or n == 0 or fail + err + skip > n:
            return None
        return {'passed': n - fail - err - skip, 'failed': fail + err, 'skipped': skip}
    except (ValueError, ET.ParseError):
        return None


def _finite_nonneg(value):
    """A receipt number usable as a timing: None for bools, non-numbers,
    non-finite floats, and whole numbers past the float range."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        fval = float(value)
    except OverflowError:
        return None
    return fval if math.isfinite(fval) and fval >= 0 else None


def ane_result(rc, result, mac):
    summary = {'status': 'unavailable' if rc in (2, 127) else 'fail', 'exit': rc}
    # The wheel's omarchy-ane-smoke is the kit-side wrapper: its `ane`
    # answer is absent/match/mismatch/unavailable (tools/ane_smoke.py).
    answer = result.get('ane')
    if answer == 'absent':
        summary.update(status='absent', reason='ane_absent')
        return summary
    if answer == 'unavailable':
        summary.update(status='unavailable', reason='ane_unavailable')
        return summary
    if answer == 'mismatch':
        summary.update(status='fail', reason='ane_mismatch')
        return summary
    if answer == 'match':
        calls = result.get('calls')
        golden = result.get('golden_sha256')
        if (result.get('errors') == 0 and calls == 20
                and golden and result.get('sha256') == golden):
            summary.update(status='pass', passed=20, failed=0,
                           golden_sha256=golden)
        return summary
    if rc == 0 and result.get('available') is True:
        if mac:
            summary.update(status='coreml_pass_placement_unverified', passed=20, failed=0)
        else:
            hashes = result.get('sha256')
            golden = result.get('golden_sha256')
            if (result.get('errors') == 0 and isinstance(hashes, list) and len(hashes) == 20
                    and golden and all(h == golden for h in hashes)):
                summary.update(status='pass', passed=20, failed=0, golden_sha256=golden)
    for key in ('min_ms', 'median_ms'):
        value = result.get(key)
        if _finite_nonneg(value) is not None:
            summary[key] = value
    return summary


def benchmark_result(result):
    if not isinstance(result, dict):
        return None
    device = result.get('device', '')
    digest = result.get('ids_sha256_16', '')
    if (result.get('generated') != TOKENS or not isinstance(device, str)
            or not re.match(r'^(Apple M[1-9]|Honey[Kk]risp)', device, re.I)
            or not isinstance(digest, str) or not re.fullmatch('[0-9a-f]{16}', digest)
            or type(result.get('prompt_tokens')) is not int or result['prompt_tokens'] <= 0):
        return None
    metrics = ('decode_tps', 'prefill_tps', 'prefill_s')
    if any(_finite_nonneg(result.get(k)) is None or result[k] <= 0
           for k in metrics):
        return None
    row = {k: result[k] for k in (*metrics, 'generated', 'prompt_tokens', 'ids_sha256_16', 'device')}
    if 'generated_ids' in result:
        ids = result['generated_ids']
        if (not isinstance(ids, list) or len(ids) != TOKENS
                or any(type(i) is not int or i < 0 for i in ids) or ids_digest(ids) != digest):
            return None
        row['generated_ids'] = ids
    return row


def pair_benchmark(path, arm):
    receipt = json.loads(path.read_text())
    if not isinstance(receipt, dict) or receipt.get('schema') != SCHEMA:
        raise ValueError('invalid_receipt')
    if receipt.get('arm') != arm:
        raise ValueError('expected_linux_then_macos')
    if receipt.get('workload') != WORKLOAD:
        raise ValueError('workloads_differ')
    machine = receipt.get('machine_id')
    if not isinstance(machine, str) or not re.fullmatch('[0-9a-f]{16,32}', machine):
        raise ValueError('invalid_machine_id')
    benchmark = benchmark_result(receipt.get('benchmark'))
    if benchmark is None:
        raise ValueError('invalid_benchmark (requires a generated-token digest)')
    return machine, benchmark


def compare_receipts(paths):
    try:
        linux, left = pair_benchmark(paths[0], 'linux-release-wheel')
        mac, right = pair_benchmark(paths[1], 'macos-baseline')
        if linux != mac:
            raise ValueError('machine_ids_differ')
        if left['prompt_tokens'] != right['prompt_tokens']:
            raise ValueError('workloads_differ')
        if (left['ids_sha256_16'] != right['ids_sha256_16']
                or ('generated_ids' in left and 'generated_ids' in right
                    and left['generated_ids'] != right['generated_ids'])):
            raise ValueError('generated_ids_differ')
    except (OSError, ValueError, OverflowError, RecursionError) as exc:
        print(f'pair refused: {exc}')
        return 1
    print(f"matched: {TOKENS} generated IDs, digest {left['ids_sha256_16']}")
    return 0


def print_row(path):
    """Print the card row of a saved receipt; refuse one that does not decode or render."""
    try:
        receipt = json.loads(path.read_text())
        if not isinstance(receipt, dict):
            raise ValueError('invalid_receipt')
        print(card_row(receipt))
    except (OSError, ValueError, OverflowError, RecursionError,
            AttributeError, KeyError, TypeError) as exc:
        print(f'row refused: {type(exc).__name__}: {exc}')
        return 1
    return 0


def asset(work, cached, name):
    path = cached / name if cached else work / name
    if not cached:
        release = VENDOR_RELEASE if name == VENDOR else WHEEL_TAG
        url = f'https://github.com/joshuaswarren/omarchy-mlx/releases/download/{release}/{name.replace("+", "%2B")}'
        subprocess.run(['curl', '-fLsS', '--max-time', '300', '-o', path, url],
                       check=True, timeout=310)
    if sha(path) != ASSETS[name]:
        raise RuntimeError('release_asset_hash_mismatch')
    return path


def site_packages(venv):
    """The site-packages tree of a venv that holds mlx_lm, or None."""
    for path in sorted((Path(venv) / 'lib').glob('python3.*/site-packages')):
        if (path / 'mlx_lm').is_dir():
            return path
    return None


def interpreter_site():
    """The site-packages tree of the running interpreter, or None."""
    spec = importlib.util.find_spec('mlx_lm')
    if spec is None or not spec.submodule_search_locations:
        return None
    return Path(list(spec.submodule_search_locations)[0]).parent


def patch_state(site):
    """The mlx-lm patch state of one site-packages tree.

    ``series_present`` says the completion record is there, and the marker
    count says the patched code is really there. ``state`` says what the
    row means: ``patched`` for the Linux release arm, which applies the
    series, and ``stock`` for the macOS baseline arm, which does not.

    Three cases are ``unreadable`` and the run is refused: a site the kit
    cannot read, a file it cannot read, and a tree that carries markers
    without the completion record. A record alone proves nothing either,
    so a record without a single marker is ``unreadable`` too.
    """
    if site is None or not (site / 'mlx_lm').is_dir():
        return {'state': 'unreadable', 'series_present': False, 'record_sha256': None,
                'eager_swiglu_markers': 0}
    record = site / 'mlx_lm' / PATCH_RECORD
    markers = 0
    for path in sorted((site / 'mlx_lm').rglob('*.py')):
        try:
            markers += path.read_text(errors='replace').count(PATCH_MARKER)
        except OSError:
            return {'state': 'unreadable', 'series_present': record.is_file(),
                    'record_sha256': None, 'eager_swiglu_markers': markers}
    present = record.is_file()
    if present and markers == 0 or not present and markers:
        state = 'unreadable'
    else:
        state = 'patched' if present else 'stock'
    return {'state': state, 'series_present': present,
            'record_sha256': sha(record) if present else None,
            'eager_swiglu_markers': markers}


def stock_state(site):
    """The state of an arm that measures stock mlx-lm by design.

    The macOS baseline arm does not apply the series, so its row says
    ``stock``. A caller that hands the kit a patched interpreter is
    refused: the row would claim a stock baseline for a patched
    environment, and the two can never be compared.
    """
    state = patch_state(site)
    if state['state'] == 'patched':
        raise RuntimeError('reuse_runtime_carries_the_patch_series')
    if state['state'] == 'unreadable':
        raise RuntimeError('mlx_lm_patch_state_unreadable')
    state['state'] = 'stock'
    return state


def patch_series_script(kit_root=None):
    """The script that applies the vendored mlx-lm series.

    It sits beside the kit in a repo checkout and in the sealed archive:
    the archive holds the script and the patch files, so a Linux run
    works from the archive alone. An explicit path wins over both.
    """
    override = os.environ.get('MLX_OMARCHY_PATCH_SERIES')
    if override:
        return Path(override)
    root = Path(kit_root) if kit_root else ROOT
    for base in (root.parent, root):
        candidate = base / 'scripts' / 'apply-mlx-lm-patches.sh'
        if candidate.is_file():
            return candidate
    return root.parent / 'scripts' / 'apply-mlx-lm-patches.sh'


def apply_patch_series(venv, env):
    """Apply the vendored mlx-lm serve patch series to a venv.

    The kit benchmarks the installed mlx-lm. Without the series the venv
    holds the stock wheel from the vendor set, so every decode number
    understates what the packaged install gives.
    """
    script = patch_series_script()
    if not script.is_file():
        raise RuntimeError(
            'mlx_lm_patch_series_missing: stage the sealed archive '
            '(scripts/seal-qualification-kit.sh), or copy scripts/ and '
            'patches/ beside the kit; or set MLX_OMARCHY_PATCH_SERIES to '
            'scripts/apply-mlx-lm-patches.sh')
    rc, _ = command(['bash', str(script), str(venv)], env, 180)
    if rc:
        raise RuntimeError(f'mlx_lm_patch_series_exit_{rc}')


def patched_state(venv, env):
    """Apply the series to a venv and return the state it left behind.

    A run whose state cannot be read is refused rather than measured: a
    number without a known patch state cannot be compared with any other
    row.
    """
    apply_patch_series(venv, env)
    state = patch_state(site_packages(venv))
    if state['state'] != 'patched':
        raise RuntimeError('mlx_lm_patch_state_unreadable')
    return state


def setup(work, args, mac, env, receipt):
    needed = (3, 12) if mac else (3, 14)
    arch = 'arm64' if mac else 'aarch64'
    if platform.machine() != arch or sys.version_info[:2] != needed:
        raise RuntimeError(f'need_{arch}_python_{needed[0]}_{needed[1]}')
    if args.reuse_runtime:
        code = ('import importlib.metadata as m; '
                'assert all(m.version(k) == v for k,v in '
                '{"mlx":"0.32.3","mlx-lm":"0.31.3","pytest":"9.0.1","coremltools":"9.0"}.items())')
        rc, _ = command([sys.executable, '-c', code], env, 15)
        if rc:
            raise RuntimeError('existing_macos_runtime_versions_do_not_match')
        receipt['mlx_lm_patches'] = stock_state(interpreter_site())
        return Path(sys.executable), None
    print('Setting up isolated Python environment.', flush=True)
    rc, _ = command([sys.executable, '-m', 'venv', work / 'venv'], env, 45)
    if rc:
        raise RuntimeError(f'venv_setup_exit_{rc}')
    py = work / 'venv/bin/python'
    pip = [py, '-m', 'pip', 'install', '--disable-pip-version-check',
           '--no-input', '--only-binary=:all:']
    if mac:
        rc, _ = command([*pip, 'mlx==0.32.3', 'mlx-lm==0.31.3', 'pytest==9.0.1',
                         'coremltools==9.0'], env, 240)
        wheel = None
    else:
        wheel = asset(work, args.asset_dir, WHEEL)
        archive = asset(work, args.asset_dir, VENDOR)
        with tarfile.open(archive) as tar:
            tar.extractall(work, filter='data')
        opts = ['--no-index', '--find-links', work / 'vendor-0747']
        rc, _ = command([*pip, *opts, wheel, 'mlx-lm==0.31.3', 'numpy'], env, 240)
        if rc == 0:
            rc, _ = command([*pip, 'pytest==9.0.1'], env, 120)
        receipt['wheel'] = {'name': WHEEL, 'sha256': ASSETS[WHEEL], 'vendor_sha256': ASSETS[VENDOR]}
    if rc:
        raise RuntimeError(f'pip_install_exit_{rc}')
    if mac:
        receipt['mlx_lm_patches'] = stock_state(site_packages(work / 'venv'))
    else:
        receipt['mlx_lm_patches'] = patched_state(work / 'venv', env)
    return py, wheel


def verify(py, wheel, env):
    code = '''import importlib.metadata as m, json, sys
import mlx.core as mx
from mlx_provenance import installed_provenance, native_provenance
from pathlib import Path
mx.set_default_device(mx.gpu)
mx.eval(mx.array([1]) + 2)
native = len(sys.argv) == 1
p = native_provenance() if native else installed_provenance(expect_wheel=Path(sys.argv[1]))
print(json.dumps({'verified': p['verified'], 'mlx': m.version('mlx' if native else 'mlx-omarchy'),
                  'mlx_lm': m.version('mlx-lm'), 'python': sys.version.split()[0]}))
'''
    rc, out = command([py, '-c', code, *([wheel] if wheel else [])], env, 80, BENCH.parent)
    p = read_json(out)
    if rc or not p.get('mlx') or (wheel and p.get('verified') != 'match'):
        raise RuntimeError(f'gpu_or_wheel_verification_exit_{rc}')
    return p


def suite(py, work, env):
    rows, failures, skips = {}, {}, []
    paths = sorted((ROOT / 'suite').glob('test_*.py'))
    xml, events = work / 'suite.xml', work / 'suite-events.json'
    suite_env = dict(env, PYTHONPATH=str(ROOT), QUALIFY_SUITE_EVENTS=str(events))
    for path in paths:
        print(f'Suite: {path.name}', flush=True)
        xml.unlink(missing_ok=True)
        events.unlink(missing_ok=True)
        started = time.monotonic()
        rc, _ = command([py, '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
                         '-p', 'suite_events', '--junitxml', xml, path],
                        suite_env, PER_FILE_TIMEOUT, work)
        elapsed = time.monotonic() - started
        num = counts(xml.read_text()) if xml.exists() else None
        data = json.loads(events.read_text()) if events.exists() else None
        complete = bool(num and data and data['invalid'] == 0
                        and data is not None
                        and num['failed'] == len(data['failures'])
                        and num['skipped'] == len(set(data['skips'])))
        row = {'exit': rc, 'counts': num, 'ids_complete': complete,
               'seconds': round(elapsed, 1)}
        if rc == 124:
            row['timed_out'] = True
        elif rc not in (0, 1):
            row['aborted'] = True
        rows[path.name] = row
        if complete and data is not None:
            failures.update(data['failures'])
            skips.extend(data['skips'])
    return {'files': rows, 'expected_files': len(paths), 'failures': failures,
            'skips': sorted(skips), **{
                k: sum(r['counts'][k] for r in rows.values() if r['counts'])
                for k in ('passed', 'failed', 'skipped')}}


def load_model(py, work, env, path):
    if path is None:
        code = '''from huggingface_hub import snapshot_download
import sys
print(snapshot_download(sys.argv[1], revision=sys.argv[2],
    allow_patterns=['*.safetensors', '*.json', '*.txt', '*.model', '*.jinja']))'''
        rc, out = command([py, '-c', code, MODEL, REV], env, 600, work)
        if rc or not out.strip():
            raise RuntimeError(f'model_download_exit_{rc}')
        path = Path(out.strip().splitlines()[-1])
    if path.name != REV or not (path / 'config.json').is_file() or not list(path.glob('*.safetensors')):
        raise RuntimeError('model_snapshot_invalid')
    return path


def correctness_checks(rc, out, r):
    probe = read_json(out)
    ops = probe.get('ops', [])
    if not isinstance(ops, list) or any(
            not isinstance(o, dict) or not isinstance(o.get('op'), str)
            or type(o.get('pass')) is not bool or 'expected' not in o or 'actual' not in o
            for o in ops):
        raise RuntimeError('gpu_correctness_failed')
    failed = [o for o in ops if o['pass'] is False]
    checks = {'exit': rc, 'passed': len(ops) - len(failed),
              'total': len(ops), 'failed_ops': [o['op'] for o in failed]}
    r['mlx_checks'] = checks
    if rc or probe.get('available') is not True or len(ops) != 6 or len({o['op'] for o in ops}) != 6:
        raise RuntimeError('gpu_correctness_failed')
    checks['failures'] = {o['op']: {'expected': o['expected'], 'actual': o['actual']} for o in failed}
    return checks['failures']


def run_benchmark(args, work, env, py, wheel):
    model = load_model(py, work, env, args.model_dir)
    argv = [py, BENCH, '--model', model, '--prompt', PROMPT, '--tokens', str(TOKENS),
            '--temp', str(WORKLOAD['temp']), '--seed', str(WORKLOAD['seed']),
            '--warmup-tokens', str(WORKLOAD['warmup'])]
    rc, out = command([*argv, *(['--wheel', wheel] if wheel else [])], env, 180, work)
    result = benchmark_result(read_json(out)) if not rc else None
    if result is None or 'generated_ids' not in result:
        raise RuntimeError(f'decode_benchmark_exit_{rc}_or_invalid_token_evidence')
    return result


def ane_smoke_argv(py, mac):
    """The `ane` step command. On a Mac it is the bundled coreml_smoke.py;
    on Linux it is `omarchy-ane-smoke` from the venv's bin when the wheel
    ships it, else the bare name on PATH (the omarchy-ane-dkms driver's own
    script) so a machine without the new wheel entry point still reports
    the driver's real answer instead of 127."""
    if mac:
        return [py, str(BENCH.parent / 'coreml_smoke.py')]
    venv_smoke = Path(py).parent / 'omarchy-ane-smoke'
    if venv_smoke.is_file():
        return [str(venv_smoke), '--timeout', '60']
    return ['omarchy-ane-smoke', '--timeout', '60']


def run(args, work, mac, env, r):
    if args.icd:
        env.update(VK_DRIVER_FILES=str(args.icd), VK_ICD_FILENAMES=str(args.icd))
        r['icd_manifest_sha256'] = sha(args.icd)
        owner = text(['pacman', '-Qoq', args.icd])
        if owner and re.fullmatch(r'[a-z0-9_.+-]+', owner):
            version = text(['pacman', '-Q', owner])
            if version and re.fullmatch(r'[a-z0-9_.+-]+ [A-Za-z0-9_.+:-]+', version):
                r['icd_package'] = version
    py, wheel = setup(work, args, mac, env, r)
    r['versions'].update(verify(py, wheel, env))
    if args.benchmark_only:
        r['benchmark'] = run_benchmark(args, work, env, py, wheel)
        return 'benchmark_complete'
    code = 'import mlx.core as mx; mx.set_default_device(mx.gpu); exec(open("correctness.py").read())'
    rc, out = command([py, '-c', code], env, 100, BENCH.parent)
    failed = correctness_checks(rc, out, r)
    ane = ane_smoke_argv(py, mac)
    rc, out = command(ane, env, 105, work)
    r['ane'] = ane_result(rc, read_json(out), mac)
    if rc not in (0, 1, 2, 127):
        raise RuntimeError('ane_timeout_or_signal')
    r['benchmark'] = run_benchmark(args, work, env, py, wheel)
    verdict = suite_verdict(r, suite(py, work, env), mac)
    return 'gpu_correctness_failed' if failed else verdict


def suite_verdict(r, results, mac):
    r['suite'] = results
    rows = results['files']
    if (len(rows) != results['expected_files'] or not results['passed']
            or any(not row['ids_complete'] or row['exit'] not in (0, 1)
                   for row in rows.values())):
        return 'suite_incomplete'
    expected_ane = 'coreml_pass_placement_unverified' if mac else 'pass'
    if mac:
        return ('macos_baseline' if r['ane']['status'] == expected_ane
                and not results['failed'] else 'macos_baseline_with_gaps')
    ref_path = ROOT / 'm1-max-reference.json'
    if not ref_path.is_file():
        return 'reference_missing'
    baseline = json.loads(ref_path.read_text())
    if (baseline.get('schema') != 'omarchy-mlx-m1-max-reference-v1'
            or baseline.get('release') != WHEEL_TAG or baseline.get('suite_source') != SOURCE
            or baseline.get('wheel_sha256') != ASSETS[WHEEL]
            or len(baseline.get('failures', {})) != 80
            or len(set(baseline.get('skips', []))) != 81):
        return 'reference_invalid'
    results['reference'] = {'schema': baseline['schema'], 'device': baseline['device'],
                            'sha256': sha(ref_path)}
    diff = comparison(baseline, results['failures'], results['skips'])
    results.update(diff)
    if diff['new_failures']:
        return 'new_suite_failures'
    if diff['new_skips']:
        return 'new_suite_skips'
    return 'qualified' if r['ane']['status'] == expected_ane else 'ane_not_qualified'


def card_row(r):
    """One paragraph for the hardware card, built only from the receipt."""
    machine = r.get('machine') or {}
    versions = r.get('versions') or {}
    os_name = 'macOS' if r.get('arm') == 'macos-baseline' else 'Linux'
    head = f"{machine.get('chip')} ({machine.get('model')}), {os_name} {versions.get('os')}"
    if versions.get('mlx'):
        package = 'mlx' if os_name == 'macOS' else 'mlx-omarchy'
        head += f", {package} {versions['mlx']}"
    head += f", kit {r.get('release')}: {r.get('status')}"
    if r.get('error'):
        head += f" ({r['error']})"
    parts = [head]
    checks = r.get('mlx_checks')
    if checks:
        line = f"MLX checks {checks['passed']}/{checks['total']}"
        if checks.get('failed_ops'):
            line += f" (failed: {', '.join(checks['failed_ops'])})"
        parts.append(line)
    else:
        parts.append('MLX checks not run')
    results = r.get('suite')
    if results:
        line = (f"Tests {results['passed']} passed, {results['failed']} failed, {results['skipped']} skipped, "
                f"{len(results['files'])}/{results['expected_files']} files")
        if 'new_failures' in results:
            new = results['new_failures']
            line += f"; new against the M1 Max reference: {len(new)} failure{'' if len(new) == 1 else 's'}"
            if new:
                line += f" ({', '.join(sorted(new))})"
            line += f", {len(results.get('new_skips', []))} skips"
        parts.append(line)
    else:
        parts.append('Tests not run')
    bench = r.get('benchmark')
    if bench:
        parts.append(f"Decode {bench['decode_tps']:.2f} tok/s, prefill {bench['prefill_tps']:.2f} tok/s, "
                     f"{bench['generated']} tokens, ids {bench['ids_sha256_16']}")
    else:
        parts.append('Decode not run')
    ane = r.get('ane')
    parts.append(f"Neural Engine: {ane['status'] if ane else 'not run'}")
    return '. '.join(parts) + '.'


def packaged_icd(vulkan_dir=None):
    """Return the first packaged Apple Vulkan ICD manifest file, Borealis first."""
    directory = Path(PACKAGED_VULKAN_DIR if vulkan_dir is None else vulkan_dir)
    for name in PACKAGED_ICD_NAMES:
        candidate = directory / name
        if candidate.is_file():
            return candidate
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--machine-id', help='same random 16–32 hex characters on both OSes')
    parser.add_argument('--out', type=Path, help='new JSON receipt path')
    parser.add_argument('--compare', type=Path, nargs=2, metavar=('LINUX', 'MACOS'),
                        help='check a matched-token pair without running a benchmark')
    parser.add_argument('--benchmark-only', action='store_true',
                        help='run only the shared GPU decode and prefill benchmark')
    parser.add_argument('--asset-dir', type=Path, help='optional cache of the two exact GitHub release assets')
    parser.add_argument('--icd', type=Path, help='installed Apple Vulkan ICD manifest (Linux only)')
    parser.add_argument('--model-dir', type=Path, help='existing directory for the exact pinned model snapshot')
    parser.add_argument('--reuse-runtime', action='store_true',
                        help='macOS only: use the calling interpreter with exact pinned packages, no install')
    parser.add_argument('--diagnostics', type=Path, help='optional private failure log; do not share')
    parser.add_argument('--row', type=Path, metavar='RECEIPT', help='print the card row of a saved receipt')
    args = parser.parse_args()
    if args.row:
        if any(value for key, value in vars(args).items() if key != 'row'):
            parser.error('--row cannot be combined with run options')
        return print_row(args.row)
    if args.compare:
        if any(value for key, value in vars(args).items() if key != 'compare'):
            parser.error('--compare cannot be combined with run options')
        return compare_receipts(args.compare)
    if not args.machine_id or not args.out:
        parser.error('--machine-id and --out are required to run qualification')
    if not re.fullmatch('[0-9a-f]{16,32}', args.machine_id):
        parser.error('machine-id must be 16–32 lowercase hex characters; use a random ID, never a serial')
    if args.out.exists():
        parser.error('receipt already exists; choose a fresh path')
    kind = platform.system()
    if kind not in ('Linux', 'Darwin'):
        parser.error('Linux or macOS required')
    mac = kind == 'Darwin'
    if not mac and not args.icd:
        packaged = packaged_icd()
        if packaged is not None:
            args.icd = packaged
        else:
            parser.error('set --icd to the installed Apple Vulkan JSON manifest')
    if mac and args.icd:
        parser.error('--icd is Linux only')
    if args.reuse_runtime and (not mac or not args.model_dir):
        parser.error('--reuse-runtime requires macOS and an existing --model-dir')
    for option in ('asset_dir', 'icd', 'model_dir'):
        path = getattr(args, option)
        if path:
            setattr(args, option, path.resolve())
    env = {k: v for k, v in os.environ.items() if not k.startswith(
        ('MLX_', 'VK_', 'MESA_', 'AGX_', 'GALLIUM_', 'PYTEST_', 'PIP_', 'DYLD_', 'LD_'))
        and k not in ('PYTHONPATH', 'PYTHONHOME', 'DEVICE', 'VIRTUAL_ENV', 'QUALIFY_PRIVATE_LOG')}
    env.update(DEVICE='gpu', MLX_ENABLE_TF32='0', PYTHONNOUSERSITE='1',
               PYTEST_DISABLE_PLUGIN_AUTOLOAD='1', PIP_CONFIG_FILE=os.devnull,
               PIP_NO_CACHE_DIR='1', PYTHONDONTWRITEBYTECODE='1',
               HF_HUB_DISABLE_TELEMETRY='1', DO_NOT_TRACK='1')
    if args.model_dir:
        env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    if args.diagnostics:
        fd = os.open(args.diagnostics, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.close(fd)
        env['QUALIFY_PRIVATE_LOG'] = str(args.diagnostics.resolve())
    if mac:
        machine = {'model': text(['sysctl', '-n', 'hw.model']),
                   'chip': text(['sysctl', '-n', 'machdep.cpu.brand_string'])}
    else:
        dtroot = Path('/proc/device-tree')
        compat = (dtroot / 'compatible').read_bytes().decode().split('\0') if dtroot.exists() else []
        machine = {'model': next((x for x in compat if re.fullmatch(r'apple,j\w+', x)), None),
                   'chip': next((x for x in compat if re.fullmatch(r'apple,t\d+', x)), None)}
    r = {'schema': SCHEMA, 'machine_id': args.machine_id,
         'machine': machine, 'arm': 'macos-baseline' if mac else 'linux-release-wheel',
         'utc': dt.datetime.now(dt.timezone.utc).isoformat(),
         'release': TAG, 'suite_source': SOURCE,
         'versions': {'os': platform.mac_ver()[0] if mac else platform.release()},
         'workload': WORKLOAD,
         'ane': None, 'mlx_checks': None, 'suite': None, 'benchmark': None}
    with tempfile.TemporaryDirectory(prefix='mlx-qualification-', dir=args.out.parent) as tmp:
        try:
            if not machine['chip']:
                raise RuntimeError('apple_chip_unidentified')
            r['status'] = run(args, Path(tmp), mac, env, r)
        except (OSError, ValueError, RuntimeError, tarfile.TarError, subprocess.SubprocessError) as exc:
            r['status'] = ('gpu_correctness_failed' if (r['mlx_checks'] or {}).get('failures')
                           else 'incomplete')
            r['error'] = str(exc) if type(exc) is RuntimeError else type(exc).__name__
    with args.out.open('x') as f:
        json.dump(r, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')
    print(f"{r['arm']}: {r['status']} — {args.out}")
    print(f"Card row: {card_row(r)}")
    return 0 if r['status'] in ('qualified', 'macos_baseline', 'benchmark_complete') else 1


if __name__ == '__main__':
    raise SystemExit(main())
