# M5 Max parity benchmark runbooks

Run the [M4 chart’s eight categories](https://x.com/martiano/status/2137602535280017548) on **one physical Mac**. Run setup and steps 1–8 on macOS, repeat on Omarchy, then pair the 19 readings by metric ID. **100% means equal to macOS on this M5 Max.** The M4 percentages are chart references, never denominators. This measures the system, not the [MLX release gates](parity-contract.md).

## Identify the Mac and reserve the session

Use the [14-inch 2026 MacBook Pro, 128 GB unified memory](../receipts/2026-12-14-qwen38-27b-4bit-32768-m5max/README.md), Apple M5 Max, 18 CPU cores and [40 GPU cores, G17C B1](../receipts/2026-12-02-m5-gather-qmm-coopmat16-bf16.md). The [board definition](https://github.com/aurora-silicon/linux/blob/caf43af301d0d7b63c4f836ea5624a58ecd5d0e0/arch/arm64/boot/dts/apple/t6050-k114c.dts) maps **Mac17,11** to **K114c**, SoC **T6050**. Match both `apple,k114c` and `apple,t6050`; the SoC alone does not identify the Max. Use native arm64 macOS **27.2.1** and aarch64 Omarchy Linux with the Aurora GPU and video drivers. A different OS build or hardware configuration starts a separate series.

1. Reserve both boots and the OS switch. Stop serving requests and other GPU work. Use the local desktop, AC power with the battery settled -- at its charge limit with the pack neither charging nor discharging, not "full": a charge-limited Mac never reports `Full`, so raise the limit or wait for it to stop moving -- built-in display only, fixed 60 Hz, automatic brightness and Low Power Mode off. Record the initial display, idle and power settings. The runners temporarily set half brightness and Linux `balanced`, and pause Linux idle handling. Check restoration after every run, including errors.
2. Use the internal NVMe for `/var/tmp`. Allow for the tool cache and an 8 GiB scratch **file** with at least 20% of the filesystem still free. Never pass a disk device to fio. Inspect `df` and the backing volume before proceeding.
3. From the same clean `omarchy-mlx` commit on each OS, open Bash as the logged-in desktop user. Run the blocks in order in that shell. Use a new anonymous pair label for each complete comparison, identical across boots. No serial, hostname or account name.

```bash
set -euo pipefail
umask 077
PAIR=p01
BASE=$(mktemp -d /var/tmp/m5-parity.XXXXXXXX)
case $(uname -s) in
  Darwin) SIDE=macos ;;
  Linux)  SIDE=omarchy ;;
  *) exit 1 ;;
esac
OUT=$BASE/$SIDE
mkdir "$OUT"
printf '%s\n' "$PAIR" > "$OUT/pair"
git rev-parse HEAD > "$OUT/source"
export BASE SIDE OUT
printf 'Private capture: %s\n' "$OUT"
df -h "$BASE"
if [[ $SIDE == macos ]]; then
  test "$(uname -m)" = arm64
  test "$(sw_vers -productVersion)" = 27.2.1
  test "$(sysctl -n hw.model)" = Mac17,11
  test "$(sysctl -n machdep.cpu.brand_string)" = 'Apple M5 Max'
  test "$(sysctl -n hw.physicalcpu)" = 18
  test "$(sysctl -n hw.memsize)" = 137438953472
  { sw_vers; sysctl hw.model machdep.cpu.brand_string hw.physicalcpu hw.memsize
    system_profiler SPDisplaysDataType | grep -E 'Chipset Model|Total Number of Cores'
    pmset -g batt; } | tee "$OUT/platform.txt"
else
  test "$(uname -m)" = aarch64
  test "$(nproc)" = 18
  tr '\0' '\n' < /proc/device-tree/compatible > "$OUT/compatible"
  grep -Fx apple,k114c "$OUT/compatible"
  grep -Fx apple,t6050 "$OUT/compatible"
  { uname -r; cat "$OUT/compatible"; nproc; grep MemTotal /proc/meminfo
    pacman -Q ffmpeg mesa-aurora vulkan-aurora util-linux
    fincore --version; powerprofilesctl get; findmnt -T "$BASE" -no SOURCE,FSTYPE
    vulkaninfo --summary | grep -E 'deviceName|driverInfo'
    ffmpeg -version; sha256sum /usr/bin/ffmpeg; } | tee "$OUT/platform.txt"
  grep -F 'G17C B1' "$OUT/platform.txt"
  ffmpeg -hide_banner -hwaccels | grep -x vaapi
  printf '%s\n' "XDG_RUNTIME_DIR=$XDG_RUNTIME_DIR" "WAYLAND_DISPLAY=$WAYLAND_DISPLAY" \
    "HYPRLAND_INSTANCE_SIGNATURE=$HYPRLAND_INSTANCE_SIGNATURE" > "$BASE/gui.env"
fi
```

Confirm the GPU core count on macOS and the physical memory configuration before continuing. Linux `MemTotal` excludes reserved memory. Record firmware, kernel build/hash, Mesa and Vulkan device/driver, power and thermal state alongside `platform.txt`. Keep device-specific details private.

## Stage the pinned tools once per boot

Use [Mac Lab `bench-4`, schema 1](https://github.com/omacom/omarchy-maclab/blob/a4dad465fb9ff4572f5d8586186ed2598dfa86dd/internal/agent/tests/bench/sets/bench-4.json), not the default set. The manifest fixes each archive, fixture, URL, size and SHA-256. Only preparation needs network access.

- The command examples use Bash **5.3.0**, Git **2.39.5** and CPython **3.11.2** (standard library). Record the installed versions, including the Linux runner's system Python, which must be at least 3.11.
- macOS: Go **1.27.1** for the local entry point.
- Omarchy: `sudo`, GNU `timeout`, `runuser`, `fincore`, `powerprofilesctl`, `hyprctl`, `vulkaninfo` and the FFmpeg build in step 1.

```bash
REV=a4dad465fb9ff4572f5d8586186ed2598dfa86dd
LAB=$BASE/omarchy-maclab
git clone --no-checkout https://github.com/omacom/omarchy-maclab.git "$LAB"
git -C "$LAB" checkout --detach "$REV"
git -C "$LAB" rev-parse HEAD > "$OUT/maclab"
grep -Fx "$REV" "$OUT/maclab"
BENCH=$LAB/internal/agent/tests/bench
SPEC=$BENCH/sets/bench-4.json
export BENCH SPEC
{ git --version; python3 --version; bash --version
  if [[ $SIDE == omarchy ]]; then
    /usr/bin/python3 --version; timeout --version; runuser --version
    echo "95d81ee056bf244d9b1912454574bffd77224969f55e707db91720e4fd16bc6d  $BENCH/bench.py" | sha256sum -c -
  fi
} > "$OUT/tools.txt"
python3 - "$SPEC" "$SIDE" "$BASE" <<'PY'
import hashlib, json, pathlib, shutil, sys, urllib.request
spec, side, root = sys.argv[1:]
root = pathlib.Path(root)
cache = root / 'artifacts'
cache.mkdir(exist_ok=True)
raw = pathlib.Path(spec).read_bytes()
if hashlib.sha256(raw).hexdigest() != '7beba43b91374fd04239ec2b9229ae7cfc1e7ffddaea0963482506f8226d53dd':
    sys.exit('wrong bench-4 manifest')
files = [f for f in json.loads(raw)['files'][side]
         if f['id'] not in ('clpeak', 'ane-bench', 'mlx-bench')]
if len(files) != {'macos': 14, 'omarchy': 12}[side]:
    sys.exit('unexpected file selection')
assets = []
for f in files:
    path = cache / f['sha256']
    print(f['id'], f['version'], flush=True)
    if not path.exists():
        with urllib.request.urlopen(f['url'], timeout=120) as src, path.open('xb') as dst:
            shutil.copyfileobj(src, dst)
    with path.open('rb') as src:
        if path.stat().st_size != f['size'] or hashlib.file_digest(src, 'sha256').hexdigest() != f['sha256']:
            sys.exit('wrong asset: ' + f['id'])
    assets.append({'name': f['id'], 'sha256': f['sha256']})
(root / side / 'assets.json').write_text(json.dumps(assets, indent=2))
PY
```

If a URL has moved, stage the original file from a trusted cache as `$BASE/artifacts/<sha256>` and rerun the Python block. Do not change the digest, install a newer package or use a different model.

### macOS only: build the local entry point

Use `Runner.Run` with the selected metrics. Do not enroll the Mac or call `Boot`. This helper lives in the temporary checkout so Go can import its internal packages. It writes the native `bench.json` and `bench-conditions.json` locally.

```bash
test "$(go env GOVERSION)" = go1.27.1
go version >> "$OUT/tools.txt"
cat > "$LAB/localbench.go" <<'GO'
package main
import (
    "context"
    "encoding/json"
    "log"
    "os"
    "time"
    "github.com/omacom/omarchy-maclab/internal/api"
    "github.com/omacom/omarchy-maclab/internal/macosrunner"
)
func main() {
    if len(os.Args) < 3 { log.Fatal("need output directory and metrics") }
    run := api.MacOSRun{Set: "bench-4", Tier: api.TierExtended, Metrics: os.Args[2:]}
    if err := json.NewDecoder(os.Stdin).Decode(&run.Artifacts); err != nil { log.Fatal(err) }
    ctx, cancel := context.WithTimeout(context.Background(), time.Hour)
    defer cancel()
    r := macosrunner.Runner{Dir: os.Args[1], Log: log.Printf}
    result, err := r.Run(ctx, &run)
    if err != nil { log.Fatal(err) }
    if result.State != macosrunner.Succeeded || !result.Conditions.Restored || ctx.Err() != nil {
        log.Fatal("incomplete run or settings not restored")
    }
}
GO
(cd "$LAB" && go build -mod=readonly -o "$BASE/localbench" localbench.go)
```

### Both systems: define `measure` once

On Linux, inspect the pinned `bench.py` before running it with `sudo`. It needs `/run/lab-bench.lock` and access to power and backlight controls. It runs Chrome as the desktop user in a fresh profile. The three extra Linux switches select Vulkan and Skia Graphite for that profile. macOS uses the console user and the native Chrome defaults.

```bash
measure() {
  if [[ $SIDE == omarchy ]]; then sudo -v; fi
  python3 - "$@" <<'PY'
import datetime, fcntl, json, os, pathlib, pwd, subprocess, sys
base, out = (pathlib.Path(os.environ[k]) for k in ('BASE', 'OUT'))
side, spec = os.environ['SIDE'], os.environ['SPEC']
name, *ids = sys.argv[1:]
metrics = {m['id']: m for m in json.loads(pathlib.Path(spec).read_text())['metrics']}
if not ids or len(set(ids)) != len(ids) or not set(ids) <= metrics.keys():
    sys.exit('bad metric selection')
d = out / name
d.mkdir()
if side == 'macos':
    (d / 'artifacts').symlink_to(base / 'artifacts')
    cmd = [base / 'localbench', d, *ids]
else:
    linux = '''
import os, runpy, sys, tempfile
b = runpy.run_path(sys.argv[1])
b['BROWSER_FLAGS'].extend(['--use-angle=vulkan', '--enable-skia-graphite',
                           '--skia-graphite-dawn-backend=vulkan'])
with tempfile.TemporaryDirectory(dir='/var/tmp') as work:
    os.umask(0o022)
    os.chmod(work, 0o755)
    sys.exit(b['main'](['--work', work, *sys.argv[2:]]))
'''
    cmd = ['sudo', '-n', 'timeout', '-k', '60s', '3600s', '/usr/bin/python3', '-IB',
           '-c', linux, os.environ['BENCH'] + '/bench.py', '--set', spec, '--list', 'full',
           '--only', ','.join(ids), '--cache', base / 'artifacts', '--out', d / 'bench.json',
           '--gui-user', pwd.getpwuid(os.getuid()).pw_name, '--gui-env-file', base / 'gui.env']
def now():
    return datetime.datetime.now(datetime.UTC).isoformat()
with open('/tmp/m1-gpu.lock', 'a') as lock, (out / 'assets.json').open() as assets, \
        (d / 'command.log').open('x') as log:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    print(now(), list(map(str, cmd)), file=log, flush=True)
    rc = subprocess.run(cmd, stdin=assets, stdout=log, stderr=log).returncode
    print(now(), 'exit', rc, file=log)
if rc:
    sys.exit(f'{name}: exit {rc}, inspect {d}')
rows = json.loads((d / 'bench.json').read_text())
for r in rows:
    print(r['metric'], r['value'], r['unit'], r['reason'] or 'OK')
if sorted(r['metric'] for r in rows) != sorted(ids) or any(r['reason'] for r in rows):
    sys.exit('incomplete category')
(d / 'complete').write_text(now() + '\n')
PY
}
```

Wait for CPU use below 5% and a stable idle temperature before starting each category. Leave the runners' cool-downs intact: up to 60 seconds for the hottest sensor to drop below 50 °C, or 30 seconds without sensors. Run each block once per boot, in the same order. Every `measure` call creates a new directory; never overwrite a failed attempt. Check the printed IDs, units and `OK` status against the step before continuing.

## 1. Video Decode

Use FFmpeg **9.1** with VideoToolbox on macOS. `bench-4` uses the host FFmpeg on Linux; pin **9.1** for this series and record its package revision and binary hash. Require VA-API over V4L2 request, an Apple render node and a media device. The runner checks the first 30 hardware frames against software on Linux before timing.

```bash
if [[ $SIDE == omarchy ]]; then
  /usr/bin/ffmpeg -version | grep -E '^ffmpeg version (n)?9\.1([ -]|$)'
  ls /dev/dri/renderD* /dev/media*
fi
measure video decode-h264-1080p decode-hevc-4k
```

Expect two `frames/s` readings: `bbb-1080p-10s` (600 H.264 frames) and `jellyfin-4k-8bit-40m` (1,797 HEVC frames). Require all frames, zero decode errors and hardware output surfaces. Reject software fallback. M4 reference: **278.8%**.

## 2. Energy

Check AC and charging state again. The Energy gate refuses a pack that is still moving either way, so it reads the battery's power channel (`power_now`, else `current_now` times `voltage_now`) and requires it at or under 0.5 W. Settle it first rather than watching the `status` word.

Read whole-machine SMC `PSTR` protocol **1**, sampled once per second by `smc-power` **0.2.0-rc.24** on macOS or `macsmc-hwmon` on Linux. Keep the screen on at half brightness.

```bash
if [[ $SIDE == macos ]]; then pmset -g batt; else
  # A supply that lacks an attribute is normal; this must not stop the block.
  grep -s . /sys/class/power_supply/*/{status,power_now,current_now,voltage_now,charge_control_end_threshold} || true
  grep -Ei 'PSTR|total system power' /sys/class/hwmon/hwmon*/power*_label
fi
measure energy power-idle power-playback-1080p power-all-core
```

Expect mean **W** over 60 seconds idle, then **J** for real-time playback of all 600 H.264 frames and **J** for CoreMark 1.01 on all cores (each runs `ceil(4000000 / cores)` iterations). Task joules are mean watts times elapsed seconds. Reject charging or missing sensors. **Lower is better** for all three. M4: **143.6%**.

## 3. NVMe

Check free space again after staging. Use fio **3.43**, direct I/O, one prefilled 8 GiB file shared by the four jobs. The pinned Linux build is Mac Lab `v0.2.0-rc.29`, the macOS build `v0.2.0-rc.24`.

```bash
df -h /var/tmp
if [[ $SIDE == omarchy ]]; then command -v fincore; fi
measure nvme fio-seq-read fio-seq-write fio-rand-read-4k fio-rand-write-4k
```

Expect sequential read/write at 1 MiB in `MB/s`, then random 4 KiB read/write in `kIOPS` (`psync`, depth 1, 32 disjoint 256 MiB ranges, 30 s per direction). Keep disk size and fill percentage. Reject a missing cache check or more than 10% cached on Linux. Confirm scratch removal. M4: **112.3%**.

## 4. GPU Compute

Use `llama-bench` from llama.cpp **b12651**, SmolLM3 3B **Q4_K_M** GGUF, SHA-256 `8334b850b7bd46238c16b0c550df2138f0889bf433809008cc17a8b05761863e`. This is the chart's GPU AI workload, not MLX matmul, CPU generation or clpeak.

```bash
grep -F 8334b850b7bd46238c16b0c550df2138f0889bf433809008cc17a8b05761863e "$OUT/assets.json"
measure gpu llama-prompt-gpu llama-gen-gpu
```

Expect separate 512-token prompt and 128-token generation rates in `tokens/s`. Check the private log for all layers offloaded (`-ngl 999`), `-t 4 --poll 0 -fa 1`, Metal on macOS and Vulkan on Omarchy. Reject partial offload or a software device. M4: **101.3%**.

For this category alone, `python3 benchmarks/par-m5/llama.py {macos,omarchy,score} "$BASE"` runs the same pinned `llama-bench` through each system's Mac Lab runner into `$BASE/<side>/gpu/`, refuses a missing or software Vulkan device, a partial offload, an inherited `VK_DRIVER_FILES` and a device that does not reopen, and `score` prints the paired receipt and grades the two ratios at 101.3%.

## 5. RAM

Use STREAM **5.10**, Mac Lab `v0.2.0-rc.24`, clang `-O2`. Close memory-intensive applications and check for paging. Each double array is at least four times the largest cache (96 MiB cache floor).

```bash
if [[ $SIDE == macos ]]; then vm_stat; else free -h; fi
measure ram stream-triad stream-copy
```

Require STREAM validation and both Triad and Copy in decimal `GB/s`. Do not substitute the Scale or Add lines. M4: **98.8%**.

## 6. CPU

Use CoreMark **1.01** (Mac Lab `v0.2.0-rc.24`, clang `-O2`) and 7-Zip **26.06** (Linux package **26.06-1**). Verify all cores are available; do not pin to a subset.

```bash
if [[ $SIDE == macos ]]; then sysctl -n hw.ncpu; else nproc; fi
measure cpu coremark-single coremark-all 7zip
```

Expect validated CoreMark `iterations/s` for one thread and one per core, then the 7-Zip benchmark's total rating in `MIPS` (`7zz b` on macOS, `7z b` on Linux). M4: **97.5%**.

## 7. Web

Use Chrome for Testing **157.0.8103.78** arm64 on both systems. The runner serves the pinned pages over loopback and opens a fresh headless GPU profile at 1920 × 1080, device pixel ratio 2. Keep the desktop session active.

```bash
measure web speedometer jetstream
```

Expect two `score` values: Speedometer **3.1** and JetStream **2.2**. Check for hardware rendering and 60 Hz (54–66 Hz accepted). Speedometer measures refresh while redrawing a full-screen canvas; JetStream uses the blank-page probe. Reject a software renderer. M4: **about 95.4%**.

## 8. GPU Web/2D

Keep the same Chrome **157.0.8103.78**, GPU switches and viewport. Use MotionMark **1.3**, not the Web scores from step 7.

```bash
measure gpu2d motionmark
```

Require the canvas draw probe at 54–66 Hz, a hardware renderer, and one MotionMark `score`. Confirm power, display and idle settings are restored. M4: **about 90.9%**.

## Expected receipt and comparison

Keep one private directory per side (`macos/` or `omarchy/`). The root holds `pair`, `source` (this repo's commit), `maclab` (runner commit), `platform.txt`, `tools.txt` and `assets.json` (array of `{name, sha256}`). Each of `video/`, `energy/`, `nvme/`, `gpu/`, `ram/`, `cpu/`, `web/` and `gpu2d/` contains:

- `command.log`: UTC start, exact invocation, output and exit status. On macOS the native tool transcripts are in `bench.log`. `complete` records UTC completion only after a successful exit and the full selection.
- `bench-conditions.json`: one object with `on_ac`, `cpu_busy_percent`, `backlight_percent`; check `power_profile` and `refused` on Linux, `low_power_mode` on macOS. Preserve refresh, disk and battery fields where present.
- `bench.json`: array of [native metric rows](https://github.com/omacom/omarchy-maclab/blob/a4dad465fb9ff4572f5d8586186ed2598dfa86dd/internal/macosrunner/perf.go). A successful row has a positive finite `value` and null `reason`. A failed row has null `value` and a reason code, for example `fell_back`, `no_driver` or `not_on_ac`.

| Row fields | Type and meaning |
| --- | --- |
| `set`, `metric`, `category`, `version`, `unit` | Strings from `bench-4`, including the manifest's native category, e.g. `Power` for Energy |
| `value`, `spread` | Number or null, in the metric's unit |
| `higher_is_better` | Boolean, false only for the three Energy metrics |
| `seconds`, `cool_down` | Numbers in seconds |
| `api` | Backend string where specified, otherwise absent or null |
| `capacity`, `fill` | Storage only: disk size in whole GB and fill percentage; otherwise absent or null |
| `reason` | Null or a fixed reason string |

Before leaving each boot, verify device health and restoration. On Linux, reopen the device with `vulkaninfo --summary` and check for the same G17C. On a reset, timeout, failed restoration or incomplete category, preserve the logs and stop. Do not substitute zero, skip a metric or splice in another machine's reading.

```bash
if [[ $SIDE == omarchy ]]; then
  vulkaninfo --summary | grep 'G17C B1' | tee "$OUT/reopen.txt"
fi
python3 - "$OUT" <<'PY'
import hashlib, pathlib, sys
out = pathlib.Path(sys.argv[1])
with (out / 'SHA256SUMS').open('x') as sums:
    for p in sorted(out.rglob('*')):
        if p.is_file() and p.name != 'SHA256SUMS':
            with p.open('rb') as f:
                print(hashlib.file_digest(f, 'sha256').hexdigest(), ' ' + str(p.relative_to(out)), file=sums)
PY
```

Copy the private `macos/` directory to `$BASE/macos` on the Omarchy side. Omit the `artifacts` symlinks; never follow them or bundle the tool cache, clips or weights. Keep the Linux setup shell open for `$BASE` and `$SPEC`. Verify the physical pairing and environment notes before scoring.

```bash
for side in macos omarchy; do (cd "$BASE/$side" && sha256sum -c SHA256SUMS); done
python3 - "$BASE" "$SPEC" <<'PY'
import json, math, pathlib, statistics, sys
root = pathlib.Path(sys.argv[1])
spec = json.loads(pathlib.Path(sys.argv[2]).read_text())
mac, linux = root / 'macos', root / 'omarchy'
for key in ('pair', 'source', 'maclab'):
    v = (mac / key).read_text().strip()
    if not v or v != (linux / key).read_text().strip():
        sys.exit('unmatched ' + key)
groups = {
    'video': ('Video', 'HW Video Decode'), 'energy': ('Power', 'Energy'),
    'nvme': ('Storage', 'NVMe'), 'gpu': ('AI', 'GPU Compute'),
    'ram': ('Memory', 'RAM'), 'cpu': ('CPU', 'CPU'),
    'web': ('Web', 'Web'), 'gpu2d': ('GPU', 'GPU Web/2D')
}
def read(side, folder, expected):
    d = side / folder
    c = json.loads((d / 'bench-conditions.json').read_text())
    if (not (d / 'complete').is_file() or c.get('refused') or not c['on_ac']
            or c['cpu_busy_percent'] > 5 or c.get('backlight_percent') != 50
            or (side == linux and c.get('power_profile') != 'balanced')
            or (side == mac and c['low_power_mode'])):
        sys.exit(f'invalid conditions: {d}')
    rows = json.loads((d / 'bench.json').read_text())
    if sorted(r['metric'] for r in rows) != sorted(expected):
        sys.exit(f'wrong or duplicate metrics: {d}')
    values = {}
    for r in rows:
        m, x = expected[r['metric']], r['value']
        if (r['set'] != 'bench-4' or r['reason'] is not None
                or any(r[k] != m[k] for k in ('version', 'unit', 'category'))
                or r['higher_is_better'] is not (m['direction'] == 'higher')
                or r.get('api') != m[side.name].get('api')
                or type(x) not in (int, float) or not math.isfinite(x) or x <= 0):
            sys.exit(f"invalid {side.name} {m['id']}")
        values[m['id']] = x
    return values
scores = {}
for folder, (category, label) in groups.items():
    expected = {m['id']: m for m in spec['metrics'] if m['category'] == category}
    if category == 'AI':
        expected = {k: expected[k] for k in ('llama-prompt-gpu', 'llama-gen-gpu')}
    if category == 'GPU':
        expected = {'motionmark': expected['motionmark']}
    a, b = read(linux, folder, expected), read(mac, folder, expected)
    ratios = [a[k]/b[k] if m['direction'] == 'higher' else b[k]/a[k] for k, m in expected.items()]
    scores[label] = 100 * statistics.geometric_mean(ratios)
with (root / 'parity.json').open('x') as out:
    json.dump({'chip': 'M5 Max', 'categories': scores}, out, indent=2, allow_nan=False)
PY
cat "$BASE/parity.json"
```

`parity.json` has `chip: "M5 Max"` and a `categories` object with eight numeric percentages. Divide Omarchy by macOS **within each metric**, reversing the ratio for Energy. Take the geometric mean of those ratios per category and multiply by 100. Never average watts with joules or MB/s with kIOPS. Subtract the M4 reference from the M5 Max percentage to get a difference in **percentage points**. Round only for display. Share only the reviewed summary and redacted hardware, software and procedure details, not the private directories.
