// Zig step runner — same loop as runner.cpp via the C ABI shim.
// Build: zig build-exe runner.zig -O ReleaseFast -lc -lmlxstep -Lout
// NDJSON to stderr (harness redirects); summary on the last line.
const std = @import("std");

const MlxStep = opaque {};
extern "c" fn mlx_step_open(pf: [*:0]const u8, st: [*:0]const u8, ids: [*:0]const u8) ?*MlxStep;
extern "c" fn mlx_step_token(s: *MlxStep, next: *i32) c_int;
extern "c" fn mlx_step_close(s: *MlxStep) void;
extern "c" fn mlx_step_err() [*:0]const u8;

const Timespec = extern struct { sec: i64, nsec: i64 };
extern "c" fn clock_gettime(clk: c_int, ts: *Timespec) c_int;
const CLOCK_MONOTONIC: c_int = 1;

fn mono_ns() u64 {
    var ts: Timespec = undefined;
    _ = clock_gettime(CLOCK_MONOTONIC, &ts);
    return @intCast(ts.sec * 1_000_000_000 + ts.nsec);
}

pub fn main(init: std.process.Init) u8 {
    const av = init.minimal.args.vector;
    if (av.len < 5) return 2;
    const n = std.fmt.parseInt(u32, std.mem.sliceTo(av[4], 0), 10) catch return 2;

    const s = mlx_step_open(av[1], av[2], av[3]) orelse {
        std.debug.print("open failed: {s}\n", .{mlx_step_err()});
        return 1;
    };
    defer mlx_step_close(s);

    var wall_ns: u64 = 0;
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        const a = mono_ns();
        var nxt: i32 = 0;
        if (mlx_step_token(s, &nxt) != 0) return 1;
        const dt = mono_ns() - a;
        wall_ns += dt;
        std.debug.print("{{\"runner\":\"zig\",\"i\":{d},\"id\":{d},\"wall_ms\":{d:.6}}}\n", .{ i, nxt, @as(f64, @floatFromInt(dt)) / 1e6 });
    }
    const ms_tok = @as(f64, @floatFromInt(wall_ns)) / 1e6 / @as(f64, @floatFromInt(n));
    std.debug.print("zig: n={d} wall={d:.3}ms/tok tok/s={d:.1}\n", .{ n, ms_tok, 1000.0 / ms_tok });
    return 0;
}
