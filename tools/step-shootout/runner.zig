// Zig step runner — same loop as runner.cpp via the C ABI shim.
// Build: zig build-exe runner.zig -O ReleaseFast -lc -lmlxstep -Lout
// NDJSON goes to stderr (harness redirects); summary to the last line.
const std = @import("std");

const MlxStep = opaque {};
extern "c" fn mlx_step_open(path: [*:0]const u8) ?*MlxStep;
extern "c" fn mlx_step_token(s: *MlxStep, tok: i32, pos: i64, next: *i32) c_int;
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
    if (av.len < 4) return 2;
    const path = std.mem.sliceTo(av[1], 0);
    const n = std.fmt.parseInt(u32, std.mem.sliceTo(av[2], 0), 10) catch return 2;
    var tok: i32 = 0;
    if (av.len > 4)
        tok = std.fmt.parseInt(i32, std.mem.sliceTo(av[4], 0), 10) catch 0;

    const s = mlx_step_open(path) orelse {
        std.debug.print("open failed: {s}\n", .{mlx_step_err()});
        return 1;
    };
    defer mlx_step_close(s);

    var wall_ns: u64 = 0;
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        const a = mono_ns();
        var nxt: i32 = 0;
        if (mlx_step_token(s, tok, @intCast(i), &nxt) != 0) return 1;
        const dt = mono_ns() - a;
        wall_ns += dt;
        tok = nxt;
        std.debug.print("{{\"runner\":\"zig\",\"i\":{d},\"id\":{d},\"wall_ms\":{d:.6}}}\n", .{ i, tok, @as(f64, @floatFromInt(dt)) / 1e6 });
    }
    const ms_tok = @as(f64, @floatFromInt(wall_ns)) / 1e6 / @as(f64, @floatFromInt(n));
    std.debug.print("zig: n={d} wall={d:.3}ms/tok tok/s={d:.1}\n", .{ n, ms_tok, 1000.0 / ms_tok });
    return 0;
}
