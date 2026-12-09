// Rust step runner — same loop as runner.cpp via the C ABI shim.
// Build: rustc -O runner.rs -L<libdir> -lmlxstep -o step_rs
use std::ffi::{c_char, c_int, CString};
use std::fs::File;
use std::io::Write;
use std::time::Instant;

#[repr(C)]
struct MlxStep {
    _private: [u8; 0],
}
extern "C" {
    fn mlx_step_open(pf: *const c_char, st: *const c_char, ids: *const c_char) -> *mut MlxStep;
    fn mlx_step_token(s: *mut MlxStep, next: *mut i32) -> c_int;
    fn mlx_step_close(s: *mut MlxStep);
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 5 {
        eprintln!("usage: step_rs <prefill> <step> <ids.txt> <n> [out.ndjson]");
        std::process::exit(2);
    }
    let pf = CString::new(a[1].as_str()).unwrap();
    let st = CString::new(a[2].as_str()).unwrap();
    let ids = CString::new(a[3].as_str()).unwrap();
    let n: u32 = a[4].parse().unwrap();

    let s = unsafe { mlx_step_open(pf.as_ptr(), st.as_ptr(), ids.as_ptr()) };
    assert!(!s.is_null(), "mlx_step_open failed");

    let mut out = File::create(if a.len() > 5 { &a[5] } else { "/dev/null" }).unwrap();
    let mut wall_ns: u128 = 0;
    for i in 0..n {
        let t = Instant::now();
        let mut nxt: i32 = 0;
        let rc = unsafe { mlx_step_token(s, &mut nxt) };
        let dt = t.elapsed().as_nanos();
        assert_eq!(rc, 0);
        wall_ns += dt;
        writeln!(out, "{{\"runner\":\"rust\",\"i\":{},\"id\":{},\"wall_ms\":{:.6}}}",
                 i, nxt, dt as f64 / 1e6).unwrap();
    }
    unsafe { mlx_step_close(s) };
    let ms_tok = wall_ns as f64 / 1e6 / n as f64;
    eprintln!("rust: n={} wall={:.3}ms/tok tok/s={:.1}", n, ms_tok, 1000.0 / ms_tok);
}
