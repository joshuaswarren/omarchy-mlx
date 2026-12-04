import mlx.core as mx, time, os
def t(f,n=10):
    for _ in range(3): mx.eval(f())
    mx.synchronize(); t0=time.perf_counter()
    for _ in range(n): mx.eval(f())
    mx.synchronize(); return (time.perf_counter()-t0)/n*1e3
shapes=[(4096,4096,2),(4096,12288,2),(12288,4096,1),(4096,1024,2)]
Ws={}
for K,N,_ in shapes:
    w=mx.random.normal((N,K)).astype(mx.bfloat16)*0.05; Ws[(K,N)]=mx.quantize(w,group_size=64,bits=4)
arm=os.environ.get("MLX_OMARCHY_QMM_FUSED_Q4","unset")
for M in [int(x) for x in os.environ.get("MS","1023,2048").split(",")]:
    tot=0; err=0; row=[]
    for K,N,mult in shapes:
        wq,s,b=Ws[(K,N)]
        a=mx.random.normal((M,K)).astype(mx.bfloat16); mx.eval(a)
        f=lambda: mx.quantized_matmul(a,wq,s,b,transpose=True,group_size=64,bits=4)
        ms=t(f); tot+=ms*mult; row.append(f"{ms:.2f}")
        y=f().astype(mx.float32); r=a.astype(mx.float32)@mx.dequantize(wq,s,b,group_size=64,bits=4).astype(mx.bfloat16).astype(mx.float32).T
        err=max(err,((y-r).abs().max()/r.abs().max()).item())
    print(f"arm={arm} M={M} per-shape={' '.join(row)} layer={tot:.2f}ms relmax={err:.2e}",flush=True)
