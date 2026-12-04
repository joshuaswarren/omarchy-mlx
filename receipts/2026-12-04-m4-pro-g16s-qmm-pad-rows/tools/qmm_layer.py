import mlx.core as mx, time, os
def t(f,n=20):
    for _ in range(3): mx.eval(f())
    mx.synchronize(); t0=time.perf_counter()
    for _ in range(n): mx.eval(f())
    mx.synchronize(); return (time.perf_counter()-t0)/n*1e3
shapes=[(4096,4096,2),(4096,12288,2),(12288,4096,1),(4096,1024,2)]
Ws={}
for K,N,_ in shapes:
    w=mx.random.normal((N,K)).astype(mx.bfloat16); Ws[(K,N)]=mx.quantize(w,group_size=64,bits=4)
for M in [8,9,12,24,31,40,80,100,160,200,255,256,1023]:
    tot=0; md=0
    for K,N,mult in shapes:
        wq,s,b=Ws[(K,N)]
        a=mx.random.normal((M,K)).astype(mx.bfloat16); mx.eval(a)
        f=lambda: mx.quantized_matmul(a,wq,s,b,transpose=True,group_size=64,bits=4)
        tot+=t(f)*mult
        y=f(); r=(a.astype(mx.float32)@mx.dequantize(wq,s,b,group_size=64,bits=4).astype(mx.float32).T)
        md=max(md, (y.astype(mx.float32)-r).abs().max().item()/max(r.abs().max().item(),1e-6))
    print(f"M={M:4d} pad={os.environ.get('MLX_OMARCHY_QMM_PAD_ROWS','unset')} layer_qmm={tot:.2f}ms relmaxerr={md:.2e}",flush=True)
