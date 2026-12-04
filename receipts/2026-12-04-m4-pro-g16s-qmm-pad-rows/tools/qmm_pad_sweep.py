import mlx.core as mx, time, os
def t(f,n=15):
    for _ in range(2): mx.eval(f())
    mx.synchronize(); t0=time.perf_counter()
    for _ in range(n): mx.eval(f())
    mx.synchronize(); return (time.perf_counter()-t0)/n*1e3
shapes=[(4096,4096,2),(4096,12288,2),(12288,4096,1),(4096,1024,2)]
Ws={}
for K,N,_ in shapes:
    w=mx.random.normal((N,K)).astype(mx.bfloat16); Ws[(K,N)]=mx.quantize(w,group_size=64,bits=4)
def layer(M,P=None):
    tot=0
    for K,N,mult in shapes:
        wq,s,b=Ws[(K,N)]
        a=mx.random.normal((M,K)).astype(mx.bfloat16); mx.eval(a)
        if P is None or P==M: f=lambda: mx.quantized_matmul(a,wq,s,b,transpose=True,group_size=64,bits=4)
        else: f=lambda: mx.quantized_matmul(mx.pad(a,((0,P-M),(0,0))),wq,s,b,transpose=True,group_size=64,bits=4)[:M]
        tot+=t(f)*mult
    return tot
r=lambda M,q: -(-M//q)*q
for M in [int(x) for x in os.environ.get("MS","33,40,48,63,64,65,80,96,100,127,128,129,160,200,255,256,300,384,450,511,512,600,1000,1023").split(",")]:
    row=f"M={M:4d} plain={layer(M):.2f}"
    for q in (16,32,64,128):
        P=r(M,q)
        if P!=M: row+=f" p{q}->{P}={layer(M,P):.2f}"
    print(row,flush=True)
