import numpy as np
eps=np.finfo(np.float64).eps
for N in [16,64,256,1024]:
  L=2*np.pi;x=np.arange(N)*L/N;k=np.fft.fftfreq(N,1/N)
  for kk,m in [(4,N//4),(2,N//2),(N//4,4) ]:
    if m*L/N>L/2+1e-12: continue
    U=np.cos(kk*x)[:,None]*np.ones((1,N))
    f=np.fft.ifft2(np.fft.fft2(U)*(np.exp(1j*k[:,None]*m*L/N)-1)).real
    s=np.sqrt((f**2).mean()); urms=np.sqrt((U**2).mean())
    print(f"N={N} k={kk} l={m}dx  sigma={s:.2e} max={abs(f).max():.2e} thr={10*eps*urms:.2e} zero={s<=10*eps*urms}")
