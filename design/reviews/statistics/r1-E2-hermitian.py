# Is the Gamma / du multiplier Hermitian-symmetric on kx=0? Also Gamma vs direct sum on a grid.
import numpy as np
N=16; L=2*np.pi; l=3*L/N
k=np.fft.fftfreq(N,1/N)
KX,KY=np.meshgrid(k,k,indexing='ij')
def A(q):
    out=np.full(q.shape,l,complex); m=q!=0; out[m]=(np.exp(1j*q[m]*l)-1)/(1j*q[m]); return out
mx=A(KX)*(1-np.exp(1j*KY*l)); my=A(KY)*(np.exp(1j*KX*l)-1)
# Hermitian: m(-k)=conj m(k) for all k (kx=0 column included)
idx=lambda a:(-a)%N
bad=0
for i in range(N):
  for j in range(N):
    for m in (mx,my):
      if abs(m[idx(i),idx(j)]-np.conj(m[i,j]))>1e-12: bad+=1
print("Hermitian violations (full grid):",bad)
# direct check with random band-limited real field, zero Nyquist
rng=np.random.default_rng(1)
ux=rng.standard_normal((N,N));uy=rng.standard_normal((N,N))
def band(f):
    F=np.fft.fft2(f); F[N//2,:]=0;F[:,N//2]=0; F[np.abs(KX)>N/3]=0;F[np.abs(KY)>N/3]=0; return F
Fx,Fy=band(ux),band(uy)
G=np.fft.ifft2(mx*Fx+my*Fy)
print("imag part",abs(G.imag).max())
# fine-grid evaluation of loop integral at point (0,0)
M=4096; x=np.arange(M)*L/M
def ev(F,xx,yy):
    return sum(F[a,b]*np.exp(1j*(k[a]*xx+k[b]*yy)) for a in range(N) for b in range(N))/N**2
t=np.linspace(0,l,401)
def trap(v):return np.trapz(v,t)
ex=np.array
bot=trap(ev(Fx,t,0*t)); top=-trap(ev(Fx,t,l+0*t)); rt=trap(ev(Fy,l+0*t,t)); lf=-trap(ev(Fy,0*t,t))
print("direct",(bot+top+rt+lf).real,"formula",G[0,0].real)
v=set()
for i in range(N):
  for j in range(N):
    for m in (mx,my):
      if abs(m[idx(i),idx(j)]-np.conj(m[i,j]))>1e-12: v.add((i,j))
print("violations only on Nyquist row/col:",all(i==N//2 or j==N//2 for i,j in v))
