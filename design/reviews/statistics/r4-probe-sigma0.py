import numpy as np
N=16;L=2*np.pi;x=np.arange(N)*L/N
ux=np.sin(3*x)[None,:]*np.ones((N,1))  # u_x depends on y: axis0=y
k=np.fft.fftfreq(N,1/N)
for l in [1,2,3]:
  ll=l*L/N
  # u_x = sin(3 y): increment along x of u_x -> exactly 0 spectrally? kx=0 so m=0
  U=np.sin(3*x)[:,None]*np.ones((1,N))
  f=np.fft.ifft2(np.fft.fft2(U)*(np.exp(1j*k[None,:]*ll)-1)).real
  print(l,np.abs(f).max())
  # y-direction increment generic mode k=3 with l*k*dx=2pi n: N=16,k=4,l=4
U=np.cos(4*x)[:,None]*np.ones((1,N))
f=np.fft.ifft2(np.fft.fft2(U)*(np.exp(1j*k[:,None]*4*L/N)-1)).real
print("k*l in 2piZ",np.abs(f).max())
