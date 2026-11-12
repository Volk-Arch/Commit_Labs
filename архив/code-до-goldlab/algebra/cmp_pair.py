import numpy as np
ld=lambda f: (lambda d: (d[:,0], d[:,1]+1j*d[:,2]))(np.load(f))
tc,f0=ld('pair_nopair11_geo_on0_1j.npy'); _,f1=ld('pair_nopair11_geo_on1_1j.npy'); te,e0=ld('pemu_free.npy'); _,e1=ld('pemu_int.npy')
Rc=f1/f0; Re=(e1/e0).conj(); pc=np.unwrap(np.angle(Rc)); pe=np.unwrap(np.angle(Re))
for q in np.linspace(tc[0],tc[-1],8):
    i=np.argmin(abs(tc-q)); k=np.argmin(abs(te-q)); print('t=%5.1f |R| кр %.3f эм %.3f фаза кр %+.3f эм %+.3f'%(tc[i],abs(Rc[i]),abs(Re[k]),pc[i]-pc[0],pe[k]-pe[0]))
