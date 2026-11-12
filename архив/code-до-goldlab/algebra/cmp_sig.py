import numpy as np, sys
ld=lambda f: (lambda d: (d[:,0], d[:,1]+1j*d[:,2]))(np.load(f))
tc,fc=ld('baryon11_free.npy'); te,fe=ld('emu_free.npy')
for md in sys.argv[1:]:
    _,sc=ld('baryon11_%s.npy'%md); _,se=ld('emu_%s.npy'%md)
    Rc=sc/fc; Re_=(se/fe).conj(); pc=np.unwrap(np.angle(Rc)); pe=np.unwrap(np.angle(Re_))
    print(md)
    for i in range(0,len(tc),max(1,len(tc)//12)): print('  t=%5.1f  |R| кр %.3f эм %.3f   фаза кр %+.3f эм %+.3f'%(tc[i],abs(Rc[i]),abs(Re_[i]),pc[i]-pc[0],pe[i]-pe[0]))
