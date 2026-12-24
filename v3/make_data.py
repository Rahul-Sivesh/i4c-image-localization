import glob, sys, numpy as np, cv2, os, zlib
from multiprocessing import Pool
from semirestore import sem_sim as S
E=os.environ.get('SEM_SOURCES','sources')+'/'   # folder with opc/ bsds/ urban/ icsem/, see README
L=sorted(glob.glob(E+'opc/ganopc-data/artitgt/*.png'))
h=lambda p: zlib.crc32(os.path.basename(p).encode())%10
TR=[p for p in L if h(p)<8]; TE=[p for p in L if h(p)>=8]
def one(a):
    s,f=a; cv2.setNumThreads(1); return S.sample(np.random.default_rng(s),f)[0]
def center(g):
    H,W=g.shape;return g[(H-256)//2:(H+256)//2,(W-256)//2:(W+256)//2]
if __name__=='__main__':
    with Pool(2) as p:
        for name,n,b,f in (('sem_train',3000,10**6,TR),('sem_val',60,2*10**6,TR),('sem_cal',100,3*10**6,TE),('sem_test',200,4*10**6,TE)):
            a=np.stack(p.map(one,[(b+i,f) for i in range(n)],chunksize=20)); np.save(f'data/{name}.npy',a.astype('f2')); print(name,a.shape,a.mean(),a.std())
    B=E+'bsds/BSDS500/data/images/'
    np.save('data/bsds_test.npy',np.stack([center(cv2.imread(p,0)) for p in sorted(glob.glob(B+'test/*.jpg'))]).astype('f4')/255)
    np.save('data/urban100.npy',np.stack([center(cv2.imread(p,0)) for p in sorted(glob.glob(E+'urban/data/Urban100/image_SRF_2/*HR.png'))]).astype('f4')/255)
    # real SEM, held out: 3x area reduction averages 9 px -> pseudo-clean reference
    R=[]
    for p in sorted(glob.glob(E+'icsem/dataset/sems/*.png')):
        g=cv2.imread(p,0); g=cv2.resize(g,(g.shape[1]//3,g.shape[0]//3),interpolation=cv2.INTER_AREA).astype('f4')/255
        lo,hi=np.percentile(g,[.5,99.8]); g=np.clip((g-lo)/(hi-lo),0,1)*.85+.08
        for y in range(0,g.shape[0]-255,256):
            for x in range(0,g.shape[1]-255,256): R.append(g[y:y+256,x:x+256])
    np.save('data/real_sem.npy',np.stack(R)); print('real',len(R),'layouts',len(TR),len(TE))
    N=[]
    for s in ('train','val'):
        for p in sorted(glob.glob(B+s+'/*.jpg')):
            g=cv2.imread(p,0); N.append(g if g.shape[0]<g.shape[1] else g.T)
    np.save('data/bsds_train.npy',np.stack(N)); print('bsds',np.stack(N).shape)
