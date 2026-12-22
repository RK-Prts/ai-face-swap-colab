"""擷取 ArcFace 身分特徵並用 InSwapper 替換臉部。"""
from scan import *
import onnxruntime as ort
from scipy.ndimage import gaussian_filter1d
c.setNumThreads(2)
opt=ort.SessionOptions();opt.intra_op_num_threads=4
def model(n):return ort.InferenceSession(n+'.onnx',opt,providers=['CPUExecutionProvider'])
def norm(a):return a/np.linalg.norm(a)
def align(f,n):
    x=f[4:14].reshape(5,2)
    y=np.array([[38.29,51.696],[73.53,51.5],[56.025,71.737],[41.55,92.365],[70.73,92.204]])
    if n==128:y[:,0]+=8
    x,y=[p[:,0]+1j*p[:,1] for p in (x,y)]
    z=np.vdot(x-x.mean(),y-y.mean())/np.vdot(x-x.mean(),x-x.mean())
    b=y.mean()-z*x.mean()
    return np.array([[z.real,-z.imag,b.real],[z.imag,z.real,b.imag]])
def blob(a,scale,mu=0):return c.dnn.blobFromImage(a,scale,mean=(mu,)*3,swapRB=True)
def identity():
    net=model('arcface_w600k_r50')
    features=[]
    for t in [5,6,14,15,20,11,19]:
        a=c.imread(f'm{t}.png')
        f=max(faces(a),key=lambda r:r[-1])
        b=c.warpAffine(a,align(f,112),(112,112))
        for im in [b,b[:,::-1]]:
            features.append(norm(net.run(None,{net.get_inputs()[0].name:blob(im,1/127.5,127.5)})[0]))
    np.save('id.npy',norm(np.mean(features,0)@np.load('map.npy')))
if not Path('id.npy').exists():identity()
idvec=np.load('id.npy')
net=model('inswapper_128')
def swap(a):
    out=net.run(None,{'target':blob(a,1/255),'source':idvec})[0]
    return np.clip(out[0].transpose(1,2,0)[:,:,::-1]*255,0,255).astype('uint8')
F=np.load('all.npy',allow_pickle=True).item()
mats={}
for lo,hi,sigma in [(0,35,1),(43,116,.85),(116,168,1.6)]:
    inds=[i for i in range(lo,hi) if len(F[i]) and max(F[i][:,0])>850]
    arr=np.array([align(max(F[i],key=lambda r:r[0]),128) for i in inds])
    arr=gaussian_filter1d(arr,sigma,axis=0,mode='nearest')
    for i in range(lo,hi):mats[i]=arr[np.argmin(abs(np.array(inds)-i))]
