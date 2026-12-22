"""追蹤車門遮擋、融合臉部並輸出有合成標示的影片。"""
from scan import *
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import gaussian_filter1d
import time,sys
def label():
    im=Image.new('RGBA',(342,56))
    draw=ImageDraw.Draw(im)
    draw.rounded_rectangle((0,0,336,54),radius=10,fill=(8,16,24,186))
    draw.rounded_rectangle((14,13,19,41),radius=2,fill='#6debd6')
    draw.text((34,26),'AI 換臉  /  合成配音',font=ImageFont.truetype('C:/Windows/Fonts/msjhbd.ttc',29),fill='white',anchor='lm')
    return np.array(im).astype('float32')
tag=label()
def mark(a):
    roi=a[35:91,42:384]
    roi[:]=roi+(tag[:,:,2::-1]-roi)*(tag[:,:,3:]/255)
def load(i):
    z=np.load(f'cache/{i}.npz')
    return z['b'],z['crop'],z['mat']
def detail(i,frame):
    x=c.resize(frame,(512,512),interpolation=c.INTER_CUBIC).astype('float32')
    if i in [165] or i%2==0:
        keys=[i]
    else:keys=[i-1,i+1]
    layers=[]
    for j in keys:
        p=Path(f'cache/r{j}.png')
        if not p.exists():return x
        y=c.imread(str(p)).astype('float32')
        if i!=j:
            base=load(j)[0]
            flow=c.calcOpticalFlowFarneback(c.cvtColor(frame,c.COLOR_BGR2GRAY),c.cvtColor(base,c.COLOR_BGR2GRAY),None,.5,3,13,4,5,1.2,0)
            grid=np.indices((512,512),np.float32)[::-1].transpose(1,2,0)
            y=c.remap(y,grid+4*c.resize(flow,(512,512)),None,c.INTER_LINEAR,borderMode=c.BORDER_REPLICATE)
        layers.append(y)
    y=np.mean(layers,0)
    return .24*x+.76*y
def matte(i):
    y,x=np.mgrid[:128,:128].astype('float32')
    if 43<=i<116:
        mask=np.clip((1-((x-70)/49)**2-((y-67)/64)**2)*3.8,0,1)
    else:
        mask=np.clip((1-((x-64)/51)**2-((y-65)/65)**2)*4.1,0,1)
    return mask
def combine(a,i,dx=0,dy=0):
    j=min(i,165)
    b,base,m=load(j)
    front=i>=116
    side=43<=i<116
    mask=matte(i)
    scale=4 if front else 2 if side else 1
    if front:q=detail(j,b)
    else:q=c.resize(b,(128*scale,128*scale),interpolation=c.INTER_CUBIC).astype('float32')
    correction=(base.astype('float32')-b)
    adjust=c.GaussianBlur(correction,(0,0),11)
    q+=c.resize(adjust,q.shape[1::-1])*(.53 if front else .48)
    if side:q=c.GaussianBlur(q,(0,0),2.35)
    if i<43:q=c.GaussianBlur(q,(0,0),1.4)
    mask=c.resize(mask,q.shape[1::-1])
    inv=c.invertAffineTransform(m*scale)
    inv[:,2]+=(dx,dy)
    size=128*scale
    pts=c.transform(np.float32([[[0,0],[size,0],[0,size],[size,size]]]),inv)[0]
    x0,y0=np.maximum(pts.min(0).astype(int),0)
    x1,y1=np.minimum(pts.max(0).astype(int),a.shape[1::-1])
    inv[:,2]-=(x0,y0)
    roi=a[y0:y1,x0:x1]
    patch=c.warpAffine(q,inv,(x1-x0,y1-y0))
    w=c.warpAffine(mask,inv,(x1-x0,y1-y0))
    if i<43:
        w*=.72*np.clip((35-i)/5,0,1)
    if front and i>=160:
        # Limit compositing to the visible skin under the closing door.
        B,G,R=c.split(roi.astype('float32'))
        skin=np.clip((R-B+9)/16,0,1)
        w*=c.GaussianBlur(skin,(21,21),4)
        w*=min(1,(185-i)/4)
    roi[:]=np.clip(roi+(patch-roi)*w[:,:,None],0,255)
def run():
    v=c.VideoCapture(clip)
    test='test' in sys.argv
    if not test:
        w=sp.Popen([exe,'-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1920x1080','-r','30000/1001','-i','-','-i','mix.wav','-c:v','libx264','-threads','4','-crf','16','-preset','veryfast','-pix_fmt','yuv420p','-c:a','aac','-b:a','192k','-movflags','+faststart','-metadata','title=AI face swap and synthetic voice | Class demonstration','AI-Musk-10s.mp4'],stdin=sp.PIPE)
    dx=dy=0
    for i in range(299):
        ok,a=v.read()
        assert ok
        if i>=165 and i<185:
            gray=c.cvtColor(a,c.COLOR_BGR2GRAY)
            if i>165:
                p=np.float32([[x+dx,y+dy] for x in range(1070,1270,15) for y in range(465,610,12)])
                p2,s,e=c.calcOpticalFlowPyrLK(prev,gray,p,None,winSize=(23,23),maxLevel=2)
                good=(s[:,0]>0)&(e[:,0]<10)&(np.linalg.norm(p2-p,axis=1)<28)
                if good.sum()>6:
                    tx,ty=np.median((p2-p)[good],0)
                    dx+=tx;dy+=ty
            prev=gray
        if test and i not in [6,60,99,118,130,148,155,165,175,180]:continue
        if i<35 or 43<=i<185:
            if not test or Path(f'cache/{min(i,165)}.npz').exists():combine(a,i,dx,dy)
        mark(a)
        if test or i in [118,148,155,175]:c.imwrite(f'out{i}.jpg',c.resize(a,(960,540),interpolation=c.INTER_AREA))
        if not test:w.stdin.write(a.tobytes())
    if not test:
        w.stdin.close()
        assert w.wait()==0
if __name__=='__main__':run()
