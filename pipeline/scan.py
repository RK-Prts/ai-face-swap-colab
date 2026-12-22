"""偵測原片五官並擷取訪談參考畫面。"""
import cv2 as c,numpy as np, subprocess as sp, imageio_ffmpeg as ff
from pathlib import Path
clip='justice-league-10s.mp4'
musk='Leading_Voices_-_Elon_Musk.webm'
exe=ff.get_ffmpeg_exe()
det=c.FaceDetectorYN.create('../../models/yunet.onnx','',(640,640),.38)
def faces(a,scale=.5):
    b=c.resize(a,None,fx=scale,fy=scale)
    det.setInputSize(b.shape[1::-1])
    f=det.detect(b)[1]
    if f is None:return []
    f[:,:14]/=scale
    return f
def frame(t):
    raw=sp.check_output([exe,'-loglevel','error','-ss',str(t),'-i',musk,'-frames:v','1','-pix_fmt','bgr24','-f','rawvideo','-'])
    return np.frombuffer(raw,np.uint8).reshape(1920,1080,3)
if __name__=='__main__':
    vid=c.VideoCapture(clip)
    prev=0; allf={};tiles=[]
    for i in range(210):
        ok,a=vid.read()
        sm=c.resize(a,(96,54)).astype(float)
        diff=np.mean(abs(sm-prev));prev=sm
        f=faces(a,.4);allf[i]=np.array(f)
        if i%10==0 or diff>19 or 171<i<188:print(i,int(diff),[list(map(int,r[:4]))+[round(float(r[-1]),2)] for r in f[:3]])
        if i in [18,45,68,103,115,136,153,174,178,181,184,187]:tiles.append(c.resize(a,(320,180)))
    c.imwrite('contact.jpg',np.vstack([np.hstack(tiles[i:i+3]) for i in range(0,12,3)]))
    np.save('all.npy',allf)
    for t in [4,5,6,11,14,15,17,19,20]:
        a=frame(t);c.imwrite('m%d.png'%t,a[200:1100,100:980])
