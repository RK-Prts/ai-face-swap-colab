"""將選定台詞與原片環境聲混音。"""
import numpy as np,soundfile as sf
from scipy import signal
a=np.load('orig.npy')
sr=48000
b,s=sf.read('v1.wav')
b=signal.resample_poly(b,2,1)
b=signal.sosfilt(signal.butter(2,[88,10500],fs=sr, btype='bandpass',output='sos'),b)
b=b*.018/b.std()
b*=np.linspace(.68,1.24,len(b))
b[:400]*=np.linspace(0,1,400);b[-1600:]*=np.linspace(1,0,1600)
ir=np.zeros(5400);ir[0]=1
for i,k in [(890,.12),(1760,.06),(2240,-.04),(3440,.03)]:ir[i]=k
b=signal.fftconvolve(b,ir)
lo=int(4.62*sr);hi=int(5.43*sr)
n=hi-lo
room=a[int(4.5*sr):int(4.67*sr)]
room=np.vstack([room,room[::-1]]*3)[:n]
room*=np.linspace(1,.6,n)[:,None]
alpha=np.clip(np.minimum(np.arange(n),np.arange(n)[::-1])/2900,0,1)[:,None]
a[lo:hi]=a[lo:hi]*(1-alpha)+alpha*room
start=int(4.665*sr)
a[start:start+len(b)]+=b[:,None]
sf.write('mix.wav',a,sr)
sf.write('test.wav',signal.resample_poly(a[2*sr:6*sr].mean(1),1,2),24000)
