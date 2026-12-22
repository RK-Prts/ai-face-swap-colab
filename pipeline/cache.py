"""逐幀保存合成臉及對齊參數供後續處理。"""
import onnxruntime as ort
ort.set_default_logger_severity(3)
from swap import *
v=c.VideoCapture(clip)
Path('cache').mkdir(exist_ok=True)
last=None
for i in range(185):
    ok,a=v.read()
    if i>=166:
        c.imwrite(f'cache/door{i}.jpg',c.resize(a[40:720,810:1420],(244,272)))
    if i>165: continue
    if i not in mats:continue
    mat=mats[i]
    crop=c.warpAffine(a,mat,(128,128),flags=c.INTER_AREA)
    b=swap(crop)
    np.savez(f'cache/{i}',b=b,mat=mat,crop=crop)
    if i%20==0:print(i,flush=True)
c.imwrite('door.jpg',np.vstack([np.hstack([c.imread(f'cache/door{i}.jpg') for i in row]) for row in [[166,168,170,172],[174,176,178,180],[181,182,183,184]]]))
