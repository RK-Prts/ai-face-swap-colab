"""透過 GFPGAN 修復正面臉部細節。"""
import numpy as np, cv2 as c,onnxruntime as o,time
o.set_default_logger_severity(3)
opts=o.SessionOptions();opts.intra_op_num_threads=3
m=o.InferenceSession('restore.onnx',opts)
def enhance(x):
    y=c.resize(x,(512,512),interpolation=c.INTER_CUBIC)
    z=m.run(None,{'input':c.dnn.blobFromImage(y,1/127.5,mean=(127.5,)*3,swapRB=True)})[0]
    return np.uint8(np.clip((z[0].transpose(1,2,0)[:,:,::-1]+1)*127.5,0,255))
