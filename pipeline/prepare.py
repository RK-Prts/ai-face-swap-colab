"""在 pipeline/work 中執行。僅使用本機提供的影片及指定模型。"""
from scan import *
import onnx

assert Path(clip).exists() and Path(musk).exists()
graph = onnx.load("inswapper_128.onnx")
projection = onnx.numpy_helper.to_array(graph.graph.initializer[-1])
assert projection.shape == (512,512)
np.save("map.npy",projection)
raw = sp.check_output([exe,"-v","error","-i",clip,"-ar","48000","-ac","2","-f","f32le","-"])
np.save("orig.npy",np.frombuffer(raw,np.float32).reshape(-1,2))

