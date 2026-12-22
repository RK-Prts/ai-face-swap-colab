"""參考英文訪談合成八版回答台詞。"""
from scan import *
import soundfile as sf, sherpa_onnx as s
def wav(path,t,d):
    return np.frombuffer(sp.check_output([exe,'-loglevel','error','-ss',str(t),'-i',path,'-t',str(d),'-ar','24000','-ac','1','-f','f32le','-']),np.float32)
root=next(Path().glob('sherpa-onnx*'))
kw={k:str(root/(k.replace('_json','.json') if k.endswith('json') else k+('.int8' if k in ['decoder','lm_flow','lm_main'] else '')+'.onnx')) for k in ['lm_flow','lm_main','encoder','decoder','text_conditioner','vocab_json','token_scores_json']}
tts=s.OfflineTts(s.OfflineTtsConfig(model=s.OfflineTtsModelConfig(pocket=s.OfflineTtsPocketModelConfig(**kw),num_threads=4,provider='cpu')))
if __name__ == '__main__':
    for i in range(8):
        g=s.GenerationConfig()
        g.reference_audio=wav(musk,*[(.25,7.5),(10.1,8.6),(2.9,4.75),(12.1,6.8)][i%4])
        g.reference_sample_rate=24000
        g.num_steps=8
        a=tts.generate("I'm rich." if i<6 else "I'm rich!",g)
        sf.write(f'v{i}.wav',a.samples,a.sample_rate)
        print(i,len(a.samples)/a.sample_rate,flush=True)
