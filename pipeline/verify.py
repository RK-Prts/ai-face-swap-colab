"""檢查本次 10 秒短片。可選擇提供同時間軸的原片進行對照。"""
import csv, hashlib, json, subprocess, sys
from pathlib import Path
import cv2 as cv
import imageio_ffmpeg as ff
import numpy as np

folder = Path("results")
shots = Path("screenshots")
movie = folder / "AI-Musk-10s.mp4"
def decode_audio(path):
    raw = subprocess.check_output([ff.get_ffmpeg_exe(), "-v", "error", "-xerror",
        "-i", str(path), "-map", "0:a:0", "-ar", "48000", "-ac", "1", "-f", "f32le", "-"])
    return np.frombuffer(raw, dtype="<f4")

def run(reference=None):
    shots.mkdir(exist_ok=True)
    cap = cv.VideoCapture(str(movie))
    fps = cap.get(cv.CAP_PROP_FPS)
    assert abs(fps - 30000/1001) < .001
    original = cv.VideoCapture(str(reference)) if reference else None
    i = 0
    samples = []
    for_frame = {60:"profile", 130:"portrait", 148:"reply", 175:"door"}
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        assert frame.shape == (1080,1920,3)
        if original:
            ok, before = original.read()
            assert ok and before.shape == frame.shape
            if 116 <= i < 160:
                delta = cv.absdiff(before,frame)
                samples.append((i,round(i/fps,4),round(delta[180:620,950:1300].mean(),4),
                                round(delta[180:620,430:780].mean(),4)))
        if i in for_frame:
            cv.imwrite(str(shots/(for_frame[i]+".jpg")),frame,[cv.IMWRITE_JPEG_QUALITY,93])
            if i==130 and original:
                cv.imwrite(str(shots/"original.jpg"),before,[cv.IMWRITE_JPEG_QUALITY,93])
        i += 1
    cap.release()
    assert i == 299
    audio = decode_audio(movie)
    assert abs(len(audio)/48000-i/fps)<.05 and np.isfinite(audio).all()
    stats = dict(frames=i, fps=round(fps,5), video_seconds=round(i/fps,5),
                 audio_seconds=len(audio)/48000, width=1920, height=1080,
                 sha256=hashlib.sha256(movie.read_bytes()).hexdigest())
    (folder/"validation.json").write_text(json.dumps(stats,indent=2),encoding="utf8")
    print(stats)
    if original:
        assert not original.read()[0]
        original.release()
        with (folder/"regions.csv").open("w",newline="") as f:
            w=csv.writer(f)
            w.writerow(["frame_zero_based","seconds","bruce_mae","barry_mae"])
            w.writerows(samples)
        print("Region MAE",np.mean(samples,0)[2:])
        source = decode_audio(reference)
        rows = []
        for name, start, end in [("question",2,3.7),("reply",4.7,5.25),("engine",6.5,9.5)]:
            sl=slice(round(start*48000),round(end*48000))
            rows.append([name,start,end,round(float(np.corrcoef(source[sl],audio[sl])[0,1]),5)])
        print(rows)
        with (folder/"audio.csv").open("w",newline="") as f:
            w=csv.writer(f)
            w.writerow(["segment","start_s","end_s","waveform_correlation"])
            w.writerows(rows)
if __name__=="__main__":
    run(sys.argv[1] if len(sys.argv)>1 else None)

