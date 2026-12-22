# 10 秒短片製作紀錄

程式針對本次鏡位、剪輯點與片長設計。若只需驗證成片，請用[verify.py](verify.py)。驗證截圖會寫入 [screenshots/](../screenshots/)。以下流程須自備可使用的原始素材及權重。請勿把個人臉部特徵、語音或模型快取提交至 GitHub。

## 分階段執行紀錄

[stages.ipynb](stages.ipynb) 已保存十個階段的程式碼與輸出，可直接開啟閱讀。[截圖索引](../screenshots/) 也收錄了同一組結果。這份筆記本使用本機製作時產生的快取。若要重新執行，先完成下方製作流程，再於同一 Python 環境安裝 ipykernel，從 pipeline 目錄開啟筆記本。請只載入自己產生的工作檔。

從專案根目錄執行 `python pipeline/verify.py` 即可單獨檢查已繳交的影片。

## 本機準備

在 Windows 使用 Python 3.11，安裝 [requirements.txt](requirements.txt) 中的套件，並確認已安裝微軟正黑體。建立空白的 `pipeline/work/`，將下列材料放在其中。

| 檔案 | 本次輸入 |
|---|---|
| justice-league-10s.mp4 | 從原檔 21.70 秒起擷取的 299 幀、1920 × 1080、30000/1001 fps 片段，含原音 |
| Leading_Voices_-_Elon_Musk.webm | 1080 × 1920 直式訪談，含英文發言 |
| arcface_w600k_r50.onnx、inswapper_128.onnx | 身分特徵與換臉權重，取自 [FaceFusion 模型發行頁](https://github.com/facefusion/facefusion-assets/releases/tag/models-3.0.0) |
| restore.onnx | 同一發行頁的 gfpgan_1.4.onnx，下載後改名 |
| sherpa-onnx-pocket-tts-int8-2026-01-26/ | [Pocket TTS 模型包](https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models)解壓後的資料夾 |

YuNet 沿用本儲存庫 [models/yunet.onnx](models/yunet.onnx) 和[授權檔](models/LICENSE-YuNet)。每次更換素材或權重請使用新的工作資料夾，避免沿用前一次的特徵。重跑會改寫工作資料夾內的同名輸出。

## 依序執行

從專案根目錄開始，以下指令使用已安裝相依套件的 Python 環境。

```powershell
Set-Location pipeline/work
python ../prepare.py
python ../scan.py
python ../cache.py
python ../detail.py
python ../speech.py
python ../mix.py
python ../render.py
```

1. prepare.py 取出投影矩陣並解碼原始音軌。scan.py 偵測前 210 幀，擷取訪談參考畫面。
2. cache.py 呼叫 swap.py，儲存各幀合成臉與仿射矩陣。detail.py 呼叫 enh.py 修復正面特寫的指定影格。
3. speech.py 產生八版台詞。本次採用 v1.wav（0.64 秒）。重新合成有隨機性，請在混音前試聽及確認音長，必要時調整 mix.py 的檔名與起點。
4. mix.py 合併聲音。render.py 將合成臉投影回原片並加註標示。輸出為工作資料夾內的 AI-Musk-10s.mp4，保留已繳交的成片。

模型與原始媒體沒有全部打包，因此僅憑儲存庫無法從零重製。上面是本機製作流程整理版，檔案路徑已改為相對路徑，重新推論的結果可能不同。
