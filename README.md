# AI 換臉與語音生成實作報告｜「I’m rich」10 秒短片

## **組員:11325033 蔡慶陞、11325035 劉晉維**

**[▶ 觀看或下載 1080p 成果影片](results/AI-Musk-10s.mp4)**　·　[實驗數據](results/)　·　[成果截圖](screenshots/)　·　[Colab 驗證筆記本](face_swap_colab.ipynb)　·　[製作程式](pipeline/)　·　[逐檔用途](#檔案說明)

![車內回答台詞的合成畫面，左上方標明 AI 換臉與合成配音](screenshots/reply.jpg)

> **AI 合成示範**　我們將《正義聯盟》片段中布魯斯的臉換成馬斯克的樣貌，並以參考聲音合成「I’m rich」。這句台詞來自電影，馬斯克在參考訪談中沒有說過這句話。

## 一、目標

同一個鏡頭裡有兩張臉，該怎麼只替換回答問題的人？當車門逐漸遮住臉時，如何避免五官浮在車門上？我們選擇約 10 秒的車內對話，保留閃電俠的提問、演員原本的動作與引擎聲，只改動布魯斯的臉和回答。

這次實驗從三個方向檢查結果。先比較畫面中兩位角色所在區域的變化，再觀察車門遮擋時的臉部邊界，最後比對原片與成片的音訊，檢查換聲是否影響前後台詞與音效。

## 二、環境與素材

| 項目 | 本次使用內容 |
|---|---|
| 目標影片 | [I AM RICH – JUSTICE LEAGUE](https://www.youtube.com/watch?v=g-r7o7Ec9uA)，由原檔 00:21.70 起取約 10 秒，保留雙人對話與車輛駛離的鏡頭 |
| 臉部及聲音參考 | 世界經濟論壇 [Leading Voices – Elon Musk](https://commons.wikimedia.org/wiki/File:Leading_Voices_-_Elon_Musk.webm)，約 28 秒。取第 5、6、11、14、15、19、20 秒的臉部影像，選用第 10.1 至 18.7 秒的聲音作為最終配音參考 |
| 執行環境 | Windows、Python 3.11、Intel Core i5-8400、ONNX Runtime CPU |
| 主要工具 | OpenCV、NumPy、SciPy、Pillow、sherpa-onnx、FFmpeg，版本見 [requirements.txt](requirements.txt) |
| 產出 | 1920 × 1080、H.264 影像、AAC 立體聲、MP4 封裝 |

## 三、模型與參數

本實驗使用預訓練模型推論，沒有重新訓練模型。下表列出影響結果的主要設定。

| 步驟 | 方法與參數 | 用途 |
|---|---|---|
| 人臉定位 | YuNet，偵測門檻 0.38 | 找出雙眼、鼻尖與兩側嘴角 |
| 身分特徵 | ArcFace，112 × 112 | 對七張參考臉及其水平翻轉影像取特徵，再平均與正規化 |
| 臉部替換 | InSwapper，128 × 128 | 以參考身分和目標臉生成新影像，沿用目標的角度與表情 |
| 特寫修復 | GFPGAN 1.4，512 × 512 | 修復指定影格，混合 76% 修復結果與 24% 原合成臉 |
| 台詞合成 | Pocket TTS，24 kHz 單聲道、8 步推論 | 以不同參考段和語氣生成八版，試聽後選用第二版，長 0.64 秒 |
| 混音 | 48 kHz，88 至 10,500 Hz 帶通濾波 | 調整音量、加入短反射聲，讓回答與車內環境銜接 |

## 四、執行過程

### 1. 依鏡位選定人物

布魯斯在這段對話的兩個主要鏡位都位於畫面右方。程式先按剪輯點分段，在有效偵測中選取右側人臉，再平滑各段的五點對齊矩陣。若某幀偵測不穩定，就沿用同段最近的有效結果。這項位置規則依賴本片構圖，人物交換座位時必須調整。

### 2. 生成臉部並還原細節

先將目標臉旋轉、等比例縮放和平移到固定大小，再加入馬斯克的臉部特徵。正面特寫每隔一幀修復一次，另修復最後一幀。中間影格利用光流對齊鄰幀細節後混合。最後將臉部放回原座標，依周邊膚色調整顏色，保留頭髮、衣領及背景。

### 3. 處理車門遮擋

車門關上後，眼睛和鼻尖逐漸消失。程式以最後一張清楚的合成臉為基礎，追蹤下半臉的位移，並利用膚色與深色車門的色差縮小遮罩。第 185 幀起停止貼合，讓鏡頭回到原片。本文與程式均從第 0 幀開始編號。

### 4. 只替換一句回答

原片在約 4.7 秒開始回答。我們將 4.62 至 5.43 秒的原音淡出並補入相鄰的車內環境聲，從 4.665 秒加入合成台詞。這次沿用演員嘴部動作，靠調整配音時長與起點對齊，未逐音素重建嘴型。

## 五、實驗結果

### 影像變化是否集中在目標人物？

選取第 116 至 159 幀，共 44 幀正面鏡頭。每幀在兩個等大的固定區域，逐像素比較原片與成片的三個色彩通道，將絕對差值取平均（MAE，範圍 0 至 255）。座標以左上角為原點，右界與下界不計入。

| 區域 | 取樣範圍（x、y） | 平均絕對差 |
|---|---|---:|
| 布魯斯所在區域 | 950–1300、180–620 | **8.15** |
| 閃電俠所在區域 | 430–780、180–620 | **2.20** |

布魯斯所在區域的平均變化約為另一區的 **3.7 倍**。畫面重新編碼會讓未換臉的區域也產生差值。這項測量用來檢查變動位置，不能判定合成臉與本人有多像。[查看 44 幀數據](results/regions.csv)

### 哪一段聲音被替換？

將原片與成片音軌解碼為 48 kHz 單聲道，依相同起訖時間計算波形的皮爾森相關係數。數值越接近 1，兩段波形的同步變化越一致。

| 音訊片段 | 成片時間 | 波形相關係數 |
|---|---|---:|
| 閃電俠提問 | 2.00–3.70 秒 | 0.99995 |
| 布魯斯回答 | 4.70–5.25 秒 | −0.06289 |
| 車輛引擎聲 | 6.50–9.50 秒 | 0.99992 |

提問與引擎聲高度一致，回答段的相關係數接近零，符合只更換回答的目標。這組數據無法評估音色相似度，仍需另外進行聽感測試。[音訊數據](results/audio.csv)

### 成片完整性

逐幀解碼得到 **299 幀**，幀率 29.97003 fps，影像長 9.97663 秒，音軌長 10.000 秒。兩者相差約 23 毫秒，小於一幀的時間。這可檢查整體長度，局部嘴型仍須逐段觀察。[驗證紀錄與檔案雜湊](results/validation.json)

## 六、測試畫面與判讀

| 原片，第 130 幀 | AI 合成，第 130 幀 |
|---|---|
| ![原片正面特寫](screenshots/original.jpg) | ![合成正面特寫](screenshots/portrait.jpg) |

**約 4.34 秒**　右側角色的眉眼、鼻形與臉頰輪廓有變化，左側人物仍維持原本的前景失焦效果。髮型與下巴部分鬍渣仍來自原角色。

| 側臉，第 60 幀 | 車門遮擋，第 175 幀 |
|---|---|
| ![側臉鏡頭](screenshots/profile.jpg) | ![車門遮住部分臉部](screenshots/door.jpg) |

**約 2.00 秒與 5.84 秒**　側臉原本就不在焦點上，五官辨識度低於正面。右圖車門遮住上半臉時，仍能看見下半臉。播放時可特別檢查遮罩是否跨過車門邊緣。

## 七、結論

本片能在同一段對話中保留提問者和車輛音效，替換回答者的臉及聲音。實驗最明顯的限制出現在遮擋與側臉。若只靠五點定位，車門遮住眼睛後，臉的位置就不容易估計。本片以短時間追蹤與膚色判斷處理，遇到不同光線或膚色相近的前景仍可能失效。

後續可加入臉部分割與跨鏡頭追蹤，並透過匿名盲測分別評估身分相似度、聲音自然度與嘴型同步。影片全程標示 AI 合成，僅作課堂技術示範。分享時應保留原始出處與合成標示，並確認素材使用範圍。

## 檔案說明

### 報告與執行環境

| 檔案 | 用途 |
|---|---|
| [.gitignore](.gitignore) | 排除下載原片、訪談素材、特徵向量和工作快取 |
| [README.md](README.md) | 人工智慧期末報告｜馬斯克 AI 換臉與「I’m rich」合成配音 |
| [face_swap_colab.ipynb](face_swap_colab.ipynb) | 在 Colab 檢查成片規格、播放影片與查看關鍵影格 |
| [report.html](report.html) | 離線閱讀 10 秒換臉實驗報告並播放成片 |
| [requirements.txt](requirements.txt) | 指定本機換臉、配音與驗證所需 Python 套件版本 |
| [verify.py](verify.py) | 逐幀驗證成片，提供原片時可重算影音差異 |

### 成果影片與實驗數據

| 檔案 | 用途 |
|---|---|
| [results/AI-Musk-10s.mp4](results/AI-Musk-10s.mp4) | 完整成片｜馬斯克 AI 換臉與合成配音，10 秒 1080p |
| [results/README.md](results/README.md) | 收錄 10 秒成片與影音測試數據 |
| [results/audio.csv](results/audio.csv) | 比較提問、回答與引擎聲的原片及成片波形 |
| [results/regions.csv](results/regions.csv) | 記錄 44 幀雙人特寫的區域平均絕對差 |
| [results/validation.json](results/validation.json) | 記錄影片尺寸、影格數、影音長度與檔案雜湊 |

### 成果截圖

| 檔案 | 用途 |
|---|---|
| [screenshots/README.md](screenshots/README.md) | 對照原片與合成畫面，檢視側臉、回答及車門遮擋 |
| [screenshots/door.jpg](screenshots/door.jpg) | 遮擋檢查｜第 175 幀的車門與臉部邊界 |
| [screenshots/original.jpg](screenshots/original.jpg) | 原片對照｜第 130 幀的布魯斯正面特寫 |
| [screenshots/portrait.jpg](screenshots/portrait.jpg) | 換臉對照｜第 130 幀的合成正面特寫 |
| [screenshots/profile.jpg](screenshots/profile.jpg) | 側臉檢查｜第 60 幀的雙人鏡頭 |
| [screenshots/reply.jpg](screenshots/reply.jpg) | 回答特寫｜第 148 幀的合成台詞畫面 |

### 換臉及配音程式

| 檔案 | 用途 |
|---|---|
| [pipeline/README.md](pipeline/README.md) | 整理本機換臉、語音合成與混音流程 |
| [pipeline/cache.py](pipeline/cache.py) | 逐幀保存合成臉及對齊參數供後續處理 |
| [pipeline/detail.py](pipeline/detail.py) | 選取正面特寫影格並儲存修復結果 |
| [pipeline/enh.py](pipeline/enh.py) | 透過 GFPGAN 修復正面臉部細節 |
| [pipeline/mix.py](pipeline/mix.py) | 將選定台詞與原片環境聲混音 |
| [pipeline/prepare.py](pipeline/prepare.py) | 解碼原音軌並讀取換臉模型的特徵投影矩陣 |
| [pipeline/render.py](pipeline/render.py) | 追蹤車門遮擋、融合臉部並輸出有合成標示的影片 |
| [pipeline/scan.py](pipeline/scan.py) | 偵測原片五官並擷取訪談參考畫面 |
| [pipeline/speech.py](pipeline/speech.py) | 參考英文訪談合成八版回答台詞 |
| [pipeline/swap.py](pipeline/swap.py) | 擷取 ArcFace 身分特徵並用 InSwapper 替換臉部 |

### 人臉偵測模型

| 檔案 | 用途 |
|---|---|
| [models/LICENSE-YuNet](models/LICENSE-YuNet) | 列出 YuNet 模型的 MIT 授權條款 |
| [models/yunet.onnx](models/yunet.onnx) | 偵測人臉並定位雙眼、鼻尖與兩側嘴角 |

## 如何重現

1. **播放影片**　開啟頁首的 MP4 連結。若 GitHub 未顯示播放器，請下載後開啟。
2. **核對結果**　在專案根目錄執行下方指令，或將筆記本上傳到 [Google Colab](https://colab.research.google.com/)，依提示選取成片。只有成片時，可核對尺寸、影格數、音訊長度與截圖。
3. **重新製作**　請參閱[本機製作流程](pipeline/README.md)。專案未附電影原片、訪談原檔、個人特徵向量或大型權重。重新生成配音時，音長與語氣可能改變。

```powershell
python -m pip install -r requirements.txt
python verify.py
# 若備有同時間軸、同尺寸的原始片段，可重算兩份 CSV
python verify.py justice-league-10s.mp4
```

## 參考資料與素材來源

- [Toolify 換臉及語音生成教學](https://www.toolify.ai/tw/ai-news-tw/ai%E6%8F%9B%E8%87%89%E6%8A%80%E8%A1%93%E6%95%99%E5%AD%B8%E8%BC%95%E9%AC%86%E8%A3%BD%E4%BD%9Cdeepfake%E5%BD%B1%E7%89%87%E8%88%87ai%E8%AA%9E%E9%9F%B3%E7%94%9F%E6%88%90-3398320)、[課程報告格式範例](https://github.com/RK-Prts/yolo-colab)。
- 電影片段取自 [alexs 上傳的 I AM RICH – JUSTICE LEAGUE](https://www.youtube.com/watch?v=g-r7o7Ec9uA)，電影與角色權利歸原權利人所有。
- [World Economic Forum，Leading Voices – Elon Musk](https://commons.wikimedia.org/wiki/File:Leading_Voices_-_Elon_Musk.webm)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本組擷取臉部及聲音特徵，改作為合成影像與配音。
- [OpenCV YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)、[InsightFace](https://github.com/deepinsight/insightface)、[GFPGAN](https://github.com/TencentARC/GFPGAN)、[Pocket TTS](https://github.com/kyutai-labs/pocket-tts)、[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)。
