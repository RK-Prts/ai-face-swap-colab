# AI 換臉與語音生成實作報告｜「I’m rich」10 秒短片

## **組員:11325033 蔡慶陞、11325035 劉晉維**

**[▶ 觀看 10 秒成片](results/AI-Musk-10s.mp4)**　·　[分階段程式與輸出](pipeline/stages.ipynb)　·　[執行截圖](screenshots/)　·　[在 Colab 驗證成片](https://colab.research.google.com/github/RK-Prts/ai-face-swap-colab/blob/main/face_swap_colab.ipynb)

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
| 主要工具 | OpenCV、NumPy、SciPy、Pillow、sherpa-onnx、FFmpeg，版本見 [requirements.txt](pipeline/requirements.txt) |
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

以下截圖取自本機執行的 [Jupyter 筆記本](pipeline/stages.ipynb)。我們用原始片段重跑代表性影格與配音，並讀取製作時保存的中間結果和成片進行核對。每張圖上半部是程式碼，下半部是該次執行的輸出。

### 01　檢查執行環境與輸入影片

先讀取影片，確認輸入為 1920 × 1080、299 幀、每秒約 29.97 幀。模型以 CPU 執行。

![01　檢查執行環境與輸入影片](screenshots/01_environment.png)

### 02　偵測兩張臉，選取右側人物

第 130 幀偵測到兩張臉。這段對話的兩個主要鏡位中，布魯斯都在右側，因此依人臉框的橫座標選人。綠框標示目標，黃點標出雙眼、鼻尖及兩側嘴角。若角色交換位置，這條規則也需要調整。

![02　偵測兩張臉，選取右側人物](screenshots/02_detection.png)

### 03　擷取身分特徵並生成合成臉

將目標臉依五點旋轉、縮放及平移，再用七張參考臉與其翻轉影像建立 512 維身分向量。右圖是重新推論的結果，與先前保存的第 130 幀合成臉逐像素一致。

![03　擷取身分特徵並生成合成臉](screenshots/03_swap.png)

### 04　修復正面特寫並混合細節

左圖是將 128 × 128 的臉直接放大，中圖是 GFPGAN 修復結果，右圖保留 24% 放大影像並混入 76% 修復結果。成片在正面鏡頭每隔一幀修復一次，中間幀以光流對齊相鄰畫面的細節。

![04　修復正面特寫並混合細節](screenshots/04_restoration.png)

### 05　追蹤下半臉並避開車門

車門逐漸遮住眼睛後，改用下半臉的位移更新位置，再根據膚色和車門的色差縮小遮罩。從第 165 幀追蹤到第 175 幀，水平位移約 31.1 像素、垂直位移約 −12.0 像素。第 185 幀起停止貼合。

![05　追蹤下半臉並避開車門](screenshots/05_occlusion.png)

### 06　以英文訪談試算合成台詞

用訪談第 10.1 秒起的 8.6 秒聲音作參考，重新合成一句「I’m rich」。下方同時列出原製作時八個版本的長度。成片採用第二版 v1.wav，長 0.64 秒。

![06　以英文訪談試算合成台詞](screenshots/06_speech.png)

### 07　處理聲音與定位混音區間

將聲音重取樣至 48 kHz，濾掉部分低頻和高頻。原音在 4.62 至 5.43 秒間以鄰近環境聲銜接，從 4.665 秒放入台詞。畫面沿用演員原本的嘴部動作，未逐音素重建嘴型。完整混音程式見 [mix.py](pipeline/mix.py)。

![07　處理聲音與定位混音區間](screenshots/07_mix.png)

### 08　檢查成片與 AI 合成標示

[render.py](pipeline/render.py) 將新臉融合回原片並加上 AI 標示。逐幀解碼成片後，檢查第 148 幀的字幕標示、影格數與檔案雜湊，確認展示片與驗證紀錄一致。

![08　檢查成片與 AI 合成標示](screenshots/08_video.png)

## 五、實驗結果

### 09　影像變化是否集中在目標人物？

選取第 116 至 159 幀，共 44 幀正面鏡頭。每幀在兩個等大的固定區域，逐像素比較原片與成片的三個色彩通道，將絕對差值取平均（MAE，範圍 0 至 255）。座標以左上角為原點，右界與下界不計入。

| 區域 | 取樣範圍（x、y） | 平均絕對差 |
|---|---|---:|
| 布魯斯所在區域 | 950–1300、180–620 | **8.15** |
| 閃電俠所在區域 | 430–780、180–620 | **2.20** |

布魯斯所在區域的平均變化約為另一區的 **3.7 倍**。畫面重新編碼會讓未換臉的區域也產生差值。這項測量用來檢查變動位置，不能判定合成臉與本人有多像。[查看 44 幀數據](results/regions.csv)

![09　重算兩位角色的影像差異](screenshots/09_regions.png)

### 10　哪一段聲音被替換？

將原片與成片音軌解碼為 48 kHz 單聲道，依相同起訖時間計算波形的皮爾森相關係數。數值越接近 1，兩段波形的同步變化越一致。

| 音訊片段 | 成片時間 | 波形相關係數 |
|---|---|---:|
| 閃電俠提問 | 2.00–3.70 秒 | 0.99995 |
| 布魯斯回答 | 4.70–5.25 秒 | −0.06289 |
| 車輛引擎聲 | 6.50–9.50 秒 | 0.99992 |

提問與引擎聲高度一致，回答段的相關係數接近零，符合只更換回答的目標。這組數據無法評估音色相似度，仍需另外進行聽感測試。[音訊數據](results/audio.csv)

![10　核對提問、回答與引擎聲](screenshots/10_audio.png)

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

| 檔案或資料夾 | 用途 |
|---|---|
| [face_swap_colab.ipynb](face_swap_colab.ipynb) | 上傳成片，驗證影音規格並播放 |
| [pipeline/](pipeline/) | 製作程式、已執行筆記本、環境設定與 YuNet 模型 |
| [results/](results/) | 10 秒 MP4、實驗數據與[離線報告](results/report.html) |
| [screenshots/](screenshots/) | 十個階段的程式與輸出，另附五張影片對照圖 |

## 如何重現

1. **播放影片**　開啟頁首的 MP4 連結。若 GitHub 未顯示播放器，請下載後開啟。
2. **核對結果**　在專案根目錄執行下方指令，或將筆記本上傳到 [Google Colab](https://colab.research.google.com/)，依提示選取成片。只有成片時，可核對尺寸、影格數、音訊長度與截圖。
3. **重新製作**　請參閱[本機製作流程](pipeline/README.md)。專案未附電影原片、訪談原檔、個人特徵向量或大型權重。重新生成配音時，音長與語氣可能改變。

```powershell
python -m pip install -r pipeline/requirements.txt
python pipeline/verify.py
# 若備有同時間軸、同尺寸的原始片段，可重算兩份 CSV
python pipeline/verify.py justice-league-10s.mp4
```

## 參考資料與素材來源

- [Toolify 換臉及語音生成教學](https://www.toolify.ai/tw/ai-news-tw/ai%E6%8F%9B%E8%87%89%E6%8A%80%E8%A1%93%E6%95%99%E5%AD%B8%E8%BC%95%E9%AC%86%E8%A3%BD%E4%BD%9Cdeepfake%E5%BD%B1%E7%89%87%E8%88%87ai%E8%AA%9E%E9%9F%B3%E7%94%9F%E6%88%90-3398320)、[課程報告格式範例](https://github.com/RK-Prts/yolo-colab)。
- 電影片段取自 [alexs 上傳的 I AM RICH – JUSTICE LEAGUE](https://www.youtube.com/watch?v=g-r7o7Ec9uA)，電影與角色權利歸原權利人所有。
- [World Economic Forum，Leading Voices – Elon Musk](https://commons.wikimedia.org/wiki/File:Leading_Voices_-_Elon_Musk.webm)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本組擷取臉部及聲音特徵，改作為合成影像與配音。
- [OpenCV YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)、[InsightFace](https://github.com/deepinsight/insightface)、[GFPGAN](https://github.com/TencentARC/GFPGAN)、[Pocket TTS](https://github.com/kyutai-labs/pocket-tts)、[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)。
