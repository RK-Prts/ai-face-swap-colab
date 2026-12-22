# 分階段執行截圖

[已執行的筆記本](../pipeline/stages.ipynb)　·　[完整報告](../README.md)

| 階段 | 程式碼與輸出 |
|---|---|
| 01 | [檢查執行環境與輸入影片](01_environment.png) |
| 02 | [偵測兩張臉，選取右側人物](02_detection.png) |
| 03 | [擷取身分特徵並生成合成臉](03_swap.png) |
| 04 | [修復正面特寫並混合細節](04_restoration.png) |
| 05 | [追蹤下半臉並避開車門](05_occlusion.png) |
| 06 | [以英文訪談試算合成台詞](06_speech.png) |
| 07 | [處理聲音與定位混音區間](07_mix.png) |
| 08 | [檢查成片與 AI 合成標示](08_video.png) |
| 09 | [重算兩位角色的影像差異](09_regions.png) |
| 10 | [核對提問、回答與引擎聲](10_audio.png) |

## 換臉前後對照與關鍵影格

[觀看 10 秒影片](../results/AI-Musk-10s.mp4)　·　[返回實驗報告](../README.md)

| 第 130 幀・原片 | 第 130 幀・AI 換臉 |
|---|---|
| ![布魯斯原片](original.jpg) | ![合成正面特寫](portrait.jpg) |

| 第 60 幀・側臉 | 第 148 幀・回答 | 第 175 幀・車門遮擋 |
|---|---|---|
| ![雙人鏡頭](profile.jpg) | ![合成配音](reply.jpg) | ![車門遮擋](door.jpg) |

影格從 0 開始編號。執行 [verify.py](../pipeline/verify.py) 會將成片的四張截圖寫入本資料夾。若同時提供原始片段，程式也會輸出 original.jpg 供比較。
