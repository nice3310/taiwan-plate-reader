# 停車場怎麼一秒認出你的車牌？

影片裡那個車牌辨識程式的完整原始碼。可以讀圖片、自己把車牌弄壞，也可以從頭重新訓練。

*A small license plate reader (Taiwan new-style plates) trained only on synthetic plates. Code for a YouTube video.*

## 安裝

需要 Python 3.10 以上。沒有顯示卡也能跑，只有重新訓練會比較慢。

```bash
git clone https://github.com/nice3310/taiwan-plate-reader.git
cd taiwan-plate-reader
python -m venv venv
source venv/bin/activate        # Windows：venv\Scripts\activate
pip install -r requirements.txt
```

訓練好的模型已經放在 `weights/`，裝完就能用。

## 1. 讀一張圖片

```bash
python read.py examples/clean_car.jpg
```

```
plate score : 0.97
text        : VBD8035
confidence  : V 98%  B 98%  D 98%  8 98%  0 99%  3 99%  5 98%
```

結果會畫在 `out.jpg`。也試試這幾張：

| 圖片 | 結果 |
|---|---|
| `examples/night_car.jpg` | 晚上，讀對 |
| `examples/dirty_car.jpg` | 有泥巴，讀錯兩個字（影片裡那一張） |
| `examples/tote_bag.jpg` | 帆布袋，找不到車牌；加 `--force --no-rule` 可以逼它猜 |

## 2. 把車牌弄壞

```bash
python break_it.py ABC5678 --dirt 0.4     # 泥巴蓋住四成
python break_it.py --yaw 70               # 從側面看
python break_it.py --dark 0.01            # 光線剩百分之一
python break_it.py --blur 20              # 車子在動
python break_it.py --glare 0.2            # 反光
python break_it.py --width 40             # 離很遠
```

弄壞的圖存在 `broken.jpg`，並且會列出三個版本各讀到什麼：

- **v1**：只看過乾淨的車牌
- **v2**：看過髒的、糊的、歪的、反光的
- **v3**：v2 加上「前三個是英文、後四個是數字」的規則

## 3. 跑完整測試

```bash
python benchmark.py        # 每一級 300 張，需要幾分鐘；想快一點就用 python benchmark.py 50
```

## 4. 自己重新訓練

```bash
python backgrounds.py 1000         # 先產生背景圖
python train_char.py clean 1200    # v1
python train_char.py hard 6000     # v2，RTX 3050 約 30 分鐘
python train_det.py 7000           # 找車牌的模型，RTX 3050 約 12 分鐘
```

會蓋掉 `weights/` 裡的檔案，想留著請先備份。

## 它怎麼運作

1. **找**：一個小型神經網路找出車牌的四個角（`train_det.py`）
2. **拉正**：把歪的車牌壓平
3. **切**：每個字的位置固定，直接切成七塊
4. **認字**：另一個神經網路從 35 個答案裡挑最像的（`train_char.py`）

兩種模型各約 95 萬個參數。訓練用的車牌全部由 `plate.py` 和 `sim.py` 畫出來，沒有使用任何車牌資料集。

| 檔案 | 用途 |
|---|---|
| `alpr.py` | 主程式：找、拉正、切、認字 |
| `plate.py` | 畫車牌（字型是自己畫的，跟真的有差異） |
| `sim.py` | 泥巴、反光、模糊、黑暗、角度 |
| `models.py` | 兩個神經網路 |

## 限制

- **沒有用真車牌測試過。** 所有數字都來自電腦模擬，拿真實照片來用，效果很可能比較差。
- 只支援新式七碼車牌（三個英文加四個數字）。舊式、機車、電動車的車牌不支援。
- 一張圖只讀一個車牌。
- 車牌不用字母 O，程式把 O 和 0 當成同一個字。
- `benchmark.py` 的數字跟影片會有落差。影片測試用的背景取自我自己的影片素材，不能公開，這裡換成程式產生的背景，比較單純，所以部分項目分數較高。影片用的原始數字在 `results/results.json`，公開版的在 `results/benchmark.txt`。

## 授權

程式和模型：MIT，可以自由使用和修改。

`examples/` 裡的汽車 3D 模型：[Car Concept](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/CarConcept)，Khronos Group，CC BY 4.0（已修改）。
