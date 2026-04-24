# Week3：AI物体検出（実践）

## この回の目的

Raspberry Pi にカメラを接続し、AI（物体検出）をリアルタイムで動かします。  
「AI がどう動くか」の仕組みを理解した上で、実際にカメラ映像から物体を検出できる状態を目指します。

---

## ゴール

- AI 物体検出の仕組みを理解する
- カメラ映像に対してリアルタイムで物体検出ができる

---

## 使用技術

| 技術 | 説明 |
|------|------|
| Python | メインのプログラミング言語 |
| OpenCV（cv2） | 画像処理・AI推論ライブラリ |
| YOLO（YOLOv4-tiny） | 軽量物体検出モデル |
| picamera2 | Raspberry Pi カメラ制御 |

---

## AI物体検出の仕組み（重要）

AI が物体を検出するまでの流れは以下の通りです：

```
カメラ映像取得 → 前処理（blob変換） → AI推論（YOLO） → 結果取得 → 枠描画・表示
```

### 各ステップの説明

| ステップ | 処理 | コード上の対応 |
|----------|------|---------------|
| 映像取得 | カメラからフレームを取得 | `picam2.capture_array()` |
| 前処理 | AI に入力できる形式に変換 | `cv2.dnn.blobFromImage()` |
| AI推論 | YOLO モデルで物体を検出 | `net.forward()` |
| 結果取得 | クラス名・信頼度・座標を取り出す | `scores`, `class_id`, `confidence` |
| 描画・表示 | 検出枠とラベルを映像に重ねる | `cv2.rectangle()`, `cv2.putText()` |

---

## 事前準備

以下のファイルを **同じフォルダ** に配置してください：

- `yolov4-tiny.cfg`
- `yolov4-tiny.weights`
- `coco.names`

---

## 実装：カメラでリアルタイム検出

### コード（`camera_detect.py`）

```python
from picamera2 import Picamera2
import cv2
import numpy as np
import time

# =========================
# カメラ初期化
# =========================
picam2 = Picamera2()
picam2.start()
time.sleep(2)  # カメラ安定待ち

# =========================
# AIモデル読み込み
# =========================
net = cv2.dnn.readNet("yolov4-tiny.weights", "yolov4-tiny.cfg")

# クラス名（検出できる物体の種類）
with open("coco.names", "r") as f:
    classes = [line.strip() for line in f.readlines()]

# =========================
# メインループ
# =========================
while True:

    # カメラからフレーム取得
    frame = picam2.capture_array()
    height, width, _ = frame.shape

    # --- 前処理 ---
    # AIに入力できる形式（blob）に変換
    blob = cv2.dnn.blobFromImage(frame, 1/255.0, (320, 320), swapRB=True)
    net.setInput(blob)

    # --- AI推論 ---
    outputs = net.forward(net.getUnconnectedOutLayersNames())

    # --- 結果処理 ---
    for output in outputs:
        for detection in output:
            scores = detection[5:]           # 各クラスのスコア
            class_id = np.argmax(scores)     # 最も高いスコアのクラス番号
            confidence = scores[class_id]    # その信頼度

            # 信頼度が50%以上の検出のみ採用
            if confidence > 0.5:
                # バウンディングボックスの座標計算
                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)

                label = classes[class_id]

                # 検出枠とラベルを描画
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, f"{label} {confidence:.2f}", (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                print(f"Detected: {label} ({confidence:.2f})")

    # 映像表示
    cv2.imshow("AI Detection", frame)

    # 'q' キーで終了
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()
```

---

## コードのポイント解説

### 信頼度（confidence）とは？

```python
if confidence > 0.5:
```

- 0〜1 の値で、AI がどれだけ「この物体だ」と確信しているかを表す
- `0.5`（50%）以上を採用している
- 検出されない場合は `0.3` に下げると増える（誤検出も増える）

### 解像度（320, 320）とは？

```python
blob = cv2.dnn.blobFromImage(frame, 1/255.0, (320, 320), swapRB=True)
```

- AI への入力サイズ
- 大きくすると精度が上がるが処理が遅くなる
- Raspberry Pi では `320x320` が適切

---

## よくあるエラーと対処法

### モデルが読み込めない

- `.cfg` / `.weights` / `.names` のパスを確認する
- ファイルがフォルダに存在するか確認する

### カメラが起動しない

- `picamera2` が未インストール → `pip install picamera2`
- カメラケーブルの接続を確認する

### 物体が検出されない

- `confidence > 0.5` を `confidence > 0.3` に下げる
- カメラの向き・明るさを確認する

### 動作が遅い

- 解像度を下げる：`(320, 320)` → `(224, 224)`
- フレームを間引く（数フレームに 1 回だけ推論する）

---

## まとめ

- AI 物体検出は「映像取得 → 前処理 → 推論 → 描画」の流れ
- Raspberry Pi でも軽量モデル（YOLOv4-tiny）なら動く
- `confidence`（信頼度）と解像度がパフォーマンスのキーポイント

---

## 次回予告（Week4）

Week3 で動かした AI 検出に、以下を追加してシステムを完成させます：

- 距離センサによるトリガー（近づいたときだけ AI を起動）
- 検出結果の CSV ログ保存
- LED による通知

