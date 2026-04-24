from picamera2 import Picamera2
import cv2
import numpy as np
import time

# =========================
# カメラ初期化
# =========================
picam2 = Picamera2()
# 解像度を640x480に設定（デフォルトは高解像度で重いため）
config = picam2.create_preview_configuration(main={"size": (640, 480)})
picam2.configure(config)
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
try:
    while True:

        # カメラからフレーム取得
        frame = picam2.capture_array()
        # picamera2はRGB出力→OpenCVはBGRを前提とするため変換
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        height, width, _ = frame.shape

        # --- 前処理 ---
        # AIに入力できる形式（blob）に変換
        # swapRB=True: BGRをRGBに変換してYOLOモデルへ渡す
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

except KeyboardInterrupt:
    print("終了します")
finally:
    cv2.destroyAllWindows()
    picam2.stop()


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
