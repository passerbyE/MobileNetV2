from test import MobileNetV2, image_size  # 確認 test.py 與此檔案在同一資料夾

import cv2
import torch
import torchvision.transforms as transforms
from PIL import Image

# 載入模型與權重 (依照 FutureWarning 可考慮設定 weights_only=True)
model = MobileNetV2()
# 注意：請根據需要設定 weights_only 參數，在確保權重檔案可信任時可省略
model.load_state_dict(
    torch.load(r"C:\Users\info115\Desktop\MobileNetV2\weight_best.pth")
)
model.eval()

# 定義影像預處理流程
transform = transforms.Compose([transforms.ToTensor()])

# 開啟相機
cap = cv2.VideoCapture(1)
if not cap.isOpened():
    print("無法開啟相機")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("無法讀取畫面")
        break

    # 將 OpenCV BGR 格式轉換為 PIL Image（RGB），並調整尺寸
    pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    pil_image = pil_image.resize((image_size, image_size))
    image_tensor = transform(pil_image).unsqueeze(0)

    # 模型推論
    with torch.no_grad():
        output = model(image_tensor)
        _, predicted = torch.max(output, 1)
        label = predicted.item()

    # 將預測結果繪製在影像上
    cv2.putText(
        frame,
        f"Predicted: {label}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2,
    )

    cv2.imshow("Camera Test", frame)
    # 按下 q 鍵離開
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
