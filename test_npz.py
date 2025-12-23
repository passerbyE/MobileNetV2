import os

import cv2
import numpy as np

# 圖片尺寸
image_size = 128


# ---------------------- 輔助函數 ----------------------
def preprocess(image):
    """
    將 OpenCV 讀取的圖像（BGR, numpy 陣列）轉換為標準格式：
    1. 調整為指定尺寸 (image_size, image_size)
    2. 將 BGR 轉換為 RGB
    3. 轉為 float32 並歸一化到 [0, 1]
    4. 轉置為 (C, H, W)
    """
    image = cv2.resize(image, (image_size, image_size))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    x = image.astype(np.float32) / 255.0  # (H, W, 3)
    x = np.transpose(x, (2, 0, 1))  # (3, H, W)
    return x


def relu6(x):
    """ReLU6 激活函數"""
    return np.minimum(np.maximum(x, 0), 6)


def im2col_np(x, kernel_size, stride, padding):
    """
    將輸入 x (形狀 (C, H, W)) 進行 im2col 操作
    返回展開後的矩陣 shape: (C * kH * kW, out_h * out_w) 以及輸出高度與寬度
    """
    C, H, W = x.shape
    kH, kW = kernel_size
    # 填充
    x_padded = np.pad(
        x, ((0, 0), (padding, padding), (padding, padding)), mode="constant"
    )
    H_p, W_p = x_padded.shape[1], x_padded.shape[2]
    # 計算輸出尺寸
    out_h = (H_p - kH) // stride + 1
    out_w = (W_p - kW) // stride + 1
    # 利用 as_strided 實現滑窗操作
    shape = (C, out_h, out_w, kH, kW)
    strides = (
        x_padded.strides[0],
        stride * x_padded.strides[1],
        stride * x_padded.strides[2],
        x_padded.strides[1],
        x_padded.strides[2],
    )
    col = np.lib.stride_tricks.as_strided(x_padded, shape=shape, strides=strides)
    # 轉置並 reshape 為 (C * kH * kW, out_h*out_w)
    col = col.transpose(0, 3, 4, 1, 2).reshape(C * kH * kW, out_h * out_w)
    return col, out_h, out_w


def group_conv2d_im2col_np(x, weight, bias=None, stride=1, padding=0, groups=1):
    """
    使用 im2col 方法實現分組卷積（numpy 版本）
    x: 輸入特徵圖，形狀 (C, H, W)
    weight: 卷積核，形狀 (out_channels, in_channels_per_group, kH, kW)
    bias: 偏置項，形狀 (out_channels,) 或 None
    stride: 卷積步幅（int）
    padding: 填充大小（int）
    groups: 分組數
    返回：輸出特徵圖，形狀 (out_channels, H_out, W_out)
    """
    C, H, W = x.shape
    out_channels, C_per_group, kH, kW = weight.shape

    # 計算輸出尺寸
    H_out = (H + 2 * padding - kH) // stride + 1
    W_out = (W + 2 * padding - kW) // stride + 1

    # 檢查各組通道數是否匹配
    assert C % groups == 0, "輸入通道數必須能被 groups 整除"
    assert out_channels % groups == 0, "輸出通道數必須能被 groups 整除"
    in_channels_per_group = C // groups
    out_channels_per_group = out_channels // groups

    outputs = []
    # 按組處理
    for g in range(groups):
        # 取出第 g 組的輸入
        x_g = x[g * in_channels_per_group : (g + 1) * in_channels_per_group, :, :]
        # 使用 im2col 將該組輸入展開，得到 shape: (in_channels_per_group * kH * kW, L)
        col, out_h, out_w = im2col_np(x_g, (kH, kW), stride, padding)
        # 取出該組卷積核，reshape 為 (out_channels_per_group, in_channels_per_group * kH * kW)
        weight_g = weight[
            g * out_channels_per_group : (g + 1) * out_channels_per_group
        ].reshape(out_channels_per_group, -1)
        # 矩陣乘法，結果 shape 為 (out_channels_per_group, out_h*out_w)
        out_g = weight_g @ col
        if bias is not None:
            bias_g = bias[
                g * out_channels_per_group : (g + 1) * out_channels_per_group
            ].reshape(-1, 1)
            out_g = out_g + bias_g
        # reshape 為 (out_channels_per_group, out_h, out_w)
        out_g = out_g.reshape(out_channels_per_group, out_h, out_w)
        outputs.append(out_g)
    # 在通道維度上拼接各組結果
    out = np.concatenate(outputs, axis=0)
    return out


# 將 conv2d 函數更新為使用 im2col 的版本
def conv2d(x, weight, bias, stride=1, padding=0, groups=1):
    """
    使用 im2col 方法實現 2D 卷積（支持 groups 卷積）
    x: 輸入特徵圖，形狀 (C, H, W)
    weight: 卷積核，形狀 (C_out, C_in/groups, kH, kW)
    bias: 偏置，形狀 (C_out,)
    stride: 步幅（int）
    padding: 填充（int）
    groups: 分組數
    返回：輸出特徵圖，形狀 (C_out, H_out, W_out)
    """
    return group_conv2d_im2col_np(x, weight, bias, stride, padding, groups)


def batch_norm(x, weight, bias, running_mean, running_var, eps=1e-5):
    """
    實現 Batch Normalization（針對 shape (C, H, W) 的特徵圖）
    """
    return (x - running_mean[:, None, None]) / np.sqrt(
        running_var[:, None, None] + eps
    ) * weight[:, None, None] + bias[:, None, None]


def adaptive_avg_pool(x, output_size=(1, 1)):
    """
    自適應平均池化：將輸入 x (C, H, W) 池化到 (C, output_H, output_W)
    這裡僅實現 output_size=(1, 1)
    """
    C, H, W = x.shape
    pooled = np.zeros((C, 1, 1), dtype=np.float32)
    for c in range(C):
        pooled[c, 0, 0] = np.mean(x[c])
    return pooled


def fc(x, weight, bias):
    """
    全連接層計算
    x: 輸入向量，形狀 (in_features,)
    weight: 權重矩陣，形狀 (out_features, in_features)
    bias: 偏置，形狀 (out_features,)
    返回：輸出向量，形狀 (out_features,)
    """
    return np.dot(weight, x) + bias


# ---------------------- MobileNetV2 相關函數 ----------------------
# 針對 MobileNetV2（簡化版）的瓶頸模塊，提前定義各個 block 的超參數
block_in_channels = [16, 16, 24, 32]
block_out_channels = [16, 24, 32, 64]
block_strides = [1, 2, 1, 2]
block_expansions = [1, 6, 6, 6]


def bottleneck_block(x, params, i):
    """
    實現 MobileNetV2 的一個 Bottleneck 模塊（第 i 個 block）
    輸入 x 形狀 (C_in, H, W)
    """
    stride = block_strides[i]
    in_ch = block_in_channels[i]
    out_ch = block_out_channels[i]
    expansion = block_expansions[i]
    # ----- conv1: 1x1 卷積（擴張） -----
    w_conv1 = params[
        f"bottlenecks_{i}_conv1_weight"
    ]  # shape: (in_ch * expansion, in_ch, 1, 1)
    bias_conv1 = np.zeros((w_conv1.shape[0],), dtype=np.float32)
    x1 = conv2d(x, w_conv1, bias_conv1, stride=1, padding=0, groups=1)
    x1 = batch_norm(
        x1,
        params[f"bottlenecks_{i}_bn1_weight"],
        params[f"bottlenecks_{i}_bn1_bias"],
        params[f"bottlenecks_{i}_bn1_running_mean"],
        params[f"bottlenecks_{i}_bn1_running_var"],
    )
    x1 = relu6(x1)

    # ----- conv2: 3x3 深度卷積（depthwise） -----
    # 此處 weight shape: (in_ch * expansion, 1, 3, 3)
    w_conv2 = params[f"bottlenecks_{i}_conv2_weight"]
    bias_conv2 = np.zeros((w_conv2.shape[0],), dtype=np.float32)
    # groups 等於通道數（即 in_ch * expansion）
    x1 = conv2d(
        x1, w_conv2, bias_conv2, stride=stride, padding=1, groups=w_conv2.shape[0]
    )
    x1 = batch_norm(
        x1,
        params[f"bottlenecks_{i}_bn2_weight"],
        params[f"bottlenecks_{i}_bn2_bias"],
        params[f"bottlenecks_{i}_bn2_running_mean"],
        params[f"bottlenecks_{i}_bn2_running_var"],
    )
    x1 = relu6(x1)

    # ----- conv3: 1x1 卷積（降維） -----
    w_conv3 = params[
        f"bottlenecks_{i}_conv3_weight"
    ]  # shape: (out_ch, in_ch * expansion, 1, 1)
    bias_conv3 = np.zeros((w_conv3.shape[0],), dtype=np.float32)
    x1 = conv2d(x1, w_conv3, bias_conv3, stride=1, padding=0, groups=1)
    x1 = batch_norm(
        x1,
        params[f"bottlenecks_{i}_bn3_weight"],
        params[f"bottlenecks_{i}_bn3_bias"],
        params[f"bottlenecks_{i}_bn3_running_mean"],
        params[f"bottlenecks_{i}_bn3_running_var"],
    )
    # ----- 殘差連接（僅當 stride==1 且輸入、輸出通道數一致時） -----
    if stride == 1 and x.shape[0] == x1.shape[0]:
        x1 = x1 + x
    return x1


def forward_mobilenetv2(x, params):
    """
    MobileNetV2（簡化版）前向推理
    x: 預處理後的圖像，形狀 (3, H, W)
    params: 參數字典（從 npz 文件中加載）
    返回：最終全連接層輸出（未經 softmax）
    """
    # ----- 第一層 conv + bn + ReLU6 -----
    # conv1: weight shape (16, 3, 3, 3)；conv 層無偏置
    conv1_w = params["conv1_weight"]
    conv1_bias = np.zeros((conv1_w.shape[0],), dtype=np.float32)
    x = conv2d(x, conv1_w, conv1_bias, stride=2, padding=1, groups=1)
    x = batch_norm(
        x,
        params["bn1_weight"],
        params["bn1_bias"],
        params["bn1_running_mean"],
        params["bn1_running_var"],
    )
    x = relu6(x)

    # ----- 6 個 Bottleneck 模塊 -----
    for i in range(5):
        x = bottleneck_block(x, params, i)

    # ----- conv2 + bn + ReLU6 -----
    conv2_w = params["conv2_weight"]  # shape (128, 128, 1, 1)
    conv2_bias = np.zeros((conv2_w.shape[0],), dtype=np.float32)
    x = conv2d(x, conv2_w, conv2_bias, stride=1, padding=0, groups=1)
    x = batch_norm(
        x,
        params["bn2_weight"],
        params["bn2_bias"],
        params["bn2_running_mean"],
        params["bn2_running_var"],
    )
    x = relu6(x)

    # ----- 自適應平均池化 -----
    x = adaptive_avg_pool(x, (1, 1))  # 結果形狀 (128, 1, 1)
    x = x.reshape(-1)  # 變為 (128,)

    # ----- 全連接層 -----
    out = fc(x, params["fc_weight"], params["fc_bias"])  # shape (num_classes,)
    return out


# ---------------------- 批量預測函數 ----------------------
def inference_folder(params, folder_path, transform):
    """
    批量預測文件夾中的所有圖片
    :param params: 模型參數字典
    :param folder_path: 圖片文件夾路徑
    :param transform: 圖像預處理函數
    :return: 字典 {文件名: 預測結果}
    """
    results = {}
    valid_extensions = [".jpg", ".jpeg", ".png", ".bmp"]
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        if os.path.isdir(file_path):
            continue
        ext = os.path.splitext(filename)[1].lower()
        if ext not in valid_extensions:
            continue
        try:
            image = cv2.imread(file_path)
            if image is None:
                print(f"無法加載圖片 {filename}")
                continue
            image_np = transform(image)  # (3, H, W)
            output = forward_mobilenetv2(image_np, params)
            pred = int(np.argmax(output))
            results[filename] = pred
        except Exception as e:
            print(f"處理文件 {filename} 時發生錯誤: {str(e)}")
    return results


# ---------------------- 主程序 ----------------------
if __name__ == "__main__":
    # 加載 npz 模型參數文件（請確保文件中的鍵名稱與下述對應）
    params_npz = np.load(r"C:\Users\info115\Desktop\MobileNetV2\weight_best.npz")
    # 將 npz 中的數據轉換為字典
    params = {key: params_npz[key] for key in params_npz.files}

    # 定義預處理函數（這裡使用 preprocess）
    def transform(image):
        return preprocess(image)

    # 輸入路徑（可以是文件夾或單個圖片文件）
    input_path = r"C:\Users\info115\Desktop\MobileNetV2\testing"

    if os.path.isdir(input_path):
        results = inference_folder(params, input_path, transform)
        print("\n預測結果：")
        for filename, pred in results.items():
            print(f"{filename}: {pred}")
    elif os.path.isfile(input_path):
        image = cv2.imread(input_path)
        if image is None:
            print("無法加載圖片")
        else:
            image_np = transform(image)
            output = forward_mobilenetv2(image_np, params)
            pred = int(np.argmax(output))
            print(f"Predicted: {pred}")
    else:
        print("無效的輸入路徑")
