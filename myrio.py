import cv2
import numpy as np

image_size = 128


def preprocess(image):
    image = cv2.resize(image, (image_size, image_size))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    x = image.astype(np.float32) / 255.0
    x = np.transpose(x, (2, 0, 1))
    return x


def relu6(x):
    return np.minimum(np.maximum(x, 0), 6)


def im2col_np(x, kernel_size, stride, padding):
    C, H, W = x.shape
    kH, kW = kernel_size
    x_padded = np.pad(
        x, ((0, 0), (padding, padding), (padding, padding)), mode="constant"
    )
    H_p, W_p = x_padded.shape[1], x_padded.shape[2]
    out_h = (H_p - kH) // stride + 1
    out_w = (W_p - kW) // stride + 1
    shape = (C, out_h, out_w, kH, kW)
    strides = (
        x_padded.strides[0],
        stride * x_padded.strides[1],
        stride * x_padded.strides[2],
        x_padded.strides[1],
        x_padded.strides[2],
    )
    col = np.lib.stride_tricks.as_strided(x_padded, shape=shape, strides=strides)
    col = col.transpose(0, 3, 4, 1, 2).reshape(C * kH * kW, out_h * out_w)
    return col, out_h, out_w


def group_conv2d_im2col_np(x, weight, bias=None, stride=1, padding=0, groups=1):
    C, H, W = x.shape
    out_channels, C_per_group, kH, kW = weight.shape

    H_out = (H + 2 * padding - kH) // stride + 1
    W_out = (W + 2 * padding - kW) // stride + 1

    assert C % groups == 0, "input channels must be divisible by groups"
    assert out_channels % groups == 0, "output channels must be divisible by groups"
    in_channels_per_group = C // groups
    out_channels_per_group = out_channels // groups

    outputs = []
    for g in range(groups):
        x_g = x[g * in_channels_per_group : (g + 1) * in_channels_per_group, :, :]
        col, out_h, out_w = im2col_np(x_g, (kH, kW), stride, padding)
        weight_g = weight[
            g * out_channels_per_group : (g + 1) * out_channels_per_group
        ].reshape(out_channels_per_group, -1)
        out_g = weight_g @ col
        if bias is not None:
            bias_g = bias[
                g * out_channels_per_group : (g + 1) * out_channels_per_group
            ].reshape(-1, 1)
            out_g = out_g + bias_g
        out_g = out_g.reshape(out_channels_per_group, out_h, out_w)
        outputs.append(out_g)
    out = np.concatenate(outputs, axis=0)
    return out


def conv2d(x, weight, bias, stride=1, padding=0, groups=1):
    return group_conv2d_im2col_np(x, weight, bias, stride, padding, groups)


def batch_norm(x, weight, bias, running_mean, running_var, eps=1e-5):
    return (x - running_mean[:, None, None]) / np.sqrt(
        running_var[:, None, None] + eps
    ) * weight[:, None, None] + bias[:, None, None]


def adaptive_avg_pool(x, output_size=(1, 1)):
    C, H, W = x.shape
    pooled = np.zeros((C, 1, 1), dtype=np.float32)
    for c in range(C):
        pooled[c, 0, 0] = np.mean(x[c])
    return pooled


def fc(x, weight, bias):
    return np.dot(weight, x) + bias


# MobileNetV2 各個 Bottleneck 模塊的超參數
block_in_channels = [16, 16, 24]
block_out_channels = [16, 24, 32]
block_strides = [1, 2, 1]
block_expansions = [1, 6, 6]


def bottleneck_block(x, params, i):
    stride = block_strides[i]
    in_ch = block_in_channels[i]
    out_ch = block_out_channels[i]
    expansion = block_expansions[i]
    # 第一層 1x1 卷積
    w_conv1 = params["bottlenecks_{}_conv1_weight".format(i)]
    bias_conv1 = np.zeros((w_conv1.shape[0],), dtype=np.float32)
    x1 = conv2d(x, w_conv1, bias_conv1, stride=1, padding=0, groups=1)
    x1 = batch_norm(
        x1,
        params["bottlenecks_{}_bn1_weight".format(i)],
        params["bottlenecks_{}_bn1_bias".format(i)],
        params["bottlenecks_{}_bn1_running_mean".format(i)],
        params["bottlenecks_{}_bn1_running_var".format(i)],
    )
    x1 = relu6(x1)
    # 第二層 3x3 深度卷積（groups 等於卷積核數）
    w_conv2 = params["bottlenecks_{}_conv2_weight".format(i)]
    bias_conv2 = np.zeros((w_conv2.shape[0],), dtype=np.float32)
    x1 = conv2d(
        x1, w_conv2, bias_conv2, stride=stride, padding=1, groups=w_conv2.shape[0]
    )
    x1 = batch_norm(
        x1,
        params["bottlenecks_{}_bn2_weight".format(i)],
        params["bottlenecks_{}_bn2_bias".format(i)],
        params["bottlenecks_{}_bn2_running_mean".format(i)],
        params["bottlenecks_{}_bn2_running_var".format(i)],
    )
    x1 = relu6(x1)
    # 第三層 1x1 卷積
    w_conv3 = params["bottlenecks_{}_conv3_weight".format(i)]
    bias_conv3 = np.zeros((w_conv3.shape[0],), dtype=np.float32)
    x1 = conv2d(x1, w_conv3, bias_conv3, stride=1, padding=0, groups=1)
    x1 = batch_norm(
        x1,
        params["bottlenecks_{}_bn3_weight".format(i)],
        params["bottlenecks_{}_bn3_bias".format(i)],
        params["bottlenecks_{}_bn3_running_mean".format(i)],
        params["bottlenecks_{}_bn3_running_var".format(i)],
    )
    if stride == 1 and x.shape[0] == x1.shape[0]:
        x1 = x1 + x
    return x1


def forward_mobilenetv2(x, params):
    # 第一層 conv + bn + ReLU6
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

    # 6 個 Bottleneck 模塊
    for i in range(len(block_strides)):
        x = bottleneck_block(x, params, i)

    # conv2 + bn + ReLU6
    conv2_w = params["conv2_weight"]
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

    # 自適應平均池化
    x = adaptive_avg_pool(x, (1, 1))
    x = x.reshape(-1)

    # 全連接層
    out = fc(x, params["fc_weight"], params["fc_bias"])
    return out


if __name__ == "__main__":
    import os

    params_npz = np.load("weight_best.npz")
    params = {key: params_npz[key] for key in params_npz.files}

    def transform(image):
        return preprocess(image)

    # 輸入路徑，可以是一個圖片檔案或是一個資料夾
    input_path = "image"  # 請將此處換成您的資料夾路徑或圖片檔案路徑

    valid_ext = [".jpg", ".jpeg", ".png", ".bmp"]
    if os.path.isdir(input_path):
        for filename in os.listdir(input_path):
            ext = os.path.splitext(filename)[1].lower()
            if ext not in valid_ext:
                continue
            file_path = os.path.join(input_path, filename)
            image = cv2.imread(file_path)
            if image is None:
                continue
            image_np = transform(image)
            output = forward_mobilenetv2(image_np, params)
            pred = int(np.argmax(output))
            print("{} {}".format(filename, pred))
    elif os.path.isfile(input_path):
        image = cv2.imread(input_path)
        image_np = transform(image)
        output = forward_mobilenetv2(image_np, params)
        pred = int(np.argmax(output))
        print("{}".format(pred))
    else:
        print("輸入路徑不存在")
