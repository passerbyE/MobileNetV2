import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image

num_classes = 16
image_size = 128


# --- 以下实现 groups（分组卷积）的 im2col 方法 ---
def group_conv2d_im2col(x, weight, bias=None, stride=1, padding=0, groups=1):
    """
    使用 im2col 方法实现分组卷积
    x: 输入 tensor，形状 (N, C, H, W)
    weight: 卷积核，形状 (out_channels, in_channels_per_group, kH, kW)
    bias: 偏置项，形状 (out_channels) 或 None
    stride: 卷积步幅，int 或 tuple
    padding: 填充大小，int 或 tuple
    groups: 分组数
    """
    N, C, H, W = x.shape
    out_channels, _, kH, kW = weight.shape

    # 保证 stride 和 padding 为 tuple 格式
    if isinstance(stride, int):
        stride = (stride, stride)
    if isinstance(padding, int):
        padding = (padding, padding)

    # 计算输出尺寸
    H_out = (H + 2 * padding[0] - kH) // stride[0] + 1
    W_out = (W + 2 * padding[1] - kW) // stride[1] + 1

    # 每组的输入和输出通道数
    assert C % groups == 0, "输入通道数必须能被 groups 整除"
    assert out_channels % groups == 0, "输出通道数必须能被 groups 整除"
    in_channels_per_group = C // groups
    out_channels_per_group = out_channels // groups

    outputs = []
    # 按组处理
    for g in range(groups):
        # 取出第 g 组的输入
        x_g = x[:, g * in_channels_per_group : (g + 1) * in_channels_per_group, :, :]
        # 使用 unfold (im2col) 将每个卷积窗口摊平成一列，形状变成 (N, in_channels_per_group * kH * kW, L)
        x_unfold = torch.nn.functional.unfold(
            x_g, kernel_size=(kH, kW), dilation=1, padding=padding, stride=stride
        )
        # 取出第 g 组的卷积核，并 reshape 为 (out_channels_per_group, in_channels_per_group * kH * kW)
        weight_g = weight[
            g * out_channels_per_group : (g + 1) * out_channels_per_group
        ].reshape(out_channels_per_group, -1)
        # 矩阵相乘，计算卷积结果，结果形状为 (N, out_channels_per_group, L)
        out_g = weight_g @ x_unfold
        if bias is not None:
            bias_g = bias[
                g * out_channels_per_group : (g + 1) * out_channels_per_group
            ].view(1, -1, 1)
            out_g = out_g + bias_g
        # 将 L 展平成空间尺寸 (H_out, W_out)
        out_g = out_g.view(N, out_channels_per_group, H_out, W_out)
        outputs.append(out_g)
    # 将各组结果在通道维度上拼接
    out = torch.cat(outputs, dim=1)
    return out


class GroupConv2d_im2col(nn.Module):
    """
    自定义卷积层，使用 im2col 实现分组卷积
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        groups=1,
        bias=False,
    ):
        super(GroupConv2d_im2col, self).__init__()
        self.stride = stride
        self.padding = padding
        self.groups = groups
        self.kernel_size = (
            kernel_size
            if isinstance(kernel_size, tuple)
            else (kernel_size, kernel_size)
        )
        self.in_channels = in_channels
        self.out_channels = out_channels
        assert in_channels % groups == 0, "in_channels 必须能被 groups 整除"
        assert out_channels % groups == 0, "out_channels 必须能被 groups 整除"
        # 初始化 weight，这里简单使用正态分布初始化
        self.weight = nn.Parameter(
            torch.randn(out_channels, in_channels // groups, *self.kernel_size)
        )
        if bias:
            self.bias = nn.Parameter(torch.randn(out_channels))
        else:
            self.bias = None

    def forward(self, x):
        return group_conv2d_im2col(
            x,
            self.weight,
            self.bias,
            stride=self.stride,
            padding=self.padding,
            groups=self.groups,
        )


# --- MobileNetV2 模型部分 ---
class Bottleneck(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expansion):
        super(Bottleneck, self).__init__()
        self.stride = stride
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.expansion = expansion
        self.use_residual = self.stride == 1 and self.in_channels == self.out_channels

        # 第一层 1×1 卷积，groups=1
        self.conv1 = GroupConv2d_im2col(
            in_channels,
            in_channels * expansion,
            kernel_size=1,
            stride=1,
            padding=0,
            groups=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(in_channels * expansion)
        # 第二层 depthwise 3×3 卷积，groups = in_channels * expansion
        self.conv2 = GroupConv2d_im2col(
            in_channels * expansion,
            in_channels * expansion,
            kernel_size=3,
            stride=stride,
            padding=1,
            groups=in_channels * expansion,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(in_channels * expansion)
        # 第三层 1×1 卷积，groups=1
        self.conv3 = GroupConv2d_im2col(
            in_channels * expansion,
            out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            groups=1,
            bias=False,
        )
        self.bn3 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        residual = x
        x = F.relu6(self.bn1(self.conv1(x)))
        x = F.relu6(self.bn2(self.conv2(x)))
        x = self.bn3(self.conv3(x))
        if self.use_residual:
            x += residual
        return x


class MobileNetV2(nn.Module):
    def __init__(self, num_classes=num_classes):
        super(MobileNetV2, self).__init__()
        # 第一层卷积 3×3，groups=1
        self.conv1 = GroupConv2d_im2col(
            3, 16, kernel_size=3, stride=2, padding=1, groups=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(16)
        self.bottlenecks = nn.Sequential(
            Bottleneck(16, 16, 1, 1),
            Bottleneck(16, 24, 2, 6),
            Bottleneck(24, 32, 1, 6),
        )
        # 第二层卷积 1×1，groups=1
        self.conv2 = GroupConv2d_im2col(
            32, 32, kernel_size=1, stride=1, padding=0, groups=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(32)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(32, num_classes)

    def forward(self, x):
        x = F.relu6(self.bn1(self.conv1(x)))
        x = self.bottlenecks(x)
        x = F.relu6(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        output = self.fc(x)
        return output


def inference_folder(model, folder_path, transform):
    """
    批量预测文件夹中的所有图片
    :param model: 加载好的模型
    :param folder_path: 图片文件夹路径
    :param transform: 数据预处理流程
    :return: 包含（文件名，预测结果）的字典
    """
    results = {}

    # 支持的文件格式
    valid_extensions = [".jpg", ".jpeg", ".png", ".bmp"]

    # 遍历文件夹
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)

        # 跳过子目录和非图片文件
        if os.path.isdir(file_path):
            continue
        if not os.path.splitext(filename)[1].lower() in valid_extensions:
            continue

        try:
            # 加载并预处理图片
            image = Image.open(file_path).convert("RGB")
            image = image.resize((image_size, image_size))
            image_tensor = transform(image).unsqueeze(0)

            # 预测
            with torch.no_grad():
                output = model(image_tensor)
                _, predicted = torch.max(output, 1)
                results[filename] = predicted.item()

        except Exception as e:
            print(f"处理文件 {filename} 时发生错误: {str(e)}")
            continue

    return results


if __name__ == "__main__":
    # 初始化模型
    cnn = MobileNetV2()
    cnn.load_state_dict(
        torch.load(r"C:\Users\info115\Desktop\MobileNetV2\weight_best.pth")
    )
    cnn.eval()

    # 数据预处理
    transform = transforms.Compose([transforms.ToTensor()])

    # 输入路径（可以是文件或文件夹）
    input_path = r"C:\Users\info115\Desktop\MobileNetV2\testing"
    ans = 0
    tmpmub = 0

    # 判断输入类型
    if os.path.isdir(input_path):
        # 如果是文件夹，进行批量预测
        results = inference_folder(cnn, input_path, transform)

        # 打印结果
        print("\n预测结果：")
        for filename, pred in results.items():
            print(f"{filename}: {pred}")
            if pred == ans:
                tmpmub += 1
        print(f"正确率：{tmpmub / len(results.items()) * 100:.2f}%")

    elif os.path.isfile(input_path):
        # 如果是单个文件，保持原有逻辑
        image = Image.open(input_path).convert("RGB")
        image = image.resize((image_size, image_size))
        image_tensor = transform(image).unsqueeze(0)

        with torch.no_grad():
            output = cnn(image_tensor)
            _, predicted = torch.max(output, 1)
            print(f"Predicted: {predicted.item()}")
    else:
        print("无效的输入路径")
