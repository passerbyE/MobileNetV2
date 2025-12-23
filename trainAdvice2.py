import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image
from torch.utils import data as data_

# 超参数保持不变
EPOCH = 10
BATCH_SIZE = 8  # 減少批次大小
LR = 0.001
num_classes = 16
image_size = 224  # 調整影像大小


# 自定义数据集类
class CustomDataset(data_.Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths = []
        self.labels = []

        # 遍历所有子目录（每个子目录代表一个类别）
        for class_name in sorted(os.listdir(root_dir)):
            class_dir = os.path.join(root_dir, class_name)
            if os.path.isdir(class_dir):
                for img_name in os.listdir(class_dir):
                    self.image_paths.append(os.path.join(class_dir, img_name))
                    self.labels.append(int(class_name))  # 假设文件夹名称即为类别标签

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        image = image.resize((image_size, image_size))  # 調整影像大小
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)

        return image, label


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


if __name__ == "__main__":
    # 设备设置：使用 cuda（如果可用）
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("使用设备：", device)

    # 数据预处理
    transform = torchvision.transforms.Compose(
        [
            torchvision.transforms.ToTensor(),
        ]
    )

    # 加载训练数据集
    train_data = CustomDataset(
        root_dir=r"C:\Users\info115\Desktop\version\version2\train",  # 修改为你的训练数据路径
        transform=transform,
    )

    print("训练集样本数:", len(train_data))
    print("样本尺寸:", train_data[0][0].shape)

    # 创建 DataLoader
    train_loader = data_.DataLoader(
        dataset=train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=2
    )

    # 加载测试数据集
    test_data = CustomDataset(
        root_dir=r"C:\Users\info115\Desktop\version\version2\test",  # 修改为你的测试数据路径
        transform=transform,
    )

    # 准备测试数据
    test_x = []
    test_y = []
    for img, label in test_data:
        test_x.append(img)
        test_y.append(label)

    test_x = torch.stack(test_x).to(device)
    test_y = torch.tensor(test_y).to(device)

    # 初始化模型、优化器和损失函数
    cnn = MobileNetV2(num_classes=num_classes).to(device)
    print(cnn)
    optimizer = torch.optim.Adam(cnn.parameters(), lr=LR)
    loss_func = nn.CrossEntropyLoss()

    best_accuracy = 0.0
    # 训练循环
    for epoch in range(EPOCH):
        for step, (batch_x, batch_y) in enumerate(train_loader):
            # 将数据移到 device 上
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            output = cnn(batch_x)
            loss = loss_func(output, batch_y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if step % 50 == 0:
                cnn.eval()  # 评估模式
                with torch.no_grad():
                    torch.cuda.empty_cache()  # 釋放未使用的 GPU 記憶體
                    test_output = cnn(test_x)
                    pred_y = torch.max(test_output, 1)[1].data.cpu().numpy()
                    accuracy = float(
                        (pred_y == test_y.cpu().numpy()).astype(int).sum()
                    ) / float(test_y.size(0))
                    print(
                        f"Epoch: {epoch + 1} | Step: {step + 1} | Train loss: {loss.data.cpu().numpy():.4f} | Test accuracy: {accuracy:.2f}"
                    )
                    # 保存 accuracy 最好的模型
                    if accuracy > best_accuracy:
                        torch.save(
                            cnn.state_dict(),
                            "C:/Users/info115/Desktop/MobileNetV2/weight_best.pth",
                        )
                        best_accuracy = accuracy
                cnn.train()  # 恢复训练模式

    # 保存模型
    torch.save(cnn.state_dict(), "C:/Users/info115/Desktop/MobileNetV2/weight_last.pth")
    print("模型已保存")
