import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image
from torch.utils import data as data_

# 超參數
EPOCH = 10
BATCH_SIZE = 4
LR = 0.001
num_classes = 16
image_size = 224

# 設備設置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("使用設備：", device)
print("CUDA 是否可用:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU 設備名稱:", torch.cuda.get_device_name(0))
    print("初始 GPU 記憶體使用量:", torch.cuda.memory_allocated() / 1024**2, "MB")


# 自定義數據集類
class CustomDataset(data_.Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths = []
        self.labels = []

        # 遍歷所有子目錄（每個子目錄代表一個類別）
        for class_name in sorted(os.listdir(root_dir)):
            class_dir = os.path.join(root_dir, class_name)
            if os.path.isdir(class_dir):
                for img_name in os.listdir(class_dir):
                    self.image_paths.append(os.path.join(class_dir, img_name))
                    self.labels.append(int(class_name))  # 假設資料夾名稱即為類別標籤

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        image = image.resize((image_size, image_size))  # 這裡保留即時縮放
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)

        return image, label


# 分組卷積的 im2col 實現
def group_conv2d_im2col(x, weight, bias=None, stride=1, padding=0, groups=1):
    """
    使用 im2col 方法實現分組卷積
    x: 輸入 tensor，形狀 (N, C, H, W)
    weight: 卷積核，形狀 (out_channels, in_channels_per_group, kH, kW)
    bias: 偏置項，形狀 (out_channels) 或 None
    stride: 卷積步幅，int 或 tuple
    padding: 填充大小，int 或 tuple
    groups: 分組數
    """
    N, C, H, W = x.shape
    out_channels, _, kH, kW = weight.shape

    # 保證 stride 和 padding 為 tuple 格式
    if isinstance(stride, int):
        stride = (stride, stride)
    if isinstance(padding, int):
        padding = (padding, padding)

    # 計算輸出尺寸
    H_out = (H + 2 * padding[0] - kH) // stride[0] + 1
    W_out = (W + 2 * padding[1] - kW) // stride[1] + 1

    # 每組的輸入和輸出通道數
    assert C % groups == 0, "輸入通道數必須能被 groups 整除"
    assert out_channels % groups == 0, "輸出通道數必須能被 groups 整除"
    in_channels_per_group = C // groups
    out_channels_per_group = out_channels // groups

    outputs = []
    # 按組處理
    for g in range(groups):
        # 取出第 g 組的輸入
        x_g = x[:, g * in_channels_per_group : (g + 1) * in_channels_per_group, :, :]
        # 使用 unfold (im2col) 將每個卷積窗口攤平成一列，形狀變成 (N, in_channels_per_group * kH * kW, L)
        x_unfold = torch.nn.functional.unfold(
            x_g, kernel_size=(kH, kW), dilation=1, padding=padding, stride=stride
        )
        # 取出第 g 組的卷積核，並 reshape 為 (out_channels_per_group, in_channels_per_group * kH * kW)
        weight_g = weight[
            g * out_channels_per_group : (g + 1) * out_channels_per_group
        ].reshape(out_channels_per_group, -1)
        # 矩陣相乘，計算卷積結果，結果形狀為 (N, out_channels_per_group, L)
        out_g = weight_g @ x_unfold
        if bias is not None:
            bias_g = bias[
                g * out_channels_per_group : (g + 1) * out_channels_per_group
            ].view(1, -1, 1)
            out_g = out_g + bias_g
        # 將 L 展平成空間尺寸 (H_out, W_out)
        out_g = out_g.view(N, out_channels_per_group, H_out, W_out)
        outputs.append(out_g)
    # 將各組結果在通道維度上拼接
    out = torch.cat(outputs, dim=1)
    return out


class GroupConv2d_im2col(nn.Module):
    """
    自定義卷積層，使用 im2col 實現分組卷積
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
        assert in_channels % groups == 0, "in_channels 必須能被 groups 整除"
        assert out_channels % groups == 0, "out_channels 必須能被 groups 整除"
        # 初始化 weight，使用正態分佈初始化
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


# MobileNetV2 的 Bottleneck 模塊
class Bottleneck(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expansion):
        super(Bottleneck, self).__init__()
        self.stride = stride
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.expansion = expansion
        self.use_residual = self.stride == 1 and self.in_channels == self.out_channels

        # 第一層 1×1 卷積，groups=1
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
        # 第二層 depthwise 3×3 卷積，groups = in_channels * expansion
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
        # 第三層 1×1 卷積，groups=1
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


# MobileNetV2 模型
class MobileNetV2(nn.Module):
    def __init__(self, num_classes=num_classes):
        super(MobileNetV2, self).__init__()
        # 第一層卷積 3×3，groups=1
        self.conv1 = GroupConv2d_im2col(
            3, 16, kernel_size=3, stride=2, padding=1, groups=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(16)
        self.bottlenecks = nn.Sequential(
            Bottleneck(16, 16, 1, 1),
            Bottleneck(16, 24, 2, 6),
            Bottleneck(24, 32, 1, 6),
        )
        # 第二層卷積 1×1，groups=1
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
    # 數據預處理
    transform = torchvision.transforms.Compose(
        [
            torchvision.transforms.ToTensor(),
        ]
    )

    # 加載訓練數據集（這裡僅用於初始化模型，實際不訓練）
    train_data = CustomDataset(
        root_dir=r"C:\Users\info115\Desktop\version\version3\train",
        transform=transform,
    )
    print("訓練集樣本數:", len(train_data))
    print("樣本尺寸:", train_data[0][0].shape)

    # 使用 DataLoader 按批次加載訓練數據（僅初始化）
    train_loader = data_.DataLoader(
        dataset=train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=True if torch.cuda.is_available() else False,
    )

    # 加載測試數據集
    test_data = CustomDataset(
        root_dir=r"C:\Users\info115\Desktop\version\version3\test",
        transform=transform,
    )
    print("測試集樣本數:", len(test_data))

    # 使用 DataLoader 按批次加載測試數據
    test_loader = data_.DataLoader(
        dataset=test_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True if torch.cuda.is_available() else False,
    )

    # 初始化模型、優化器和損失函數（優化器可選，因為不訓練）
    cnn = MobileNetV2(num_classes=num_classes).to(device)
    print(cnn)
    optimizer = torch.optim.Adam(cnn.parameters(), lr=LR)  # 可選，測試時可移除
    loss_func = nn.CrossEntropyLoss()

    # 檢查模型設備
    print("模型參數設備:", next(cnn.parameters()).device)

    # 跳過訓練，直接執行測試
    cnn.eval()  # 設置為評估模式
    with torch.no_grad():  # 禁用梯度計算，節省記憶體
        total_correct = 0
        total_samples = 0
        for test_step, (test_batch_x, test_batch_y) in enumerate(test_loader):
            print(f"加載測試批次 {test_step + 1}")
            test_batch_x = test_batch_x.to(device)
            test_batch_y = test_batch_y.to(device)
            test_output = cnn(test_batch_x)
            pred_y = torch.max(test_output, 1)[1].data.cpu().numpy()
            total_correct += (pred_y == test_batch_y.cpu().numpy()).sum()
            total_samples += test_batch_y.size(0)
        accuracy = total_correct / total_samples
        print(f"測試準確率: {accuracy:.2f}")

    # 監控 GPU 記憶體（可選）
    if torch.cuda.is_available():
        print(
            f"測試結束 GPU 記憶體使用量:",
            torch.cuda.memory_allocated() / 1024**2,
            "MB",
        )

    print("測試完成")
