import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image
from torch.cuda.amp import GradScaler, autocast  # 混合精度訓練
from torch.utils import data as data_

# 超參數
EPOCH = 10
BATCH_SIZE = 48  # 根據 GPU 內存調整
LR = 0.001
num_classes = 16
image_size = 128

# 設備設置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("使用設備：", device)
print("CUDA 是否可用:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU 設備名稱:", torch.cuda.get_device_name(0))
    print("初始 GPU 內存使用量:", torch.cuda.memory_allocated() / 1024**2, "MB")


# 自定义数据集类（包含错误处理和进度监控）
class CustomDataset(data_.Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths = []
        self.labels = []
        total_files = 0

        # 遍历所有子目录
        for class_name in sorted(os.listdir(root_dir)):
            class_dir = os.path.join(root_dir, class_name)
            if os.path.isdir(class_dir):
                for img_name in os.listdir(class_dir):
                    self.image_paths.append(os.path.join(class_dir, img_name))
                    self.labels.append(int(class_name))
                    total_files += 1
                    if total_files % 10000 == 0:  # 每 10,000 张打印进度
                        print(f"已加载 {total_files} 张图像...")
        print(f"总共加载 {total_files} 张图像")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        try:
            image = Image.open(img_path).convert("RGB")
            image = image.resize((image_size, image_size))
        except (OSError, IOError) as e:
            print(f"警告: 图像 {img_path} 损坏，跳过，错误: {e}")
            return self.__getitem__((idx + 1) % len(self.image_paths))  # 跳过损坏的图像
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)

        return image, label


# 分组卷积的 im2col 实现
def group_conv2d_im2col(x, weight, bias=None, stride=1, padding=0, groups=1):
    N, C, H, W = x.shape
    out_channels, _, kH, kW = weight.shape

    if isinstance(stride, int):
        stride = (stride, stride)
    if isinstance(padding, int):
        padding = (padding, padding)

    H_out = (H + 2 * padding[0] - kH) // stride[0] + 1
    W_out = (W + 2 * padding[1] - kW) // stride[1] + 1

    assert C % groups == 0, "輸入通道數必須能被 groups 整除"
    assert out_channels % groups == 0, "輸出通道數必須能被 groups 整除"
    in_channels_per_group = C // groups
    out_channels_per_group = out_channels // groups

    outputs = []
    for g in range(groups):
        x_g = x[:, g * in_channels_per_group : (g + 1) * in_channels_per_group, :, :]
        x_unfold = torch.nn.functional.unfold(
            x_g, kernel_size=(kH, kW), dilation=1, padding=padding, stride=stride
        )
        weight_g = weight[
            g * out_channels_per_group : (g + 1) * out_channels_per_group
        ].reshape(out_channels_per_group, -1)
        out_g = weight_g @ x_unfold
        if bias is not None:
            bias_g = bias[
                g * out_channels_per_group : (g + 1) * out_channels_per_group
            ].view(1, -1, 1)
            out_g = out_g + bias_g
        out_g = out_g.view(N, out_channels_per_group, H_out, W_out)
        outputs.append(out_g)
    out = torch.cat(outputs, dim=1)
    return out


class GroupConv2d_im2col(nn.Module):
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


class Bottleneck(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expansion):
        super(Bottleneck, self).__init__()
        self.stride = stride
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.expansion = expansion
        self.use_residual = self.stride == 1 and self.in_channels == self.out_channels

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
        self.conv1 = GroupConv2d_im2col(
            3, 16, kernel_size=3, stride=2, padding=1, groups=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(16)
        self.bottlenecks = nn.Sequential(
            Bottleneck(16, 16, 1, 1),
            Bottleneck(16, 24, 2, 6),
            Bottleneck(24, 32, 1, 6),
        )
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

    # 加載訓練數據集
    start_time = time.time()
    train_data = CustomDataset(
        root_dir=r"C:\Users\info115\Desktop\version\version3\train",
        transform=transform,
    )
    print(f"訓練數據集加載耗時: {time.time() - start_time:.2f} 秒")

    print("訓練集樣本數:", len(train_data))
    print("樣本尺寸:", train_data[0][0].shape)

    # 創建 DataLoader
    train_loader = data_.DataLoader(
        dataset=train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=16,  # 增加並行加載
        pin_memory=True if torch.cuda.is_available() else False,
        drop_last=True,
    )

    # 加載測試數據集
    start_time = time.time()
    test_data = CustomDataset(
        root_dir=r"C:\Users\info115\Desktop\version\version3\test",
        transform=transform,
    )
    print(f"測試數據集加載耗時: {time.time() - start_time:.2f} 秒")

    test_loader = data_.DataLoader(
        dataset=test_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=16,  # 增加並行加載
        pin_memory=True if torch.cuda.is_available() else False,
        drop_last=True,
    )

    # 初始化模型、優化器和損失函數
    cnn = MobileNetV2(num_classes=num_classes).to(device)
    print(cnn)
    optimizer = torch.optim.Adam(cnn.parameters(), lr=LR)
    loss_func = nn.CrossEntropyLoss()

    # 混合精度訓練（可選）
    scaler = GradScaler() if torch.cuda.is_available() else None
    use_amp = torch.cuda.is_available()  # 是否使用混合精度

    best_accuracy = 0.0
    # 訓練循環
    for epoch in range(EPOCH):
        cnn.train()
        total_loss = 0.0
        for step, (batch_x, batch_y) in enumerate(train_loader):
            print(f"加載訓練批次 {step + 1}")
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            # 混合精度訓練
            if use_amp:
                with autocast():
                    output = cnn(batch_x)
                    loss = loss_func(output, batch_y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            else:
                output = cnn(batch_x)
                loss = loss_func(output, batch_y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item()

            if step % 50 == 0 and step > 0:
                print(
                    f"Epoch: {epoch + 1} | Step: {step + 1} | Train loss: {total_loss / (step + 1):.4f}"
                )

        # 每個 epoch 評估一次
        cnn.eval()
        with torch.no_grad():
            total_correct = 0
            total_samples = 0
            for test_step, (test_batch_x, test_batch_y) in enumerate(test_loader):
                print(f"加載測試批次 {test_step + 1}")
                test_batch_x = test_batch_x.to(device)
                test_batch_y = test_batch_y.to(device)
                if use_amp:
                    with autocast():
                        test_output = cnn(test_batch_x)
                else:
                    test_output = cnn(test_batch_x)
                pred_y = torch.max(test_output, 1)[1].data.cpu().numpy()
                total_correct += (pred_y == test_batch_y.cpu().numpy()).sum()
                total_samples += test_batch_y.size(0)
            accuracy = total_correct / total_samples
            print(f"Epoch: {epoch + 1} | Test accuracy: {accuracy:.2f}")
            if accuracy > best_accuracy:
                torch.save(
                    cnn.state_dict(),
                    "C:/Users/info115/Desktop/MobileNetV2/weight_best.pth",
                )
                best_accuracy = accuracy
        cnn.train()

    # 保存模型
    torch.save(cnn.state_dict(), "C:/Users/info115/Desktop/MobileNetV2/weight_last.pth")
    print("模型已保存")
