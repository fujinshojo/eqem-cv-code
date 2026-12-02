import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    """
    基础卷积块: Conv2d -> LeakyReLU -> BatchNorm
    论文 Supplement Note 1.B.b 描述结构
    """
    def __init__(self, in_channels, out_channels):
        super(ConvBlock, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.01, inplace=True), # 论文指定 LeakyReLU
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        return self.conv(x)

class DownSampleBlock(nn.Module):
    """
    下采样: 2个卷积块 + MaxPool
    """
    def __init__(self, in_channels, out_channels):
        super(DownSampleBlock, self).__init__()
        self.convs = nn.Sequential(
            ConvBlock(in_channels, out_channels),
            ConvBlock(out_channels, out_channels)
        )
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        features = self.convs(x)
        pooled = self.pool(features)
        return features, pooled

class UpSampleBlock(nn.Module):
    """
    上采样: Bilinear Upsample -> Concat -> 2个卷积块
    """
    def __init__(self, in_channels, skip_channels, out_channels):
        super(UpSampleBlock, self).__init__()
        # 论文指定 Bilinear interpolation
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        # 输入通道 = 上一层输出 + Skip Connection
        self.convs = nn.Sequential(
            ConvBlock(in_channels + skip_channels, out_channels),
            ConvBlock(out_channels, out_channels)
        )

    def forward(self, x, skip_x):
        x = self.upsample(x)
        # 在通道维度(dim=1)拼接
        x = torch.cat([x, skip_x], dim=1)
        return self.convs(x)

class DAEM_UNet(nn.Module):
    def __init__(self, num_noise_channels=5):
        super(DAEM_UNet, self).__init__()
        
        # 输入总通道 = 5个噪声图 + 1个时间嵌入图
        input_channels = num_noise_channels + 1 
        
        # --- Encoder ---
        # Level 1: 6 -> 64
        self.down1 = DownSampleBlock(input_channels, 64)
        # Level 2: 64 -> 128
        self.down2 = DownSampleBlock(64, 128)
        # Level 3: 128 -> 256
        self.down3 = DownSampleBlock(128, 256)
        
        # --- Bottleneck ---
        # 256 -> 512
        self.bottleneck = nn.Sequential(
            ConvBlock(256, 512),
            ConvBlock(512, 512)
        )
        
        # --- Decoder ---
        # Up 1: In(512) + Skip(256) -> Out(256)
        self.up1 = UpSampleBlock(in_channels=512, skip_channels=256, out_channels=256)
        # Up 2: In(256) + Skip(128) -> Out(128)
        self.up2 = UpSampleBlock(in_channels=256, skip_channels=128, out_channels=128)
        # Up 3: In(128) + Skip(64) -> Out(64)
        self.up3 = UpSampleBlock(in_channels=128, skip_channels=64, out_channels=64)
        
        # --- Output ---
        # 64 -> 1, Tanh activation
        self.final_conv = nn.Conv2d(64, 1, kernel_size=1)
        self.final_act = nn.Tanh()

    def forward(self, noisy_stack, evolution_time):
        """
        Args:
            noisy_stack: (Batch, 5, 48, 48) - 堆叠的噪声Wigner图
            evolution_time: (Batch, 1) - 演化时间 g
        """
        B, _, H, W = noisy_stack.shape
        
        # 1. Time Embedding: 将标量时间扩展为全图 (B, 1, 48, 48)
        time_map = evolution_time.view(B, 1, 1, 1).expand(B, 1, H, W)
        
        # 2. 拼接输入 (B, 6, 48, 48)
        x = torch.cat([noisy_stack, time_map], dim=1)
        
        # 3. Encoder
        s1, p1 = self.down1(x)  # s1:64, p1:64
        s2, p2 = self.down2(p1) # s2:128, p2:128
        s3, p3 = self.down3(p2) # s3:256, p3:256
        
        # 4. Bottleneck
        b = self.bottleneck(p3) # 512
        
        # 5. Decoder
        d1 = self.up1(b, s3)    # 256
        d2 = self.up2(d1, s2)   # 128
        d3 = self.up3(d2, s1)   # 64
        
        # 6. Output
        out = self.final_conv(d3)
        #out = self.final_act(out)
        
        return out

if __name__ == "__main__":
    # 简单的维度测试
    model = DAEM_UNet()
    dummy_stack = torch.randn(8, 5, 48, 48)
    dummy_time = torch.rand(8, 1)
    out = model(dummy_stack, dummy_time)
    print(f"Output Shape: {out.shape}") # Expect: (8, 1, 48, 48)