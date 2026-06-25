import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from complexPyTorch.complexLayers import ComplexBatchNorm2d, ComplexLinear


# --------------------------- 1. 多尺度频域分解模块 ---------------------------
class MultiScaleFrequencyDecomposition(nn.Module):

    def __init__(self, channel, num_scales=3):
        super().__init__()
        self.num_scales = num_scales
        self.scale_processors = nn.ModuleList([
            nn.Sequential(
                ComplexLinear(channel, channel),
                nn.Sequential(
                    nn.Conv2d(channel, channel // 8, kernel_size=1),
                    nn.ReLU(),
                    nn.Conv2d(channel // 8, channel, kernel_size=1),
                    nn.Sigmoid()
                )
            ) for _ in range(num_scales)
        ])

    def forward(self, x):
        B, H_freq, W_freq, C = x.shape
        scale_sizes = [int(H_freq * 0.2), int(H_freq * 0.3), H_freq - int(H_freq * 0.2) - int(H_freq * 0.3)]
        processed_scales = []
        start = 0
        for i in range(self.num_scales):
            end = start + scale_sizes[i]
            band = x[:, start:end, :, :]
            start = end
            complex_linear = self.scale_processors[i][0]
            band = complex_linear(band)
            attn = self.scale_processors[i][1]
            magnitude = torch.sqrt(band.real ** 2 + band.imag ** 2 + 1e-8)
            magnitude = magnitude.permute(0, 3, 1, 2)
            band_attn = attn(magnitude).permute(0, 2, 3, 1)
            processed_scales.append(band * band_attn)
        return torch.cat(processed_scales, dim=1)


# --------------------------- 2. 空频域特征融合模块 ---------------------------
class SpatialFreqFusion(nn.Module):

    def __init__(self, channel):
        super().__init__()
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(channel * 2, channel, kernel_size=1, bias=False),
            nn.BatchNorm2d(channel),
            nn.ReLU()
        )
        self.global_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channel * 2, channel // 4, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(channel // 4, channel * 2, kernel_size=1),
            nn.Sigmoid()
        )
        self.local_attn = nn.Sequential(
            nn.Conv2d(channel * 2, channel * 2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channel * 2, channel * 2, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, spatial_feat, freq_feat):
        combined = torch.cat([spatial_feat, freq_feat], dim=1)
        global_weight = self.global_attn(combined)
        local_weight = self.local_attn(combined)
        attn_weight = global_weight * local_weight
        combined = combined * attn_weight
        fused = self.fusion_conv(combined)
        return fused


# --------------------------- 3.---------------------------
class CSBlock(nn.Module):

    def __init__(self, channel, reduction=4, groups=2):
        super().__init__()
        effective_groups = min(groups, channel // 2)
        while (channel // 2) % effective_groups != 0:
            effective_groups -= 1
        if effective_groups < 1:
            effective_groups = 1
        self.groups = effective_groups

        self.conv1_1 = nn.Conv2d(channel, channel // 2, kernel_size=1, bias=False)
        self.bn1_1 = nn.BatchNorm2d(channel // 2)
        self.conv1_2 = nn.Conv2d(channel // 2, channel // 2, kernel_size=3, padding=1, bias=False, groups=self.groups)
        self.bn1_2 = nn.BatchNorm2d(channel // 2)

        self.conv2_1 = nn.Conv2d(channel, channel // 2, kernel_size=3, padding=1, bias=False, groups=self.groups)
        self.bn2_1 = nn.BatchNorm2d(channel // 2)
        self.conv2_2 = nn.Conv2d(channel // 2, channel // 2, kernel_size=3, padding=1, bias=False, groups=self.groups)
        self.bn2_2 = nn.BatchNorm2d(channel // 2)

        self.conv_fusion = nn.Conv2d(channel // 2 * 2, channel, kernel_size=3, padding=1, bias=False)
        self.bn_fusion = nn.BatchNorm2d(channel)

        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channel, max(channel // reduction, 1), kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(channel // reduction, 1), channel, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        x1 = F.relu(self.bn1_1(self.conv1_1(x)))
        x1 = F.relu(self.bn1_2(self.conv1_2(x1)))

        x2 = F.relu(self.bn2_1(self.conv2_1(x)))
        x2 = F.relu(self.bn2_2(self.conv2_2(x2)))

        out = torch.cat([x1, x2], dim=1)
        out = F.relu(self.bn_fusion(self.conv_fusion(out)))
        attn = self.attention(out)
        return out * attn


# --------------------------- 4. 并行融合的卷积块（适合小样本） ---------------------------
class ConvBlock(nn.Module):
    def __init__(self, input_channel, output_channel):
        super().__init__()

        self.conv_3x3 = nn.Sequential(
            nn.Conv2d(input_channel, output_channel, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(output_channel),
            nn.ReLU()
        )


        self.cs_block = CSBlock(input_channel)
        self.cs_adjust = nn.Sequential(
            nn.Conv2d(input_channel, output_channel, kernel_size=1, bias=False),
            nn.BatchNorm2d(output_channel)
        )

        self.multi_scale_freq = MultiScaleFrequencyDecomposition(channel=output_channel)
        self.freq_bn = ComplexBatchNorm2d(output_channel)
        self.spatial_freq_fusion = SpatialFreqFusion(channel=output_channel)

        self.use_residual = (input_channel == output_channel)
        if self.use_residual:
            self.residual_conv = nn.Conv2d(input_channel, output_channel, kernel_size=1, bias=False)

    def forward(self, x):
        conv_feat = self.conv_3x3(x)
        cs_feat = self.cs_block(x)
        cs_feat = self.cs_adjust(cs_feat)
        spatial_feat = conv_feat + cs_feat

        B, C, H, W = spatial_feat.shape
        x_freq = spatial_feat.permute(0, 2, 3, 1)
        x_freq = torch.fft.rfft2(x_freq, dim=(1, 2), norm='ortho')
        x_freq = self.multi_scale_freq(x_freq)
        x_freq = x_freq.permute(0, 3, 1, 2)
        x_freq = self.freq_bn(x_freq)
        x_freq = x_freq.permute(0, 2, 3, 1)
        freq_feat = torch.fft.irfft2(x_freq, s=(H, W), dim=(1, 2), norm='ortho')
        freq_feat = freq_feat.permute(0, 3, 1, 2)


        out = self.spatial_freq_fusion(spatial_feat, freq_feat)

        if self.use_residual:
            x_residual = self.residual_conv(x)
            out = out + x_residual

        return out


# --------------------------- 5. 完整BackBone网络（适合小样本） ---------------------------
class BackBone(nn.Module):
    def __init__(self, num_channel=64):
        super().__init__()
        self.layers = nn.Sequential(
            ConvBlock(3, num_channel),
            nn.MaxPool2d(2),
            ConvBlock(num_channel, num_channel),
            nn.MaxPool2d(2),
            ConvBlock(num_channel, num_channel),
            nn.MaxPool2d(2),
            ConvBlock(num_channel, num_channel),
            nn.MaxPool2d(2)
        )

    def forward(self, x):
        return self.layers(x)
