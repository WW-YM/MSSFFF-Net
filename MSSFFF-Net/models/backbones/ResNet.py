import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Bernoulli
from complexPyTorch.complexLayers import ComplexLinear


# --------------------------- 修复复数批归一化层 ---------------------------
class FixedComplexBatchNorm2d(nn.Module):

    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super(FixedComplexBatchNorm2d, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum

        self.register_buffer('running_mean', torch.zeros(num_features))
        self.register_buffer('running_var', torch.ones(num_features))
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.reset_parameters()
        print(f"FixedComplexBatchNorm2d初始化 - 输入通道: {num_features}, running_mean尺寸: {self.running_mean.shape}")

    def reset_parameters(self):
        nn.init.ones_(self.weight)
        nn.init.zeros_(self.bias)
        nn.init.zeros_(self.running_mean)
        nn.init.ones_(self.running_var)

    def forward(self, input):
        # input shape: [B, C, H, W] 复数张量
        assert input.dtype in (torch.complex64, torch.complex128), "输入必须是复数张量"

        # 计算实部和虚部的联合均值和方差
        mean = torch.mean(input.real, dim=(0, 2, 3)) * 0.5 + torch.mean(input.imag, dim=(0, 2, 3)) * 0.5
        var = torch.var(input.real, dim=(0, 2, 3), unbiased=False) * 0.5 + torch.var(input.imag, dim=(0, 2, 3),
                                                                                     unbiased=False) * 0.5

        # 更新移动平均
        if self.training and self.momentum is not None:
            exponential_average_factor = self.momentum
            self.running_mean = exponential_average_factor * mean + (1 - exponential_average_factor) * self.running_mean
            self.running_var = exponential_average_factor * var + (1 - exponential_average_factor) * self.running_var
        else:
            mean = self.running_mean
            var = self.running_var

        # 归一化
        input_normalized = (input - mean.view(1, -1, 1, 1)) / torch.sqrt(var.view(1, -1, 1, 1) + self.eps)
        output = self.weight.view(1, -1, 1, 1) * input_normalized + self.bias.view(1, -1, 1, 1)
        return output


# --------------------------- 1. 基础组件 ---------------------------
def conv3x3(in_planes, out_planes, stride=1):
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=False)


class DropBlock(nn.Module):
    def __init__(self, block_size):
        super(DropBlock, self).__init__()
        self.block_size = block_size

    def forward(self, x, gamma):
        if self.training:
            batch_size, channels, height, width = x.shape

            bernoulli = Bernoulli(gamma)
            mask = bernoulli.sample(
                (batch_size, channels, height - (self.block_size - 1), width - (self.block_size - 1))).cuda()
            block_mask = self._compute_block_mask(mask)
            countM = block_mask.numel()
            count_ones = block_mask.sum()

            return block_mask * x * (countM / count_ones)
        else:
            return x

    def _compute_block_mask(self, mask):
        left_padding = int((self.block_size - 1) / 2)
        right_padding = int(self.block_size / 2)

        batch_size, channels, height, width = mask.shape
        non_zero_idxs = mask.nonzero()
        nr_blocks = non_zero_idxs.shape[0]

        offsets = torch.stack(
            [
                torch.arange(self.block_size).view(-1, 1).expand(self.block_size, self.block_size).reshape(-1),
                torch.arange(self.block_size).repeat(self.block_size),
            ]
        ).t().cuda()
        offsets = torch.cat((torch.zeros(self.block_size ** 2, 2).cuda().long(), offsets.long()), 1)

        if nr_blocks > 0:
            non_zero_idxs = non_zero_idxs.repeat(self.block_size ** 2, 1)
            offsets = offsets.repeat(nr_blocks, 1).view(-1, 4)
            offsets = offsets.long()

            block_idxs = non_zero_idxs + offsets
            padded_mask = F.pad(mask, (left_padding, right_padding, left_padding, right_padding))
            padded_mask[block_idxs[:, 0], block_idxs[:, 1], block_idxs[:, 2], block_idxs[:, 3]] = 1.
        else:
            padded_mask = F.pad(mask, (left_padding, right_padding, left_padding, right_padding))

        block_mask = 1 - padded_mask
        return block_mask


# --------------------------- 2. 频域处理与融合模块 ---------------------------
class MultiScaleFrequencyDecomposition(nn.Module):
    """多尺度频域分解模块"""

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
        print(f"MultiScaleFrequencyDecomposition初始化 - 输入通道: {channel}")

    def forward(self, x):
        B, H_freq, W_freq, C = x.shape
        scale_sizes = [int(H_freq * 0.2), int(H_freq * 0.3), H_freq - int(H_freq * 0.2) - int(H_freq * 0.3)]
        processed_scales = []
        start = 0
        for i in range(self.num_scales):
            end = start + scale_sizes[i]
            band = x[:, start:end, :, :]
            start = end

            # 复数线性变换
            complex_linear = self.scale_processors[i][0]
            band = complex_linear(band)

            # 注意力计算
            attn = self.scale_processors[i][1]
            magnitude = torch.sqrt(band.real ** 2 + band.imag ** 2 + 1e-8)
            magnitude = magnitude.permute(0, 3, 1, 2)  # [B, C, H_band, W_band]
            band_attn = attn(magnitude).permute(0, 2, 3, 1)  # [B, H_band, W_band, C]
            processed_scales.append(band * band_attn)

        result = torch.cat(processed_scales, dim=1)
        return result


class SpatialFreqFusion(nn.Module):
    """空间-频域特征融合模块"""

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
        print(f"SpatialFreqFusion初始化 - 输入通道: {channel}")

    def forward(self, spatial_feat, freq_feat):
        combined = torch.cat([spatial_feat, freq_feat], dim=1)
        global_weight = self.global_attn(combined)
        local_weight = self.local_attn(combined)
        attn_weight = global_weight * local_weight
        combined = combined * attn_weight
        fused = self.fusion_conv(combined)
        return fused


# --------------------------- 3. C--------------------------
class CSBlock(nn.Module):
    """Compact Split-Attention模块"""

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
        result = out * attn
        return result


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, drop_rate=0.0, drop_block=False,
                 block_size=1, max_pool=True):
        super(BasicBlock, self).__init__()
        print(f"\nBasicBlock初始化 - inplanes: {inplanes}, planes: {planes}, stride: {stride}")
        self.conv1 = conv3x3(inplanes, planes)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.LeakyReLU(0.1)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = conv3x3(planes, planes)
        self.bn3 = nn.BatchNorm2d(planes)
        self.maxpool = nn.MaxPool2d(stride)
        self.downsample = downsample
        self.stride = stride


        self.cs_block = CSBlock(planes)
        self.cs_adjust = nn.Sequential(
            nn.Conv2d(planes, planes, kernel_size=1, bias=False),
            nn.BatchNorm2d(planes)
        )

        self.multi_scale_freq = MultiScaleFrequencyDecomposition(channel=planes)
        self.freq_bn = FixedComplexBatchNorm2d(planes)  # 关键修改：使用修复的版本
        self.spatial_freq_fusion = SpatialFreqFusion(channel=planes)

        # DropBlock相关
        self.drop_rate = drop_rate
        self.num_batches_tracked = 0
        self.drop_block = drop_block
        self.block_size = block_size
        self.DropBlock = DropBlock(block_size=self.block_size)
        self.max_pool = max_pool

    def forward(self, x):
        self.num_batches_tracked += 1
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        spatial_feat = self.relu(out)

        cs_feat = self.cs_block(spatial_feat)
        cs_feat = self.cs_adjust(cs_feat)
        spatial_feat = spatial_feat + cs_feat

        # 频域处理
        B, C, H, W = spatial_feat.shape

        # 实数输入进行傅里叶变换
        x_freq = spatial_feat.permute(0, 2, 3, 1)  # [B, H, W, C] - 实数
        x_freq = torch.fft.rfft2(x_freq, dim=(1, 2), norm='ortho')  # 转为复数

        # 多尺度频域分解
        x_freq = self.multi_scale_freq(x_freq)

        # 调整维度用于复数BN
        x_freq = x_freq.permute(0, 3, 1, 2)  # [B, C, H_freq, W_freq] - 复数

        # 复数BN处理
        x_freq_bn = self.freq_bn(x_freq)

        # 逆傅里叶变换（返回实数）
        x_freq = x_freq_bn.permute(0, 2, 3, 1)  # [B, H_freq, W_freq, C]
        freq_feat = torch.fft.irfft2(x_freq, s=(H, W), dim=(1, 2), norm='ortho')  # 实数输出
        freq_feat = freq_feat.permute(0, 3, 1, 2)  # [B, C, H, W]

        # 空频融合
        out = self.spatial_freq_fusion(spatial_feat, freq_feat)

        # 下采样
        if self.max_pool:
            out = self.maxpool(out)

        # DropBlock
        if self.drop_rate > 0:
            if self.drop_block:
                feat_size = out.size()[2]
                keep_rate = max(1.0 - self.drop_rate / (20 * 2000) * (self.num_batches_tracked), 1.0 - self.drop_rate)
                gamma = (1 - keep_rate) / self.block_size ** 2 * feat_size ** 2 / (feat_size - self.block_size + 1) ** 2
                out = self.DropBlock(out, gamma=gamma)
            else:
                out = F.dropout(out, p=self.drop_rate, training=self.training, inplace=True)

        return out


# --------------------------- 4. 完整网络定义 ---------------------------
class ResNet(nn.Module):
    """保持原始类名，融合了新模块的ResNet"""

    def __init__(self, block, n_blocks, drop_rate=0.0, dropblock_size=5, max_pool=True):
        super(ResNet, self).__init__()
        print(f"\nResNet初始化 - 块配置: {n_blocks}, drop_rate: {drop_rate}")

        self.inplanes = 3
        self.layer1 = self._make_layer(block, n_blocks[0], 64,
                                       stride=2, drop_rate=drop_rate)
        self.layer2 = self._make_layer(block, n_blocks[1], 160,
                                       stride=2, drop_rate=drop_rate)
        self.layer3 = self._make_layer(block, n_blocks[2], 320,
                                       stride=2, drop_rate=drop_rate, drop_block=True, block_size=dropblock_size)
        self.layer4 = self._make_layer(block, n_blocks[3], 640,
                                       stride=2, drop_rate=drop_rate, drop_block=True, block_size=dropblock_size,
                                       max_pool=max_pool)

        self.drop_rate = drop_rate

        # 权重初始化
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, n_block, planes, stride=1, drop_rate=0.0, drop_block=False, block_size=1,
                    max_pool=True):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        if n_block == 1:
            layer = block(self.inplanes, planes, stride, downsample, drop_rate, drop_block, block_size,
                          max_pool=max_pool)
        else:
            layer = block(self.inplanes, planes, stride, downsample, drop_rate)
        layers.append(layer)
        self.inplanes = planes * block.expansion

        for i in range(1, n_block):
            if i == n_block - 1:
                layer = block(self.inplanes, planes, drop_rate=drop_rate, drop_block=drop_block,
                              block_size=block_size)
            else:
                layer = block(self.inplanes, planes, drop_rate=drop_rate)
            layers.append(layer)

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x


def resnet12(drop_rate=0.0, max_pool=True, **kwargs):
    model = ResNet(BasicBlock, [1, 1, 1, 1], drop_rate=drop_rate, max_pool=max_pool, **kwargs)
    return model
