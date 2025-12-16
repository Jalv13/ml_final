# ProGAN - Progressive Growing GAN
# Starts at 4x4, doubles resolution each stage up to 1024x1024
# Uses equalized learning rate, pixelwise norm, minibatch stddev, smooth fade-in

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# Conv2d with equalized learning rate
# Scales weights at runtime instead of careful initialization
class EqualizedConv2d(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        nn.init.normal_(self.conv.weight, 0, 1)
        nn.init.zeros_(self.conv.bias)
        # He constant
        fan_in = in_channels * kernel_size * kernel_size
        self.scale = np.sqrt(2.0 / fan_in)

    def forward(self, x):
        return self.conv(x * self.scale)


# Linear layer with equalized learning rate
class EqualizedLinear(nn.Module):

    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        nn.init.normal_(self.linear.weight, 0, 1)
        nn.init.zeros_(self.linear.bias)
        self.scale = np.sqrt(2.0 / in_features)

    def forward(self, x):
        return self.linear(x * self.scale)


# Normalizes each pixel's feature vector to unit length
# Prevents signal explosion, used in generator only
class PixelwiseNorm(nn.Module):

    def forward(self, x):
        return x / torch.sqrt(torch.mean(x**2, dim=1, keepdim=True) + 1e-8)


# Adds batch diversity info as a feature channel
# Helps D detect mode collapse
class MinibatchStdDev(nn.Module):

    def forward(self, x):
        batch_size, _, h, w = x.shape
        std = torch.std(x, dim=0, keepdim=True)
        std_mean = torch.mean(std)
        std_channel = std_mean.expand(batch_size, 1, h, w)
        return torch.cat([x, std_channel], dim=1)


# Generator's first block: latent -> 4x4 features
class GenInitialBlock(nn.Module):

    def __init__(self, latent_dim, out_channels):
        super().__init__()
        self.latent_dim = latent_dim
        self.fc = EqualizedLinear(latent_dim, out_channels * 4 * 4)
        self.conv = EqualizedConv2d(out_channels, out_channels, 3, padding=1)
        self.pn = PixelwiseNorm()
        self.out_channels = out_channels

    def forward(self, z):
        x = self.fc(z)
        x = x.view(-1, self.out_channels, 4, 4)
        x = F.leaky_relu(x, 0.2)
        x = self.pn(x)
        x = self.conv(x)
        x = F.leaky_relu(x, 0.2)
        x = self.pn(x)
        return x


# Generator block: upsample 2x + two convs
class GenBlock(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = EqualizedConv2d(in_channels, out_channels, 3, padding=1)
        self.conv2 = EqualizedConv2d(out_channels, out_channels, 3, padding=1)
        self.pn = PixelwiseNorm()

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        x = self.conv1(x)
        x = F.leaky_relu(x, 0.2)
        x = self.pn(x)
        x = self.conv2(x)
        x = F.leaky_relu(x, 0.2)
        x = self.pn(x)
        return x


# Discriminator's final block: 4x4 features -> real/fake score
class DiscFinalBlock(nn.Module):

    def __init__(self, in_channels):
        super().__init__()
        self.minibatch_std = MinibatchStdDev()
        self.conv1 = EqualizedConv2d(in_channels + 1, in_channels, 3, padding=1)
        self.conv2 = EqualizedConv2d(in_channels, in_channels, 4, padding=0)
        self.fc = EqualizedLinear(in_channels, 1)

    def forward(self, x):
        x = self.minibatch_std(x)
        x = self.conv1(x)
        x = F.leaky_relu(x, 0.2)
        x = self.conv2(x)
        x = F.leaky_relu(x, 0.2)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


# Discriminator block: two convs + downsample 2x
class DiscBlock(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = EqualizedConv2d(in_channels, in_channels, 3, padding=1)
        self.conv2 = EqualizedConv2d(in_channels, out_channels, 3, padding=1)

    def forward(self, x):
        x = self.conv1(x)
        x = F.leaky_relu(x, 0.2)
        x = self.conv2(x)
        x = F.leaky_relu(x, 0.2)
        x = F.avg_pool2d(x, 2)
        return x


# Convert features to RGB
class ToRGB(nn.Module):

    def __init__(self, in_channels):
        super().__init__()
        self.conv = EqualizedConv2d(in_channels, 3, 1)

    def forward(self, x):
        return self.conv(x)


# Convert RGB to features
class FromRGB(nn.Module):

    def __init__(self, out_channels):
        super().__init__()
        self.conv = EqualizedConv2d(3, out_channels, 1)

    def forward(self, x):
        return F.leaky_relu(self.conv(x), 0.2)


# Progressive Generator
# depth controls resolution (0=4x4, 1=8x8, etc), alpha controls fade-in
class Generator(nn.Module):

    def __init__(self, latent_dim=512, max_depth=9):
        super().__init__()
        self.latent_dim = latent_dim
        self.max_depth = max_depth

        # more channels at lower resolutions
        self.channels = {
            0: 512,  # 4x4
            1: 512,  # 8x8
            2: 512,  # 16x16
            3: 512,  # 32x32
            4: 256,  # 64x64
            5: 128,  # 128x128
            6: 64,  # 256x256
            7: 32,  # 512x512
            8: 16,  # 1024x1024
        }

        self.initial = GenInitialBlock(latent_dim, self.channels[0])

        self.blocks = nn.ModuleList()
        self.to_rgbs = nn.ModuleList()

        self.to_rgbs.append(ToRGB(self.channels[0]))

        for i in range(1, max_depth):
            in_ch = self.channels[i - 1]
            out_ch = self.channels[i]
            self.blocks.append(GenBlock(in_ch, out_ch))
            self.to_rgbs.append(ToRGB(out_ch))

    def forward(self, z, depth, alpha=1.0):
        x = self.initial(z)

        if depth == 0:
            return self.to_rgbs[0](x)

        # process through blocks
        for i in range(depth - 1):
            x = self.blocks[i](x)

        # fade-in blending
        if alpha < 1.0:
            upsampled = F.interpolate(x, scale_factor=2, mode="nearest")
            old_rgb = self.to_rgbs[depth - 1](upsampled)

            x = self.blocks[depth - 1](x)
            new_rgb = self.to_rgbs[depth](x)

            return (1 - alpha) * old_rgb + alpha * new_rgb
        else:
            x = self.blocks[depth - 1](x)
            return self.to_rgbs[depth](x)


# Progressive Discriminator
# Mirror of generator, processes from current resolution down to 4x4
class Discriminator(nn.Module):

    def __init__(self, max_depth=9):
        super().__init__()
        self.max_depth = max_depth

        self.channels = {
            0: 512,  # 4x4
            1: 512,  # 8x8
            2: 512,  # 16x16
            3: 512,  # 32x32
            4: 256,  # 64x64
            5: 128,  # 128x128
            6: 64,  # 256x256
            7: 32,  # 512x512
            8: 16,  # 1024x1024
        }

        self.final = DiscFinalBlock(self.channels[0])

        self.blocks = nn.ModuleList()
        self.from_rgbs = nn.ModuleList()

        self.from_rgbs.append(FromRGB(self.channels[0]))

        for i in range(1, max_depth):
            in_ch = self.channels[i]
            out_ch = self.channels[i - 1]
            self.blocks.append(DiscBlock(in_ch, out_ch))
            self.from_rgbs.append(FromRGB(in_ch))

    def forward(self, img, depth, alpha=1.0):
        if depth == 0:
            x = self.from_rgbs[0](img)
            return self.final(x)

        # fade-in blending
        if alpha < 1.0:
            downsampled = F.avg_pool2d(img, 2)
            old_features = self.from_rgbs[depth - 1](downsampled)

            new_features = self.from_rgbs[depth](img)
            new_features = self.blocks[depth - 1](new_features)

            x = (1 - alpha) * old_features + alpha * new_features
        else:
            x = self.from_rgbs[depth](img)
            x = self.blocks[depth - 1](x)

        # process remaining blocks
        for i in range(depth - 2, -1, -1):
            x = self.blocks[i](x)

        return self.final(x)


def get_resolution(depth):
    return 4 * (2**depth)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # test the model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    latent_dim = 512
    G = Generator(latent_dim=latent_dim, max_depth=7).to(device)
    D = Discriminator(max_depth=7).to(device)

    print(f"Generator parameters: {count_parameters(G):,}")
    print(f"Discriminator parameters: {count_parameters(D):,}")

    for depth in range(7):
        res = get_resolution(depth)
        z = torch.randn(4, latent_dim, device=device)
        fake = G(z, depth, alpha=0.5)
        score = D(fake, depth, alpha=0.5)
        print(
            f"Depth {depth} ({res}x{res}): G output {fake.shape}, D output {score.shape}"
        )
