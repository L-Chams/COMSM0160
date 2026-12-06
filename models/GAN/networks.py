import torch
import torch.nn as nn
import numpy as np


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, padding_mode="zeros"):
        super(ResidualBlock, self).__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1, padding_mode=padding_mode),
            nn.BatchNorm2d(in_channels),
            nn.PReLU(),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1, padding_mode=padding_mode),
            nn.BatchNorm2d(in_channels),
        )

    def forward(self, x):
        residual = x
        out = self.block(x)
        out += residual
        return out


class UpsampleBlock(nn.Module):
    def __init__(self, in_channels, upsampling_factor, padding_mode="zeros"):
        super(UpsampleBlock, self).__init__()
        self.upsamplingBlock = nn.Sequential(
            nn.Conv2d(
                in_channels,
                in_channels * upsampling_factor**2,
                kernel_size=3,
                stride=1,
                padding=1,
                padding_mode=padding_mode,
            ),
            nn.PixelShuffle(upscale_factor=upsampling_factor),
            nn.PReLU(),
        )

    def forward(self, x):
        out = self.upsamplingBlock(x)
        return out


"""
### Step 2 -  Create the models
"""


# takes a low resolution image and generates a high resolution image
# Built from https://arxiv.org/pdf/1609.04802 diagram
class Generator(nn.Module):
    def __init__(self, upsampling_factor=8, padding_mode="zeros"):
        super(Generator, self).__init__()
        self.upsampling_factor = upsampling_factor

        # conv layer
        self.conv1 = nn.Conv2d(3, 64, kernel_size=9, stride=1, padding=4, padding_mode=padding_mode)
        # PReLU
        self.prelu1 = nn.PReLU()


        # module list of residual blocks
        self.residual_blocks = nn.ModuleList([ResidualBlock(64, padding_mode=padding_mode) for _ in range(16)])

        # conv
        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, padding_mode=padding_mode)
        # batch norm
        self.bn2 = nn.BatchNorm2d(64)

        # upsampling block (2 for x4, 3 for x8, 4 for x16 so can take log2)
        num_upsample_blocks = int(np.log2(self.upsampling_factor))
        self.upsample_blocks = nn.ModuleList(
            [UpsampleBlock(64, upsampling_factor=2, padding_mode=padding_mode) for _ in range(num_upsample_blocks)]
        )

        # conv
        self.conv3 = nn.Conv2d(64, 3, kernel_size=9, stride=1, padding=4, padding_mode=padding_mode)

    def forward(self, x):
        x = self.conv1(x)
        x = self.prelu1(x)
        residual = x

        for residual_block in self.residual_blocks:
            x = residual_block(x)

        x = self.bn2(self.conv2(x) + residual)

        for upsample_block in self.upsample_blocks:
            x = upsample_block(x)
        x = self.conv3(x)

        return x


"""
### Step 3 - The Discriminator
"""


# built from https://arxiv.org/pdf/1609.04802 diagram
# takes a high resolution image and classifies it as real or fake
class Discriminator(nn.Module):
    def __init__(self, leaky_slope=0.01):
        super(Discriminator, self).__init__()

        # conv
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1)

        # leaky relu
        self.leaky_relu1 = nn.LeakyReLU(0.2)
        # residual blocks
        self.block1 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(leaky_slope),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(leaky_slope),
        )

        self.block3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(leaky_slope),
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(leaky_slope),
        )

        self.block5 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(leaky_slope),
        )
        self.block6 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(leaky_slope),
        )
        self.block7 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(leaky_slope),
        )

        # dense 1024
        self.fc1 = nn.Linear(512 * 16 * 16, 1024)
        # leaky relu
        self.leaky_relu2 = nn.LeakyReLU(0.2)
        # dense 1
        self.fc2 = nn.Linear(1024, 1)
        # sigmoid
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.conv1(x)
        x = self.leaky_relu1(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.block6(x)
        x = self.block7(x)
        x = torch.flatten(x, 1)  # Flatten the tensor for the fully connected layer
        x = self.fc1(x)
        x = self.leaky_relu2(x)
        x = self.fc2(x)
        x = self.sigmoid(x)
        return x
