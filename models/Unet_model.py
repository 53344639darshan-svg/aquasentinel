
import torch
import torch.nn as nn


# ==========================================
# AQUASENTINEL LIGHTWEIGHT U-NET
# ==========================================

class DoubleConv(nn.Module):
    """Two convolution layers with batch normalization and ReLU."""

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):

    def __init__(self, in_channels=3, num_classes=4, base_channels=16):

        super().__init__()

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.base_channels = base_channels

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8
        c5 = base_channels * 16

        # Encoder
        self.encoder1 = DoubleConv(in_channels, c1)
        self.encoder2 = DoubleConv(c1, c2)
        self.encoder3 = DoubleConv(c2, c3)
        self.encoder4 = DoubleConv(c3, c4)

        self.pool = nn.MaxPool2d(kernel_size=2)

        # Bottleneck
        self.bottleneck = DoubleConv(c4, c5)

        # Decoder
        self.upconv4 = nn.ConvTranspose2d(
            c5, c4, kernel_size=2, stride=2
        )
        self.decoder4 = DoubleConv(c5, c4)

        self.upconv3 = nn.ConvTranspose2d(
            c4, c3, kernel_size=2, stride=2
        )
        self.decoder3 = DoubleConv(c4, c3)

        self.upconv2 = nn.ConvTranspose2d(
            c3, c2, kernel_size=2, stride=2
        )
        self.decoder2 = DoubleConv(c3, c2)

        self.upconv1 = nn.ConvTranspose2d(
            c2, c1, kernel_size=2, stride=2
        )
        self.decoder1 = DoubleConv(c2, c1)

        # Four output classes
        self.output_layer = nn.Conv2d(
            c1, num_classes, kernel_size=1
        )

    def forward(self, x):

        # Encoder path
        e1 = self.encoder1(x)

        e2 = self.encoder2(
            self.pool(e1)
        )

        e3 = self.encoder3(
            self.pool(e2)
        )

        e4 = self.encoder4(
            self.pool(e3)
        )

        # Bottleneck
        b = self.bottleneck(
            self.pool(e4)
        )

        # Decoder path with skip connections
        d4 = self.upconv4(b)
        d4 = torch.cat([d4, e4], dim=1)
        d4 = self.decoder4(d4)

        d3 = self.upconv3(d4)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.decoder3(d3)

        d2 = self.upconv2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.decoder2(d2)

        d1 = self.upconv1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.decoder1(d1)

        return self.output_layer(d1)


# ==========================================
# MODEL TEST
# ==========================================

if __name__ == "__main__":

    device = torch.device("cpu")

    model = UNet(
        in_channels=3,
        num_classes=4
    ).to(device)

    test_input = torch.randn(
        1, 3, 256, 256
    ).to(device)

    with torch.no_grad():
        output = model(test_input)

    print("AquaSentinel U-Net loaded successfully!")
    print("Input shape:", test_input.shape)
    print("Output shape:", output.shape)
    print("Device:", device)

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("Total parameters:", total_parameters)
