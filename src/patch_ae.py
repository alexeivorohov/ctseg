import torch
import torch.nn as nn

class DepthwiseSeparableAutoencoder(nn.Module):
    def __init__(self, in_channels, out_channels, patch_size):
        
        super(DepthwiseSeparableAutoencoder, self).__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, kernel_size=3, stride=1, padding=1, padding_mode='reflect'),
            nn.ReLU(),
            nn.Conv2d(in_channels, in_channels, kernel_size=patch_size, stride=patch_size, groups=in_channels),
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )
        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(out_channels, in_channels, kernel_size=1),
            nn.ConvTranspose2d(in_channels, in_channels, kernel_size=patch_size, stride=patch_size, padding=1, groups=in_channels),
            nn.ReLU(),
            nn.ConvTranspose2d(in_channels, kernel_size=3, stride=1, padding=1, padding_mode='reflect'),
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

