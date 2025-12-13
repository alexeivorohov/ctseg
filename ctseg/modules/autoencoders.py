import torch
import torch.nn as nn


class PatchEncoder(nn.Module):
    def __init__(self, in_channels: int, hidden: int, patch_size: int):
        
        super(PatchEncoder, self).__init__()

        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels, hidden//4, kernel_size=1, stride=1),
            nn.BatchNorm2d(hidden//4),
            nn.LeakyReLU(),
            nn.Conv2d(hidden//4, hidden//4, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(hidden//4),
            nn.LeakyReLU(),
        )

        self.block2 = nn.Sequential(
            nn.Conv2d(hidden//4, hidden//2, kernel_size=1, stride=1, groups=hidden//4),
            nn.BatchNorm2d(hidden//2),
            nn.LeakyReLU(),
            nn.Conv2d(hidden//2, hidden//2, kernel_size=3, stride=1, padding=1, padding_mode='reflect'),
            nn.BatchNorm2d(hidden//2),
            nn.LeakyReLU(),
        )

        self.final = nn.Sequential(
            nn.Conv2d(hidden//2, hidden, kernel_size=patch_size, stride=patch_size, groups=hidden//2),
            nn.BatchNorm2d(hidden),
            nn.LeakyReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        return self.final(x)
    

class PatchDecoder(nn.Module):

    def __init__(self, emb_dim: int, out_channels: int, patch_size: int, activation = nn.LeakyReLU(0.08)):
        
        super(PatchDecoder, self).__init__()
        
        self.prepare = nn.Sequential(
            nn.ConvTranspose2d(emb_dim, emb_dim//2, kernel_size=patch_size, stride=patch_size, groups=emb_dim//2),
            nn.BatchNorm2d(emb_dim//2),
            activation,
        )

        self.smoothing = nn.Sequential(
            nn.Conv2d(emb_dim //2, out_channels*2, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels*2),
            activation,
            nn.Conv2d(out_channels*2, out_channels*2, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels*2),
            activation,
            nn.Conv2d(out_channels*2, out_channels, kernel_size=3, stride=1, padding=1),
            activation,
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
            activation,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        '''
        Docstring for forward
        
        :param self: Description
        :param x: Description
        '''
        x = self.prepare(x)
        return self.smoothing(x)

if __name__ == '__main__':
    import torchinfo
    dtype = torch.bfloat16
    patch_size = 8
    enc = PatchEncoder(1, 64, patch_size)
    img = torch.randn(5, 1, 128, 128)
    torchinfo.summary(enc, input_data=img, dtypes=[dtype])
    x = enc(img)
    # print(x.shape)
    dec = PatchDecoder(64, 4, patch_size)
    torchinfo.summary(dec, input_data=x, dtypes=[dtype])
