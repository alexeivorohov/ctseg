import torch
import torch.nn as nn


class PatchEncoder(nn.Module):
    def __init__(self, in_channels: int, emb_dim: int, patch_size: int):
        
        super(PatchEncoder, self).__init__()

        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels, emb_dim//4, kernel_size=1, stride=1),
            nn.Conv2d(emb_dim//4, emb_dim//4, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(emb_dim//4),
            nn.LeakyReLU(),
        )

        self.block2 = nn.Sequential(
            nn.Conv2d(emb_dim//4, emb_dim//2, kernel_size=1, stride=1, groups=emb_dim//4),
            nn.Conv2d(emb_dim//2, emb_dim//2, kernel_size=3, stride=1, padding=1, padding_mode='reflect'),
            nn.BatchNorm2d(emb_dim//2),
            nn.LeakyReLU(),
        )

        self.final = nn.Sequential(
            nn.Conv2d(emb_dim//2, emb_dim, kernel_size=patch_size, stride=patch_size, groups=emb_dim//2),
            nn.BatchNorm2d(emb_dim),
            nn.LeakyReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        '''
        Docstring for forward
        
        :param x: batched input images
        :type x: torch.Tensor [batch, channels, height, width]
        :return: encoded image patches
        :rtype: torch.Tensor [batch, emb_dim, patches_h, patches_w]
        '''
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
        
        :param x: encoded image patches
        :type x: torch.Tensor [batch, emb_dim, patches_h, patches_w]
        :return: decoded image
        :rtype: torch.Tensor [batch, channels, height, width]
        '''
        x = self.prepare(x)
        return self.smoothing(x)

class PatchEncoderV2(nn.Module):
    def __init__(self, in_channels: int, emb_dim: int, patch_size: int):
        
        super(PatchEncoder, self).__init__()

        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels, emb_dim, kernel_size=1, stride=1),
            nn.Tanh(),
            nn.Conv2d(emb_dim, emb_dim, kernel_size=patch_size, stride=patch_size, padding=1),
            nn.LeakyReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        '''
        Docstring for forward
        
        :param x: batched input images
        :type x: torch.Tensor [batch, channels, height, width]
        :return: encoded image patches
        :rtype: torch.Tensor [batch, emb_dim, patches_h, patches_w]
        '''
        return self.block1(x)
    

class PatchDecoderV2(nn.Module):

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
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        '''
        
        :param x: encoded image patches
        :type x: torch.Tensor [batch, emb_dim, patches_h, patches_w]
        :return: decoded image
        :rtype: torch.Tensor [batch, channels, height, width]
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
