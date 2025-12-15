from typing import Optional, Dict, List
import torch
import torch.nn as nn


from ctseg.models.base import MultiTaskBase
from ctseg.modules.cnn import PatchEncoder
from ctseg.modules.embeddings import RopeEmbeddingXY
from ctseg.modules.heads import MultiTaskDecoder

class PatchAutoenc(MultiTaskBase):
    def __init__(
        self,
        in_channels: int,
        emb_dim: int,
        patch_size: int,
        mlp_expansion: float,
        mlp_layers: int = 1
        ):
        super().__init__(in_channels=in_channels, patch_size=patch_size, emb_dim=emb_dim, ) # Pass tasks to super().__init__
        self.save_hyperparameters()

        self.patch_size = patch_size
        self.emb_dim = emb_dim

        self.patch_enc = PatchEncoder(in_channels, emb_dim, patch_size)

        hidden = int(emb_dim*mlp_expansion)
        layers = [nn.Tanh()] * (2*mlp_layers)
        for i in range(mlp_layers):
            layers[2*i+1] = nn.Linear(hidden, hidden)
        
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, hidden),
            *layers,
            nn.Tanh(),
            nn.Linear(hidden, emb_dim),
            nn.Tanh(),
        )

    def backbone_pass(self, src: torch.Tensor, tasks: List[str]=None) -> Dict[str, torch.Tensor]:
        patches = self.patch_enc.forward(src)
        batch, d_model, patches_h, patches_w = patches.shape
        
        if tasks is None:
            tasks = self.task_names

        features = self.mlp.forward(patches.permute(0, 2, 3, 1))
        features = features.transpose(1, 2).reshape(batch, d_model, patches_h, patches_w)
            
        # Unflattening  and reshaping to channels first format
        outp = {}
        for key in tasks:
            outp[key] = features

        return outp
    
if __name__ == '__main__':
    import torchinfo
    ae = PatchAutoenc(1, 64, 8, 2, 2)
    x = torch.randn(5, 1, 128, 128)
    torchinfo.summary(ae, input_data=x)
