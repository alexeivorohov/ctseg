from typing import Optional, Dict, List
import torch
import torch.nn as nn


from ctseg.models.base import MultiTaskBase
from ctseg.modules.cnn import PatchEncoder
from ctseg.modules.embeddings import RopeEmbeddingXY
from ctseg.modules.heads import MultiTaskDecoder

class AutoencViT(MultiTaskBase):
    def __init__(
        self,
        in_channels: int,
        emb_dim: int,
        patch_size: int,
        nhead: int,
        mlp_expansion: float,
        num_layers: int,
        dropout: float,
        ):
        super().__init__(in_channels=in_channels, patch_size=patch_size, emb_dim=emb_dim, ) # Pass tasks to super().__init__
        self.save_hyperparameters()

        self.patch_size = patch_size
        self.emb_dim = emb_dim

        self.rope = RopeEmbeddingXY(emb_dim)
        self.patch_enc = PatchEncoder(in_channels, emb_dim, patch_size)

        # transformer_layer = nn.TransformerEncoderLayer
        # self.transformer = nn.TransformerEncoder
        self.transformer = MultiTaskDecoder(
            tasks=self.task_names,
            d_model=emb_dim,
            nhead=nhead,
            mlp_expansion=mlp_expansion,
            num_layers=num_layers,
            dropout=dropout,
        )

    def backbone_pass(self, src: torch.Tensor, tasks: List[str]=None) -> Dict[str, torch.Tensor]:
        patches = self.patch_enc.forward(src)
        batch, d_model, patches_h, patches_w = patches.shape
        
        # Applying positional encoding and flattening data
        patches_pe = self.rope.forward(patches.permute(0, 2, 3, 1))
        patches_pe = patches_pe.flatten(1, 2)

        if tasks is None:
            tasks = self.task_names

        # The transformer needs to know which tasks it should decode for
        features = self.transformer.forward(patches_pe, tasks=tasks)
            
        # Unflattening  and reshaping to channels first format
        for key in features.keys():
            features[key] = features[key].transpose(1, 2).reshape(batch, d_model, patches_h, patches_w)

        return features
    
if __name__ == '__main__':
    import torchinfo
    ae = AutoencViT(1, 64, 8, 8, 4, 2, 0.1)
    x = torch.randn(5, 1, 128, 128)
    torchinfo.summary(ae, input_data=x)
