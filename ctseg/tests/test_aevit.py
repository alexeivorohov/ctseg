
from ctseg.models.aevit import AutoencViT
from ctseg.tests.test_base import fetchModelTest

model_params = {
    'in_channels': 1,
    # 'emb_dim': 64,
    # 'patch_size': 16,
    'nhead': 4,
    'mlp_expansion': 2.0,
    'num_layers': 2,
    'dropout': 0.1,
}

if __name__ == '__main__':
    TestAEViT = fetchModelTest(AutoencViT, **model_params)
