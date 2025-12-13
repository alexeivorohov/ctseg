
from ctseg.models.swin_unet import SwinUNet
from ctseg.tests.test_base import fetchModelTest

model_params = {
    'img_size': 128,
    'patch_size': 4,
    'in_chans': 1,
    'embed_dim': 96,
    'depths': [2, 2, 2, 2],
    'depths_decoder': [2, 2, 2, 2],
    'num_heads': [3, 6, 12, 24],
    'window_size': 8,
    'mlp_ratio': 4.,
    'qkv_bias': True,
    'dropout': 0.,
    'attn_dropout': 0.,
    'drop_path_rate': 0.1,
    'ape': False,
    'patch_norm': True,
}

tasks = ['ground_glass', 'consolidations']

if __name__ == '__main__':
    TestSwinUNet = fetchModelTest(SwinUNet, tasks=tasks, **model_params)
