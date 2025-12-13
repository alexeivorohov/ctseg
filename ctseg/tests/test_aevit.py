
from ctseg.models.aevit import AutoencViT
from ctseg.tests.test_base import fetchModelTest

model_params = {
    'in_channels': 1,
    'd_model': 64,
    'patch_size': 16,
    'nhead': 4,
    'mlp_expansion': 2.0,
    'num_layers': 2,
    'dropout': 0.1,
    'loss_type': 'Dice'
}

tasks = ['ground_glass', 'consolidations']

if __name__ == '__main__':
    TestAEViT = fetchModelTest(AutoencViT, tasks=tasks, **model_params)
