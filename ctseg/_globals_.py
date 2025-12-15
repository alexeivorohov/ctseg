import pathlib
from typing import Dict
from .task import Task, MultiClassSegmentationTask, DenoisingTask, ClassificationTask

DATA_PATH = pathlib.Path('/home/student/Projects/ctseg/data/processed')
assert DATA_PATH.exists(), f'Path {DATA_PATH.absolute()} does not exist'

# MASK_NAMES defines the order of classes for the multiclass segmentation task
SEGM_MASKS_ALL = [
    'background',
    'ground glass',
    'consolidations',
    'lungs other',
]

SEGM_MASKS_ORDER = {
    0: 'ground glass',
    1: 'consolidations',
    2: 'lungs other',
    3: 'background',
}

SEGM_MASKS_PREDICT = [
    'consolidations',
    'ground'
]

BASE_TASKS: Dict[str, Task] = {
    'segmentation': MultiClassSegmentationTask(name='segmentation', classes=SEGM_MASKS_ORDER),
    'denoising': DenoisingTask(name='denoising'),
    'classification': ClassificationTask(name='classification'),
}