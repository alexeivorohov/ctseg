import pathlib
DATA_PATH = pathlib.Path('/home/student/Projects/ctseg/data/processed')
assert DATA_PATH.exists(), f'Path {DATA_PATH.absolute()} does not exist'

MASK_NAMES = ['ground_glass', 'consolidations', 'lungs other', 'background']