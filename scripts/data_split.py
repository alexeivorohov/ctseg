import h5py
import numpy as np
import pathlib
from typing import Dict, Tuple
import argparse
import json

def split_h5(source: str, splits = {'train': 0.85, 'val': 0.15}, seed=42):
    '''
    Adds a column to h5 file, which describes split of the data.

    This column later can be used to create datasets with necessary part \
    of the data without splitting h5 file itself.
    
    :param source: location of h5 file
    :type source: str
    :param splits: Split names and ratios
    :type splits: Dict[str, float]
    '''
    with h5py.File(source, 'a') as f:
        # getting number of items
        n_items = f[list(f.keys())[0]].shape[0]

        # creating shuffled indices
        indices = np.arange(n_items)
        np.random.seed(seed)
        np.random.shuffle(indices)

        # creating/overwriting split column
        if 'split' in f:
            del f['split']

        split_col = np.full(n_items, '', dtype=object)
        
        start = 0
        split_names = list(splits.keys())

        for split_name in split_names[:-1]:
            ratio = splits[split_name]
            n_split = int(round(ratio * n_items))
            end = start + n_split
            split_col[indices[start:end]] = split_name
            start = end
        
        # last split gets the rest
        split_col[indices[start:]] = split_names[-1]
        
        string_dt = h5py.string_dtype(encoding='utf-8')
        f.create_dataset('split', data=split_col, dtype=string_dt)


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="Create data split column in h5 file")
    parser.add_argument(
        '--source', type=str, required=True, help="Path to the h5 file."
    )
    parser.add_argument(
        '--splits', type=str, required=False, default='{"train": 0.85, "val": 0.15}',
        help='JSON string of splits and ratios. Example: \'{"train": 0.7, "val": 0.15, "test": 0.15}\''
    )
    parser.add_argument(
        '--seed', type=int, default=42, help='Random seed.'
    )
    args = parser.parse_args()

    # convert string dict to dict
    splits = json.loads(args.splits)

    split_h5(
        source=args.source,
        splits=splits,
        seed=args.seed
    )
