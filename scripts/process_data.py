import h5py
import numpy as np
import pathlib
import sys

from src._globals_ import DATA_PATH

RAW_PATH = pathlib.Path('/home/student/Projects/ctseg/data/raw/')

ALL_DATA = {
    'medseg': ('images_medseg.npy', 'masks_medseg.npy'),
    'radiopedia': ('images_radiopedia.npy', 'masks_radiopedia.npy')
}

def process_data():
    """Converts and combines multiple .npy data sources into a single HDF5 file."""
    all_images = []
    all_masks = []
    all_sources = []
    all_scan_ids = []

    print("Loading and processing .npy files...")
    for source_name, (images_file, masks_file) in ALL_DATA.items():
        try:
            print(f"  - Loading source: {source_name}")
            images = np.load(RAW_PATH / images_file)
            masks = np.load(RAW_PATH / masks_file)
            
            num_scans = images.shape[0]
            
            all_images.append(images)
            all_masks.append(masks)
            all_sources.extend([source_name] * num_scans)
            all_scan_ids.extend(range(num_scans))
            
            print(f"    - Found {num_scans} scans.")

        except FileNotFoundError as e:
            print(f"Warning: {e}. Skipping this data source.")
            continue
            
    if not all_images:
        print("Error: No data was loaded. Exiting.")
        return

    # Concatenate all data into single numpy arrays
    final_images = np.concatenate(all_images, axis=0)
    final_masks = np.concatenate(all_masks, axis=0)
    
    # Convert sources to a format h5py can handle (variable-length UTF-8 strings)
    sources_np = np.array(all_sources, dtype=h5py.string_dtype('utf-8'))
    scan_ids_np = np.array(all_scan_ids, dtype=int)

    print("\nCreating HDF5 file...")
    h5_file_path = DATA_PATH / 'ct_scans.h5'
    with h5py.File(h5_file_path, 'w') as hf:
        hf.create_dataset('images', data=final_images)
        hf.create_dataset('masks', data=final_masks)
        hf.create_dataset('source', data=sources_np)
        hf.create_dataset('scan_id', data=scan_ids_np)

    print(f"Successfully created {h5_file_path}")
    print("HDF5 file contents:")
    with h5py.File(h5_file_path, 'r') as hf:
        print(f"  - images: {hf['images'].shape}, {hf['images'].dtype}")
        print(f"  - masks: {hf['masks'].shape}, {hf['masks'].dtype}")
        print(f"  - source: {hf['source'].shape}, {hf['source'].dtype}")
        print(f"  - scan_id: {hf['scan_id'].shape}, {hf['scan_id'].dtype}")


if __name__ == '__main__':
    process_data()
