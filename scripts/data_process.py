import h5py
import numpy as np
import pathlib
from typing import Dict, Tuple
import argparse

RAW_PATH = pathlib.Path("/home/student/Projects/ctseg/data/raw/")
PROCESSED_PATH = pathlib.Path("/home/student/Projects/ctseg/data/processed/")

ALL_TRAIN_DATA = {
    "medseg": ("images_medseg.npy", "masks_medseg.npy"),
    "radiopedia": ("images_radiopedia.npy", "masks_radiopedia.npy"),
}

ALL_TEST_DATA = {
    "medseg": ("test_images_medseg.npy", None)
}

def to_hdf5(source: Dict[str, Tuple[str, str]], output_filename: str, num_mask_channels: int = 4):
    """
    Converts and combines multiple .npy data sources into a single HDF5 file.
    If a mask file is None, placeholder zero masks will be created.
    """
    all_images = []
    all_masks = []
    all_sources = []
    all_scan_ids = []

    print(f"\n--- Processing data for {output_filename} ---")
    PROCESSED_PATH.mkdir(exist_ok=True)

    for source_name, (images_file, masks_file) in source.items():
        try:
            print(f"  - Loading source: {source_name}")
            images = np.load(RAW_PATH / images_file)
            
            if masks_file is not None:
                masks = np.load(RAW_PATH / masks_file)
                # Ensure mask channels match expected number, if not, this could be an issue
                if masks.shape[-1] != num_mask_channels:
                    print(f"    - Warning: Mask file {masks_file} has {masks.shape[-1]} channels, but {num_mask_channels} were expected.")
            else:
                print("    - No mask file found. Creating zero-filled placeholder masks.")
                masks = np.zeros((images.shape[0], images.shape[1], images.shape[2], num_mask_channels), dtype=np.uint8)

            num_scans = images.shape[0]

            all_images.append(images)
            all_masks.append(masks)
            all_sources.extend([source_name] * num_scans)
            # Use a unique identifier if processing multiple sources in one go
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
    sources_np = np.array(all_sources, dtype=h5py.string_dtype("utf-8"))
    scan_ids_np = np.array(all_scan_ids, dtype=int)

    print("\nCreating HDF5 file...")
    h5_file_path = PROCESSED_PATH / output_filename
    with h5py.File(h5_file_path, "w") as hf:
        hf.create_dataset("images", data=final_images)
        hf.create_dataset("masks", data=final_masks)
        hf.create_dataset("source", data=sources_np)
        hf.create_dataset("scan_id", data=scan_ids_np)

    print(f"Successfully created {h5_file_path}")
    print("HDF5 file contents:")
    with h5py.File(h5_file_path, "r") as hf:
        print(f"  - images: {hf['images'].shape}, {hf['images'].dtype}")
        print(f"  - masks: {hf['masks'].shape}, {hf['masks'].dtype}")
        print(f"  - source: {hf['source'].shape}, {hf['source'].dtype}")
        print(f"  - scan_id: {hf['scan_id'].shape}, {hf['scan_id'].dtype}")

if __name__ == "__main__":
    

    NUM_MASK_CHANNELS = 4
    
    # Process training data with masks
    to_hdf5(ALL_TRAIN_DATA, "ct_scans_train.h5", num_mask_channels=NUM_MASK_CHANNELS)
    
    # Process test data, creating placeholder masks
    to_hdf5(ALL_TEST_DATA, "ct_scans_test.h5", num_mask_channels=NUM_MASK_CHANNELS)
