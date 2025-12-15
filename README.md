.
├── WORKFLOW.md
├── STEPS.md
├── scripts
│   ├── train.py
│   ├── train_m.py
│   ├── search.py
│   ├── predict.py
│   ├── data_split.py
│   ├── data_process.py
│   └── ablation.py
├── review.md
├── registry.db
├── pyproject.toml
├── notebooks
│   └── dataview.ipynb
├── models
│   ├── pae.yaml
│   └── aevit.yaml
├── model.md
├── mlruns
│   ├── models
│   ├── 422504142416684307
│   │   ├── models
│   │   ├── meta.yaml
│   │   ├── fdcfadf0c62e4bf9817906ca5a03c9ca
│   │   ├── f745e6fd399145cf961ec8c315b33533
│   │   ├── e8a7319fb0ce4afab4566870ad67675f
│   │   ├── e5027d83fe6f40a790f7db0a402db030
│   │   ├── e0936ccbb212480c979191b896843dba
│   │   ├── d9c6a12ac00048efbb9a020307cc86c7
│   │   ├── d467b3de2e5c4520a346fb5ca808cc52
│   │   ├── be81e59045aa4895b61c92f6a103379c
│   │   ├── be33201673354a008c3a91b63c96b065
│   │   ├── bd3e396f4eb64c8b96211801f3d563de
│   │   ├── 9f520b205d594ff8a3aec9a3467a1852
│   │   ├── 9c9f879c478b4945bfebd0c9931a607d
│   │   ├── 9c99964cd32e49d5b87971530f15faac
│   │   ├── 8a073370468b4c4b94f0c9092af9294e
│   │   ├── 83455d5576d54f78abf15749e28ef9a2
│   │   ├── 7e86f04cdbb34419916afc0b1cd04318
│   │   ├── 7a81bae8197049e7b451376a63b7716f
│   │   ├── 6bea09e9dcf94f8e81f22cbcb542495a
│   │   ├── 6a39d21ce4a443a68e80565dbb3e2ff2
│   │   ├── 64c2e71007574c2e95b3fe8ff76af103
│   │   ├── 610d5650fcd447d09875f8929cad82ca
│   │   ├── 59e9b12662584618bd2d8148010260ba
│   │   ├── 5461c108a41c4bd68b9f1b388fb7d768
│   │   ├── 4db8d4324fcb4438a0490f10592e7360
│   │   ├── 2afc063bdf1b407a92aaf66ae9d99e19
│   │   └── 0ea39c653f1c4d799931e3a91221d9aa
│   └── 1
│       ├── f45f3c36321f43f88b05d0f28e302577
│       ├── f31415c440ec4e40b45de0d7f79c2d79
│       ├── ab941602b4ca4e45835310d72bd9f652
│       ├── ab36f829f6414ef99b4f0cb2fd5f7292
│       ├── 67c9b769e6b6468fa84d567428f90be3
│       ├── 4d3060b4a3f747fca63541195132b652
│       ├── 2f8a6b00e455421ca9231f99582f4cea
│       ├── 2b52a23540534e2fb1114d385ba342e5
│       ├── 26afa7da70854ba2864d25e6eb0ae615
│       ├── 12e49e7c417e44e6bc9a6c94e529d796
│       ├── 09d2443a045f4e81ad71088c731545c8
│       └── 0319f3ae008d4f16935625213f0f04aa
├── MLproject
├── mlflow.yml
├── mlflow.sh
├── mlflow.db
├── environment.yml
├── data
│   ├── sources.md
│   ├── raw
│   │   ├── test_images_medseg.npy
│   │   ├── masks_radiopedia.npy
│   │   ├── masks_medseg.npy
│   │   ├── images_radiopedia.npy
│   │   ├── images_medseg.npy
│   │   └── COVID19_1110.7z
│   └── processed
│       ├── ctseg_train.h5
│       └── ctseg_test.h5
├── ctseg.egg-info
│   ├── top_level.txt
│   ├── SOURCES.txt
│   ├── requires.txt
│   ├── PKG-INFO
│   └── dependency_links.txt
├── ctseg
│   ├── utils.py
│   ├── tests
│   │   ├── test_swin_unet.py
│   │   ├── test_swin.py
│   │   ├── test_datasets.py
│   │   ├── test_base.py
│   │   ├── test_aevit.py
│   │   ├── __pycache__
│   │   └── __init__.py
│   ├── task.py
│   ├── __pycache__
│   │   ├── utils.cpython-313.pyc
│   │   ├── utils.cpython-311.pyc
│   │   ├── task.cpython-313.pyc
│   │   ├── proj_globals.cpython-311.pyc
│   │   ├── metric.cpython-313.pyc
│   │   ├── loss.cpython-313.pyc
│   │   ├── loss.cpython-311.pyc
│   │   ├── __init__.cpython-313.pyc
│   │   ├── _globals_.cpython-313.pyc
│   │   ├── _globals_.cpython-311.pyc
│   │   ├── factory.cpython-313.pyc
│   │   ├── data_types.cpython-313.pyc
│   │   ├── data_types.cpython-311.pyc
│   │   ├── datasets.cpython-313.pyc
│   │   ├── datasets.cpython-311.pyc
│   │   ├── dataset.cpython-311.pyc
│   │   ├── config.cpython-313.pyc
│   │   └── callbacks.cpython-313.pyc
│   ├── modules
│   │   ├── swin.py
│   │   ├── __pycache__
│   │   ├── __init__.py
│   │   ├── heads.py
│   │   ├── embeddings.py
│   │   └── cnn.py
│   ├── models
│   │   ├── swin_unet.py
│   │   ├── __pycache__
│   │   ├── minimal.py
│   │   ├── __init__.py
│   │   ├── base.py
│   │   └── aevit.py
│   ├── metric.py
│   ├── loss.py
│   ├── __init__.py
│   ├── _globals_.py
│   ├── factory.py
│   ├── data_types.py
│   ├── datasets.py
│   ├── config.py
│   └── callbacks.py
├── config.yml
├── configs
│   └── train.yaml
└── artifacts.db
