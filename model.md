## Cwin-Segm

Swin-Segm is a novel Transformer model for image multi-segmentation task.

It is inspired by swin/swin-unet, but has following inprovements:

**Input layer:**

To enhance generalization and perfomance on input (patch partition/encoding) layer, this model uses depthwise separable convolutions.

**Core model:**

Swin block is modified with cross-attention-like behaviour, that allows more flexibility and offers an option to solve multiple tasks by modifying query tensor. This is how this will can be applied for multitasking:

***Image restoration***: For image restoration tasks, some patches after embedding layer are replaced with [GEN] patch. Then they go through all swin-unet-like layers and gen tower tries to predict the missed content.

***Image segmentation***: Similarly to restoration, but now image with some or all patches replaced with [SEG_X] is passed as query tensor, while other go as usually to key and value vectors. Then segmentation tower predicts segmentation masks. The experiemnts will be done, if it more effective to use one segmentation tower or multiple for different tasks, with or without tied (shared) layers between them and between GEN tower.

***Anomaly detection***: ?

***Classification***: ?

**Generative and segmentation towers:**

Similarly to the input layer, these layers use depthwise separable deconvolution.


**Training:**

The model will be pretrained on image restoration task with dataset (CIFAR10 or other) for 50-100 epochs.

For the main task (medical CT image segentation with 4 masks) 1000 images with one channel and size 512x512 are available. SWA will be performed since 10-th epoch of this stage.

