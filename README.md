# E<sup>2</sup>SL: Efficient Depth Sensing from Event-based Structured Light


## Introduction
![teaser](doc/teaser.png)
Structured light (SL) enables 3D reconstruction but struggles in high-speed dynamic scenes when using frame-based cameras. We propose E<sup>2</sup>SL, an efficient deep network for monocular event-based SL, combining BE-LUT for fast feature retrieval, SCE for spatial context enhancement, and GPR for robust depth estimation. Experiments on synthetic and real-world datasets show state-of-the-art accuracy with only 7.7 ms per frame, demonstrating suitability for high-speed depth sensing.

Please refer to [Project](https://dongxin000.github.io/E2SL/).

## Requirements
- Please install requirements:
```bash
pip install -r requirements.txt
```

- Addtional
This project additionally relies on [custom CUDA kernels](https://github.com/SimonTheVillain/giga_depth). Therefore, a properly configured NVIDIA GPU environment is required. In particular, our implementation is built and tested with `CUDA 11`, together with a compatible PyTorch version and the necessary build tools for compiling custom CUDA/C++ extensions, e.g., `ninja`.


## Downloads

- **Dataset:** [Download from USTC Cloud](https://pan.ustc.edu.cn/share/index/f0fe2d6c72664d078008).
- **Pretrained model:** [Download from USTC Cloud](https://pan.ustc.edu.cn/share/index/44e482a2203444b98cb1).

## Dataset Structure

The renumbered training archive, `train_out_0_first10000_renumbered_no_e2vid.zip`, contains **10,000 training samples**, with consecutive five-digit IDs from `00001` to `10000`. The samples are selected using the same rule as the training loader: sort each modality's filenames and take the first 10,000 entries. The same new ID is assigned to all files belonging to a sample.

After extraction, the training directory has the following structure:

```text
dataset
├── left/
│   ├── 00001_rgb.png
│   └── ...                  # through 10000_rgb.png
├── rawprj/
│   ├── 00001.exr
│   └── ...                  # through 10000.exr
├── rawbg/
│   ├── 00001.exr
│   └── ...                  # through 10000.exr
├── disparity/
│   ├── 00001_gt.pfm
│   └── ...                  # through 10000_gt.pfm
├── msk/
│   ├── 00001_msk.png
│   └── ...                  # through 10000_msk.png
```

## Usage

### Training

After configuring the dataset paths above, specify the config file and the directory for saving model checkpoints:

```bash
python3 train.py --config_file=configs/E2SL.yaml --dataset_path=/data/E2SL_dataset --model_path=/path/to/save/checkpoints/
```

### Inference

Download and extract the pretrained model, then set both paths in `demo.py`:

```python
filepath = '/path/to/inference_dataset'  # Contains left/*.png
model_path = '/path/to/pretrained_model.pt'
```

Then run:
```bash
python3 demo.py
```


## Citation
Please cite the paper in your publications if it helps your research:

    @ARTICLE{dong2026E2SL,
        title={E2SL: Efficient Depth Sensing from Event-based Structured Light},
        author={Dong, Xin, Fu, Jiacheng, Li Yue, Weng Wenming, Zhang, Yueyi, Huang, Bingyao, and Xiong, Zhiwei},
        journal={IEEE Transactions on Visualization and Computer Graphics},
        year={2026},
    }

## Acknowledgments 
- This code borrows heavily from [GigaDepth](https://github.com/SimonTheVillain/giga_depth).
- We express our gratitude to the anonymous reviewers for their valuable and insightful comments and suggestions, which have been truly inspiring.
- Please don't hesitate to create an issue if you have any questions, suggestions, or concerns.

## License
This software is freely available for non-profit non-commercial use, and may be redistributed under the conditions in [license](LICENSE).
