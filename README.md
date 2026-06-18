<h2 align="center">ShareVerse: Collaborative Video Generation for Shared World Modeling</h2>

<div align="center">

[![arXiv](https://img.shields.io/badge/ArXiv-2506.22753-red)](https://arxiv.org/abs/2603.02697)
&nbsp;&nbsp;&nbsp;&nbsp;
[![Project Page](https://img.shields.io/badge/Project-Page-green.svg)](https://share-verse.github.io/)
&nbsp;&nbsp;&nbsp;&nbsp;
[![Model Download](https://img.shields.io/badge/%F0%9F%A4%97%20Model-HF-orange)](https://huggingface.co/sjbixiitu/shareverse_model)
&nbsp;&nbsp;&nbsp;&nbsp;
[![Data Download](https://img.shields.io/badge/Data-Download-blue.svg)](https://huggingface.co/datasets/sjbixiitu/shareverse_data)


</div>

We have released the code. Our implementation is based on the <a href="https://github.com/zai-org/CogVideo">CogVideoX project</a>, and we gratefully acknowledge the authors of CogVideoX for their excellent work.


⭐ If ShareVerse is helpful for you, please help star this repo. Thanks! 🤗


## 📖 Table Of Contents

- [Update](#update)
- [Abstract](#abstract)
- [Framework Overview](#framework_overview)
- [Setup](#setup)
- [Data Generation](#data_generation)
- [Training](#training)
- [Inference](#inference)

<!-- - [Installation](#installation)
- [Inference](#inference) -->

## <a name="update"></a>🆕 Update

- **2026.6.18**: The code, dataset and checkpoints are released. 🔥
<!-- - [**History Updates** >]() -->


## <a name="abstract"></a>🎆 Abstract

> The construction of large-scale, dynamic shared virtual worlds is a fundamental challenge in computer graphics and simulation. While recent large video generation models excel at synthesizing high-quality single-agent perspectives, they fundamentally lack the capability to collaboratively render a unified, spatiotemporally consistent environment across multiple agents. In this paper, we present ShareVerse, a collaborative video generation framework that inherently supports consistent shared world modeling. Instead of relying on centralized global rendering, ShareVerse empowers distributed video generative agents to locally synthesize their surroundings while maintaining spatiotemporal consistency in overlapping fields of view. Our framework introduces two core methodological advancements: (1) A cross-agent collaborative attention mechanism seamlessly integrated into the generation prior, enabling implicit routing of dynamic spatiotemporal features to resolve visual conflicts in overlapping regions. (2) A spatiotemporal memory retrieval system that anchors inter-agent long-range autoregressive generation, preserving environmental coherence and object identity over extended trajectories. Extensive experiments demonstrate that ShareVerse dramatically outperforms existing  baselines in producing temporally stable, multi-view consistent environments, paving a new way for scalable virtual world synthesis.

## <a name="framework_overview"></a>👀 Framework Overview

<table width="100%">
  <tr>
    <td align="center" width="48%">
      <img src="assets/pic/dataset.png" width="100%" style="border:none;">
      <div style="margin-top:-2px;font-size:18px;">(a) dataset</div>
    </td>
    <td width="4%"></td>
    <td align="center" width="48%">
      <img src="assets/pic/pipeline.png" width="100%" style="border:none;">
      <div style="margin-top:-2px;font-size:18px;">(b) pipeline</div>
    </td>
  </tr>
</table>

<table width="100%" style="margin-top:6px;">
  <tr>
    <td align="center" width="100%">
      <img src="assets/pic/method.png" width="98%" style="border:none;height:auto;">
      <div style="margin-top:-2px;font-size:18px;">(c) method</div>
    </td>
  </tr>
</table>

⭐ Given one image from each of two agents, where four views are concatenated to depict a scene, **ShareVerse** performs a prediction task to generate future videos conditioned on the camera trajectories from users. In the generation process, two agents explore the world, exchange captured visual information, and perceive each other’s positions. By retrieving memory frames from memory cache and concentrating them with frames to be generated to guide generation, our approach ensures long-term consistency in shared world simulation.


<!-- </details> -->

## <a name="setup"></a> ⚙️ Setup
```bash
conda create -n shareverse python=3.10
conda activate shareverse
pip install -r requirements.txt
```


## <a name="data_generation"></a> 📊 Data Generation
If you want to generate data by yourself, you can follow the steps below, or skip directly to the next section.

1. Install CARLA. Refer to [CARLA's official documentation](https://carla.readthedocs.io/en/latest/start_quickstart/) for detailed installation instructions.
2. Select the built-in spawn points provided by CARLA. Run `python look_point.py` in `./data_gen` to view all spawn points and export them to a .txt file. We have already provided the set of spawn points we selected.
3. Run `python run.py` in `./data_gen` to generate raw data.

## <a name="training"></a> 🔧 Training

### Step1: Download the pretrained models
Download the pretrained model [CogVideoX-5b-I2V](https://huggingface.co/zai-org/CogVideoX-5b-I2V), and initialize our model ShareVerse.
```bash
cd model_init
python initialize.py
```
You should also put the `diffusion_pytorch_model.safetensors.index.json` into `/your/path/to/CogVideoX-5b-I2V/transformer/`.
### Step2: Prepare training data
We have released the ShareVerse dataset. Please download it <a href="https://huggingface.co/datasets/sjbixiitu/shareverse_data">here</a>. 

#### Prepare data 
Modify the paths in the files below and run
```bash
cd data_pre
python preprocess_npy.py       #prepare the raymap
python split_chunks_stage1.py  #data for stage 1 training
python split_chunks_stage2.py  #data for stage 2 training
```

#### Data Directory Structure
Both dataset for Stage 1 training and dataset for Stage 2 training should be the following structure and use relative paths in the .txt file, e.g., cameras/...
```
├── cameras/  
│   ├── Town12_clear_base1_layer1_offset2_vehicle1_chunk1.npy
│   ├── Town12_clear_base1_layer1_offset2_vehicle2_chunk1.npy
│   └── ...
├── images/
│   ├── Town12_clear_base1_layer1_offset2_vehicle1_chunk1.png
│   ├── Town12_clear_base1_layer1_offset2_vehicle2_chunk1.png
│   └── ...
├── videos/  
│    ├── Town12_clear_base1_layer1_offset2_vehicle1_chunk1.mp4
│    ├── Town12_clear_base1_layer1_offset2_vehicle2_chunk1.mp4
│    └── ...
├── cameras_1.txt
├── cameras_2.txt
├── images_1.txt
├── images_2.txt
├── prompt.txt
├── videos_1.txt
├── videos_2.txt
```

### Step3: Training for ShareVerse


#### Stage 1
Modify the paths in `./stage1/finetune/train_zero_i2v.sh` and run
```bash
cd stage1/finetune
bash train_zero_i2v.sh
```
#### Stage 2
Run `python zero_to_fp32.py` to obtain the model after Stage1 training, modify the paths in `./stage2/finetune/train_zero_i2v.sh` and run
```bash
cd stage2/finetune
bash train_zero_i2v.sh
```


## <a name="inference"></a> 💫 Inference

### Step1: Prepare data
Modify the paths in the file below and run
```bash
cd data_pre
python preprocess_npy.py       #prepare the raymap
```

### Step2: Download the [trained models](https://huggingface.co/sjbixiitu/shareverse_model)

### Step3: Inference for Shareverse

Modify the paths in `./stage2/inference/cli_demo.py`.
Replace lines 313 to 342 with your actual paths.
```
--image_or_video_path_1, --image_or_video_path_2
--camera_path_1, --camera_path_2
--model_path
```

Then run:
```bash
cd stage2/inference/
python cli_demo.py
```
### Panorama. 
You can run `python panorama.py` to obtain the panoramas for every frame of the generated videos.


## 📓 License

This project is released under the [Apache 2.0 license](LICENSE).

