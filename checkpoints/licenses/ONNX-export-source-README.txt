# CLRNet Lane Detection / CLRNet 车道线检测

[English](#english) | [中文](#chinese)

---

<span id="english"></span>
## English

A lane detection project based on [CLRNet](https://github.com/Turoad/CLRNet), including a PyTorch training framework, ONNXRuntime C++ inference deployment, and ROS node integration.

### Project Structure

```
.
├── CLRNet/                    # PyTorch training & export framework
│   ├── clrnet/                # Core network code (backbone / neck / head / loss)
│   ├── configs/               # Config files (DLA34 / ResNet + CULane / TuSimple / LLAMAS)
│   ├── tools/                 # Utility scripts
│   ├── main.py                # Train / val / test entry point
│   ├── setup.py               # Install script (includes CUDA NMS extension)
│   ├── torch2onnx.py          # ONNX model export
│   └── requirements.txt       # Python dependencies
│
├── lane_det/                  # C++ standalone inference (full-featured)
│   ├── detect.cpp / detect.h  # ONNXRuntime inference + NMS + spline interpolation
│   ├── spline.h               # Spline interpolation library
│   └── CMakeLists.txt         # Build config (to be added)
│
├── lane_ros_bf/               # C++ ROS node (lightweight)
│   ├── main.cpp               # ROS node entry
│   ├── lane_detect.cpp/.h     # Image subscribe / detect / publish
│   └── spline.h               # Spline interpolation
│
├── catkin_lane_det/           # Full ROS workspace
│   └── src/lane_det_pkg/      # ROS package source
│       ├── src/
│       ├── CMakeLists.txt
│       └── package.xml
│
└── samples/                   # Sample data (1-2 images + 1 point cloud)
    ├── image/
    └── pcd/
```

### Model

This project uses CLRNet as the detector, with support for DLA34 and ResNet backbones.

| Component | Description |
|-----------|-------------|
| Backbone | DLA34 / ResNet18 / ResNet34 / ResNet101 |
| Neck | FPN (Feature Pyramid Network) |
| Head | CLRHead — outputs 192 candidate lanes, 78-dim params each |
| Input size | 3 x 320 x 800 (NCHW) |
| Original size | 1640 x 590 (CULane) |
| Crop height | 270 px (remove sky region) |

#### ONNX Model Download

The `culane_dla34.onnx` model file is large (~61MB). Please download from the [Releases](../../releases) page, or export it yourself using `torch2onnx.py`:

```bash
cd CLRNet
python torch2onnx.py configs/clrnet/clr_dla34_culane.py --load_from work_dirs/.../ckpt/14.pth
```

Place the exported model in any of the following directories:
- `lane_det/model/`
- `lane_ros_bf/model/`
- `catkin_lane_det/src/lane_det_pkg/src/model/`

### Dependencies

#### Python (Training & Export)

```bash
# CUDA >= 10.2, PyTorch >= 1.8
pip install -r CLRNet/requirements.txt
cd CLRNet && python setup.py develop
```

Main dependencies: `torch`, `mmcv==1.2.5`, `opencv-python`, `timm`, `albumentations`, `Shapely`

#### C++ (Inference)

- OpenCV >= 4.x
- ONNXRuntime (with CUDA ExecutionProvider)
- PCL (only for `lane_det`, for ground segmentation from point clouds)
- Eigen3
- ROS Melodic/Noetic (only for ROS nodes)

### Usage

#### 1. Train

```bash
cd CLRNet
python main.py configs/clrnet/clr_dla34_culane.py --gpus 0
```

#### 2. Validate / Test

```bash
python main.py configs/clrnet/clr_dla34_culane.py --validate --load_from work_dirs/.../ckpt/14.pth
python main.py configs/clrnet/clr_dla34_culane.py --test --load_from work_dirs/.../ckpt/14.pth
```

#### 3. Export ONNX

```bash
python torch2onnx.py configs/clrnet/clr_dla34_culane.py --load_from work_dirs/.../ckpt/14.pth
```

#### 4. C++ Inference

```bash
cd lane_det
mkdir build && cd build
cmake ..
make
./detect
```

#### 5. ROS Node

```bash
cd catkin_lane_det
catkin_make
source devel/setup.bash
rosrun lane_det_pkg lane_det_node
```

### Datasets

The following datasets are supported. Download them yourself:

- [CULane](https://xingangpan.github.io/projects/CULane.html)
- [TuSimple](https://github.com/TuSimple/tusimple-benchmark/issues/3)
- [LLAMAS](https://unsupervised-llamas.com/llamas/)

Place the dataset under `CLRNet/data/` or modify `dataset_path` in the config.

### Key Features

- **End-to-end training**: Supports CULane / TuSimple / LLAMAS
- **NMS post-processing**: Custom lane-distance-based NMS
- **Spline interpolation**: Smooth lane curve output
- **Multi-modal fusion**: `lane_det` supports image detection + point cloud ground segmentation + camera back-projection to world coordinates
- **ROS integration**: Subscribe to image topics and publish detection results

### License

MIT License

---

<span id="chinese"></span>
## 中文

基于 [CLRNet](https://github.com/Turoad/CLRNet) 的车道线检测项目，包含 PyTorch 训练框架、ONNXRuntime C++ 推理部署以及 ROS 节点集成。

### 项目结构

```
.
├── CLRNet/                    # PyTorch 训练与导出框架
│   ├── clrnet/                # 核心网络代码 (backbone / neck / head / loss)
│   ├── configs/               # 配置文件 (DLA34 / ResNet + CULane / TuSimple / LLAMAS)
│   ├── tools/                 # 辅助工具脚本
│   ├── main.py                # 训练 / 验证 / 测试入口
│   ├── setup.py               # 安装脚本 (含 CUDA NMS 扩展)
│   ├── torch2onnx.py          # ONNX 模型导出
│   └── requirements.txt       # Python 依赖
│
├── lane_det/                  # C++ 独立推理程序（功能最全）
│   ├── detect.cpp / detect.h  # ONNXRuntime 推理 + NMS + 样条插值
│   ├── spline.h               # 样条插值库
│   └── CMakeLists.txt         # 编译配置（需自行添加）
│
├── lane_ros_bf/               # C++ ROS 节点（简化版）
│   ├── main.cpp               # ROS 节点入口
│   ├── lane_detect.cpp/.h     # 图像订阅 / 检测 / 发布
│   └── spline.h               # 样条插值
│
├── catkin_lane_det/           # 完整 ROS 工作空间
│   └── src/lane_det_pkg/      # ROS 功能包源码
│       ├── src/
│       ├── CMakeLists.txt
│       └── package.xml
│
└── samples/                   # 少量示例数据（1-2 张图 + 1 个点云）
    ├── image/
    └── pcd/
```

### 模型说明

本项目使用 CLRNet 作为检测器，Backbone 支持 DLA34 和 ResNet 系列。

| 组件 | 说明 |
|------|------|
| Backbone | DLA34 / ResNet18 / ResNet34 / ResNet101 |
| Neck | FPN (Feature Pyramid Network) |
| Head | CLRHead — 输出 192 条候选车道线，每条 78 维参数 |
| 输入尺寸 | 3 x 320 x 800 (NCHW) |
| 原始尺寸 | 1640 x 590 (CULane) |
| 裁剪高度 | 270 px (去除天空区域) |

### ONNX 模型下载

`culane_dla34.onnx` 模型文件较大 (~61MB)，请从 [Releases](../../releases) 页面下载或使用 `torch2onnx.py` 自行导出：

```bash
cd CLRNet
python torch2onnx.py configs/clrnet/clr_dla34_culane.py --load_from work_dirs/.../ckpt/14.pth
```

将导出的模型放置到以下任一目录即可：
- `lane_det/model/`
- `lane_ros_bf/model/`
- `catkin_lane_det/src/lane_det_pkg/src/model/`

### 环境依赖

#### Python (训练与导出)

```bash
# CUDA >= 10.2, PyTorch >= 1.8
pip install -r CLRNet/requirements.txt
cd CLRNet && python setup.py develop
```

主要依赖：`torch`, `mmcv==1.2.5`, `opencv-python`, `timm`, `albumentations`, `Shapely`

#### C++ (推理部署)

- OpenCV >= 4.x
- ONNXRuntime (with CUDA ExecutionProvider)
- PCL (仅 `lane_det` 需要，用于点云地面分割)
- Eigen3
- ROS Melodic/Noetic (仅 ROS 节点需要)

### 使用说明

#### 1. 训练

```bash
cd CLRNet
python main.py configs/clrnet/clr_dla34_culane.py --gpus 0
```

#### 2. 验证 / 测试

```bash
python main.py configs/clrnet/clr_dla34_culane.py --validate --load_from work_dirs/.../ckpt/14.pth
python main.py configs/clrnet/clr_dla34_culane.py --test --load_from work_dirs/.../ckpt/14.pth
```

#### 3. 导出 ONNX

```bash
python torch2onnx.py configs/clrnet/clr_dla34_culane.py --load_from work_dirs/.../ckpt/14.pth
```

#### 4. C++ 推理

```bash
cd lane_det
mkdir build && cd build
cmake ..
make
./detect
```

#### 5. ROS 节点运行

```bash
cd catkin_lane_det
catkin_make
source devel/setup.bash
rosrun lane_det_pkg lane_det_node
```

### 数据集

本项目支持以下数据集，需自行下载：

- [CULane](https://xingangpan.github.io/projects/CULane.html)
- [TuSimple](https://github.com/TuSimple/tusimple-benchmark/issues/3)
- [LLAMAS](https://unsupervised-llamas.com/llamas/)

下载后将数据集放置到 `CLRNet/data/` 目录下，或通过配置文件修改 `dataset_path`。

### 核心特性

- **端到端训练**：支持 CULane / TuSimple / LLAMAS 多数据集
- **NMS 后处理**：基于车道线距离的自定义 NMS
- **样条插值**：平滑车道线曲线输出
- **多模态融合**：`lane_det` 支持图像车道线检测 + 点云地面分割 + 相机反投影到世界坐标
- **ROS 集成**：支持订阅图像话题并发布检测结果

### 许可证

MIT License
