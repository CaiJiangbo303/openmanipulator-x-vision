# V1 历史运行环境

历史基线：2026-11-23 至 2026-11-24
Commit: 4482430
Tag: real-vision-tracking-v0.1

## 系统环境

- Windows + WSL2 Ubuntu 22.04
- ROS 2 Humble
- Python 3.10.12
- AMD Ryzen 7 H 260，8核16线程
- NVIDIA RTX 5060 Laptop GPU
- GPU显存：8151 MiB
- Windows NVIDIA Driver：596.13
- WSL内存：7.4 GiB
- Swap：2 GiB
- 历史 ROS_DOMAIN_ID：189

## 历史 AI 依赖

- torch 2.14.1+cu130
- torch CUDA 13.0
- ultralytics 8.4.208
- onnxruntime 1.23.2
- YOLO11s
- SAM2.1 Hiera Small

系统Python和SAM2虚拟环境均曾验证CUDA可用。
ONNX Runtime历史Provider为CPU及Azure。

SAM2独立环境：
.venv-sam2/

## 硬件

- RealSense D435，RGB-D 30 FPS
- OpenManipulator-X，倒挂4自由度机械臂
- ros2_control：40 Hz
- 串口：/dev/ttyUSB0
- 波特率：1000000

## 外部依赖

- /opt/ros/humble
- real_hw_ws
- vision_ws
- 学长 manipulator-x 仓库
- grasp_ws/src/manipulator_grasp
- third_party/sam2

## 注意

snapshot目录是归档当天采集的环境，
不是2026-11-23的完整依赖锁定文件。

历史完整APT及Python依赖版本仍待核实。
历史DDS配置也不能仅凭当前环境推断。
