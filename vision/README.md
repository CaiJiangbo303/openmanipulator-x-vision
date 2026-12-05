# OpenManipulator-X Vision V1

第一代倒挂式OpenManipulator-X实机视觉跟踪系统。

本仓库是独立的历史稳定基线，
与后续开放词表视觉研发仓库分离。

## Baseline

- Commit: 4482430
- Tag: real-vision-tracking-v0.1

## 核心功能

RealSense RGB-D + YOLO11s + SAM2 + Mask3D
+ Real-time Visual Tracking + Arm IK

历史成果：固定高度XY实机连续视觉跟踪。

## 项目目录

- real_hw_ws：真实硬件工作空间
- vision_ws：视觉功能包工作空间
- run_nodes：执行器及运行脚本
- archive_v1：历史技术档案

## 技术档案

- [环境与依赖](archive_v1/ENVIRONMENT.md)
- [历史启动流程](archive_v1/STARTUP.md)
- [系统架构](archive_v1/ARCHITECTURE.md)
- [相机标定](archive_v1/CALIBRATION.md)
- [历史实机成果](archive_v1/VALIDATION.md)
- [完整源码清单](archive_v1/source_files.txt)

## 归档原则

保留原始Git Tag及核心源码。
不将后续实验环境视为V1历史环境。
未经独立复现验收，不宣称当前可以直接实机运行。
