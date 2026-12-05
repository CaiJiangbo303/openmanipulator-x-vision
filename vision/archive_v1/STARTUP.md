# V1 历史启动流程

以下为历史运行记录，不是当前实机操作授权。

## 环境加载顺序

source /opt/ros/humble/setup.bash
source ~/openmanipulator-x-vision/real_hw_ws/install/setup.bash
source ~/openmanipulator-x-vision/vision_ws/install/setup.bash

export ROS_DOMAIN_ID=189
export PYTHONPATH="$HOME/manipulator-x/grasp_ws/src/manipulator_grasp:$PYTHONPATH"

## 历史启动入口

1. RealSense及视觉：start_mode.sh realsense
2. 硬件：open_manipulator_x_bringup hardware.launch.py
3. 初始化抬臂至工作姿态
4. 相机TF：run_nodes/publish_calibrated_camera_tf.py
5. 连续跟踪：start_real_tracking.sh

历史hardware.launch.py参数：

- use_sim:=false
- use_fake_hardware:=false
- port_name:=/dev/ttyUSB0
- start_rviz:=false
- startup_pose:=none
- disable_torque_at_init:=false

历史抬臂工作姿态记录（rad）：

joint1: -0.16567
joint2:  0.48353
joint3: -0.15680
joint4:  0.03682

## 跟踪入口的原有功能

- 加载ROS和两个工作空间
- 设置Domain 189
- 检查机械臂Action Server
- 检查RGB及Mask3D
- 检查或发布相机标定TF
- 启动real_visual_tracker_final.py

## 独立复现注意事项

原版脚本硬编码了openmanipulator-x-vision路径。
直接从-v1目录执行仍可能引用现有研发仓库。

必须先进行路径适配、独立构建及实机条件验收。
本次归档不修改历史脚本，不启动硬件。

历史启动脚本原文以Git Tag为准。
完整冷启动顺序及抬臂原始验收记录仍待补充。
