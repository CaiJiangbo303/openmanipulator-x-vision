# V1 系统架构

RealSense D435 RGB-D
    -> YOLO11s Detector
    -> Object Tracker
    -> SAM2 Instance Segmentation
    -> Mask3D Localization
    -> Camera-World TF
    -> Final Tracker
    -> Arm IK / interpolate
    -> ros2_control
    -> OpenManipulator-X

## 核心接口

Final输入：

- /object_localizer/detections_3d_mask
- /joint_states

Final输出：

- /arm_controller/follow_joint_trajectory

## 控制策略

- 固定末端Z与Pitch
- XY连续视觉伺服
- 10Hz滚动时域控制
- 自适应位置步长
- 目标位置滤波
- 学长仓库IK及插值方法

## 版本边界

Fast3D、状态管理器、预测器、可行性评估、
目标选择器和抓取桥接包在V1中已经存在，
但不是Final最终实机运动决策的直接输入。

V1尚未使用后续YOLOE开放词表、
Native Mask和V4安全监督候选架构。

完整源码文件以source_files.txt为准。
