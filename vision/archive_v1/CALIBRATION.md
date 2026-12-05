# 相机标定历史记录

## 标定方式

RealSense RGB-D与机械臂末端对应点标定。
历史六点标定RMSE约2.52 mm。
历史独立验证误差约3.29 mm。

以上为历史报告数值，不代表当前安装精度。

## 历史静态TF

world -> camera_link

Translation:
[0.241857665, 0.024196824, 0.051485509]

Quaternion (xyzw):
[-0.011787341, 0.420904077, 0.036522415, 0.906292960]

world -> camera_color_optical_frame

Translation:
[0.240490733, 0.038758274, 0.051950796]

Quaternion (xyzw):
[0.679644886, -0.648041068, 0.226491795, -0.258509323]

## 相关源码

- run_nodes/calibrate_camera_world.py
- run_nodes/publish_calibrated_camera_tf.py

标定CSV来源见asset_provenance.txt。
如果从当前研发目录复制，仅视为候选历史副本，
需要历史哈希一致性证据确认其身份。

相机安装位置改变后必须重新验证外参。
