# 第一版固定抓取 + 学长夹爪移植（离线整合版）

项目：`~/openmanipulator-x-fixed-grasp-v1-peer`，Domain 195。原版固定抓取、Lite、V2、视觉 V1、学长项目的源码不写入。注意实体硬件共享，不能同时运行两个驱动；Drive Mode 是实体舵机 EEPROM 参数，不受 ROS Domain 隔离。

## 安装（不运动）

在全新 WSL 终端执行：
```
cd ~
tar -xzf /mnt/g/goggle/fixed_grasp_v1_peer.tar.gz
cd ~/openmanipulator-x-fixed-grasp-v1-peer
bash build_driver.sh
source env.sh
python3 auto_fixed_grasp.py --check
```
不覆盖已有同名目录；如已存在先改名备份。依赖原 V1 real_hw_ws 已安装的 ROS 包/SDK、ROS Humble、colcon。新 driver_ws 单独编译学长提供的两个驱动包。离线测试不代表 ROS 编译或实机验证通过。

## 上机准备（必须停止其他串口驱动）

倒挂机械臂需可靠机械支撑，先按原有安全方式停止旧驱动、断开/释放力矩；不要在悬空时切断力矩。先读取：
```
source env.sh
python3 hardware/prepare_peer.py
```
学长标定是 raw1425=0mm，raw2928=60mm；本机历史有 raw2928=70mm 的测量，**必须核实实际夹爪/安装及标定一致**，不一致则停止，不套用此映射。`--prepare` 需要传当前实测开口毫米值，并在确认端点一致、力矩关闭后执行。如果 Drive Mode 仍为5（时间型），不能直接用10/5。`--velocity-profile` 明确清除 bit2，保留方向位，属于 EEPROM 修改；用户必须知晓。学长的 Drive Mode 未有直接实测证据，这一选择是移植假设，不自动写入。
```
# 例如当前实测 50mm（请替换成真实测量值），仅在确认标定匹配时执行
python3 hardware/prepare_peer.py --prepare --measured-gap-mm 50 --velocity-profile
```
脚本保存原 Drive Mode、Goal Current、Profile Velocity/Acceleration、Watchdog 和位置到 diagnostics/bus_before_*.json，确认力矩关闭，写入 ID15 电流50、速度10/加速度5并同步目标位置；不会使能力矩。3分钟内启动：
```
ros2 launch ./hardware/grasp_hardware_recovery.launch.py
```
此启动将使能电机力矩，保持机械支撑直至实际状态稳定。新终端 source env.sh 后：
```
python3 hardware/activate.py
```
控制器实际启动后，再在独立终端 source env.sh 并执行：
```
ros2 launch ./launch/moveit_fixed.launch.py
```
保持原 V1 HOME、视觉外参、目标几何、轨迹算法、arm 速度配置 0.2/0.15/0.2。共同控制循环改为 50Hz，arm 控制器其他参数沿用本机安装的 bringup YAML；驱动更换可能影响机械臂运行表现。没有复用学长的无人机坐标系、相机外参或 arm 控制方案。

## 验收顺序

先确保空夹、工作区净空，单独测夹爪张开（50mm，沿用 V1 需求；60mm仅标定上限）：
```
python3 auto_fixed_grasp.py --gripper-test
```
若需要回 HOME，确保空夹且路径安全，再执行 V1 `--home-only`。完整 V1 流程（从 HOME 启动）：
```
python3 auto_fixed_grasp.py
```
保留原 V1 的抓取后 CARRY/EMPTY 现场确认与回 HOME 逻辑、独立 `--release`。学长实际 close_on_object 指令为 -0.010m（不是完全闭合 -0.021m），单次位置 action + 50 限流，允许正常堵转，依据实际开口/位移核验；并非仅接触即停，也不要求固定 RAW 2312。没有承诺已成功抓起物体。正常目标接触只在夹爪动作路径检测时允许，其他碰撞继续禁止。原 V1 关节到位、工作台碰撞、通信和硬件保护保留。未调整旧视觉阈值；如果仍报 BLUE OBJECT NOT FOUND，应按此前实机光照诊断处理。

## 回退

旧目录未修改。需停止新驱动、可靠支撑、确认全部力矩关闭，使用诊断备份和原版冷启动流程恢复 ID15 Drive Mode / RAM 参数，再启动旧驱动。不要仅切换 ROS Domain 就认为物理参数已恢复；如修改了 Drive Mode 必须恢复原值（旧版历史为5，以本次备份为准）。

## 限制

仅完成源代码整合和静态测试；此环境没有 ROS Humble / WSL 实机、不能编译或实机运行。学长夹爪校准与旧实测不一致是主要部署门槛。学长提供的证据是空夹开合标定，并非蓝色方块带载抓取证据。保留 V1 的人工持物确认，避免未经确认抬升。未将 Lite 后续补丁混入。
