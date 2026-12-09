# Dynamic Peer V1 — 真机前审查补丁 / 2026-12-09

## 当前状态
本包基于用户上传的实际源码快照。51 个归档工程文件（另有清单），40 个 Python 文件全部通过语法编译，原始 SHA-256 一致。补丁修改 7 个当前动态工程文件，未改变固定抓取工程、底层驱动、相机标定数值、运动配置或夹爪参数。未启动 ROS、未仿真、未执行运动，未做 ROS 运行时接口验证。

### 只在无硬件期间执行的安装
解压本包，进入解压目录：

```bash
python3 apply_patch.py
python3 apply_patch.py --apply
cd ~/openmanipulator-x-dynamic-grasp-v1
python3 -m dynamic_task.dynamic_peer_final
```

默认第一条命令只检查 SHA-256 和语法；第二条才写入 7 个文件。任何已审查源码与上传基线不匹配时停止，不覆盖。安装前自动将七个原始文件备份至 `review_backups/pre_real_review_<时间>/`。不要在运行实机控制器时安装。若报 SOURCE CHANGED 或 BASE DEPENDENCY CHANGED，请保留当前文件并发回日志，不要强制覆盖。

### 修订
- 局部 IK 改为近端笛卡尔分段求解（4/2/1mm候选），保留关节分支和单段步长限制，增加前进方向检查；对碰撞采样批量提交、全部通过才放行，保持0.003rad采样间隔。
- 全局与局部执行复用旧版被动电机与控制器状态字段，检查通信、扭矩、错误、关节反馈、跟踪误差和夹爪位置。动作结束/取消后检查实测关节位置是否稳定；软件检查不替代硬件急停。
- 目标丢失/ID变化、动作失败及未确认停止时不得继续阶段；增加最新候选时间检查；规划候选原子写入，失败明确非零退出。
- 统一入口支持 plan/transit/follow/align/grasp/lift 分阶段验收，默认 real + plan 也不发运动指令；修复可能存在的重复订阅；合爪使用一致的原始几何并检查已有实时校正门限；提起前再次核对反馈。

## 硬件恢复后才执行
所有终端先执行：

```bash
cd ~/openmanipulator-x-dynamic-grasp-v1
source env.sh
echo "$ROS_DOMAIN_ID"  # 必须为 201
```

**前提：倒挂机械臂有可靠机械支撑，急停有效，夹持/掉落区域隔离，无人员进入运动包络，不同时启动另一个串口驱动。支撑物实际边界、其他障碍物、相机外参和 TCP 必须与 MoveIt 场景核对。当前 `fixed_support` 是以目标附近为中心的 300×300×40mm 近似箱体，不是完整实测场景。若不一致，先修正真实碰撞模型，不运行任何运动测试。**

1. 根据实际接线、已知电机 ID 11–15，确认串口只被一个驱动使用。机械支撑可靠且旧串口进程关闭时，先用旧代码 `python3 peer/hardware/prepare_peer.py` 只读检查。如果必须重新进行 torque-off 准备，核对实际夹爪开口和标定，再使用原版 `--prepare --measured-gap-mm` 加实测毫米数；不猜测数据、不跳过提示。`grasp_hardware_recovery.launch.py` 要求新生成的 `diagnostics/peer_preflight.json`（180秒内）。
2. T1 原版硬件启动（在原版准备成功后）：`ros2 launch ./peer/hardware/grasp_hardware_recovery.launch.py`。T2 原版控制器激活：`python3 peer/hardware/activate.py`。T3 `ros2 launch ./peer/launch/moveit_fixed.launch.py`。仅在真实场景允许时，复用旧版夹爪打开和 HOME 恢复流程。不要重复运行硬件驱动。
3. T4 原版已经成功的15Hz RGB-D配置：

```bash
ros2 launch realsense2_camera rs_launch.py enable_color:=true enable_depth:=true enable_sync:=true align_depth.enable:=true rgb_camera.color_profile:=640x480x15 depth_module.depth_profile:=640x480x15 enable_infra1:=false enable_infra2:=false pointcloud.enable:=false
```

4. T5 `python3 -u vision/run_nodes/publish_calibrated_camera_tf.py`；T6 `bash integration/start_vision_15hz.sh`；T7：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -u -m dynamic_task.live_geometry_surface_v2 --ros-args -r /dynamic_grasp/geometry:=/dynamic_grasp/geometry_surface_test
```

确认实际目标、支撑面、相机与机械臂坐标，不能仅以几何输出 VALID 作为物理场景正确的证明。

### T8 验收入口
首次仅运行无运动预检：

```bash
PEER_FINAL_EXECUTE=1 python3 -u -m dynamic_task.dynamic_peer_final --real --through plan
```

需要看到新候选轨迹生成、重新定时的全局轨迹碰撞检查及 `REAL PLAN AND TRANSIT PREFLIGHT = PASS; MOTION REQUESTS = 0`。保留完整日志。

后续按实机结果逐级选择 `--through transit`（只到预抓取）、`--through align`（静止目标对准，不合爪）、`--through follow`（在预抓取位置附近跟踪15秒，不合爪）、`--through grasp`（对准后合爪，不提起）、`--through lift`（完整抓取和人工确认提起）。每次都会重新规划；不得将上一次的计划直接用于新场景。每阶段通过后先停止并检查当前机械臂姿态、夹爪和障碍物，按已验证的安全恢复流程准备下一次，不自动返回 HOME，不自动复位，不连续运行所有阶段。运动中的目标必须由安全的固定装置或隔离设备移动，不要用手伸入机械臂工作区域。首次先验证静止目标的 transit 和 align，之后才尝试 follow；真实连续跟踪能力以实测误差、运动指令频率和取消频率评价。`FOLLOW WINDOW COMPLETE` 只表示窗口结束，不代表跟踪通过。

### 尚待实机解决的问题
- 局部执行仍是逐段零速起停，且等待 Action 完成与关节稳定；目前不是已验证的10Hz连续运动控制。不能由10Hz感知直接推导实际追踪速度。当前运动配置 transit 0.16rad/s、approach 0.15rad/s、acceleration 0.25rad/s² 保持不变。
- 原版2mm稳定条件相对于2.48mm RMS静态噪声可能过严，需用对准时的实测日志诊断；不在无真实观测条件下盲目放宽合爪和碰撞门限。合爪目前要求目标稳定，不是持续移动中拦截抓取。
- `peer_planner_core.prepare_execution` 的0.025rad/s密集采样时长不是实际执行速度；返回原始轨迹供独立 retime，不需要改为极低速执行。基于已归档真实路径进行纯数学 retime 的结果：transit 12.186s、approach 5.700s（未含启动延时、控制器等待及停稳时间），不代表实机测时，也不是当前局部接近总耗时。
- 真实固定支撑边界、其他障碍物、校准、指尖安全间隙、JTC 插值/反馈、取消实际制动、夹持及载物提起均需实机验证。保留人工 CARRY 和 LIFT 确认。出现 STOP NOT VERIFIED、任何硬件异常或无法确认停止，使用现场安全停止措施并禁止自动重试；不得在人员未隔离时继续发运动指令。
- 上传包不含整个 Git 工作树、编译产物或运行环境。没有在用户 WSL 写入、提交或推送 GitHub；先应用并核对补丁，再归档实际工程。
