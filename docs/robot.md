# 真机采集：Franka Panda

在真机上运行策略，操作员用 SpaceMouse 随时接管，整个过程录成一条连续轨迹。真机不回溯：没有"从某一帧重新开始"，接管只发生在运行中。

> **安全**：运行期间，操作员必须在场，硬件急停放在手边。下面的软件限制不能替代急停和现场防护。

## 1. 连接

```text
PC（平台：模型、SpaceMouse、两台相机） ──网线── 交换机 ──网线── NUC（控制机，实时内核） ──网线── Franka 控制柜
```

- PC 以 20 Hz 把末端增量发给 NUC；NUC 上的控制服务执行限制，再经 franky（libfranka）驱动机械臂和夹爪。
- NUC 与 Franka 之间是 1 kHz 实时通信，建议用 NUC 的独立网口直连控制柜，不与 PC 共用交换机。
- 相机接在 PC 上：第三视角默认 RealSense D435，腕部默认 D405。

| 机器 | 角色 | 命令 |
| --- | --- | --- |
| PC | `studio` + `robot`，接管设备见 `teleop` | `python envs/setup.py --role studio --role robot --family pi05` |
| NUC | `robot-server` | `python envs/setup.py --role robot-server` |

NUC 还需要手动完成：

1. 安装实时内核（PREEMPT_RT），把用户加入 realtime 组。franky 在非实时内核上会拒绝连接。
2. 按 Panda 的系统版本（在 Desk 中查看）安装 franky 2.1。系统 4.2.1 及以上用服务版本 5，4.0.0 及以上用 4，3.0.0 及以上用 3：

   ```bash
   conda run -n franka-control pip install franky-control==2.1.0 \
     --extra-index-url https://timschneider42.github.io/franky/whl/by-robot-server-version/5/
   ```

## 2. 配置

公共设置在 `configs/devices/franka.yaml`，PC 和 NUC 必须一致，不一致时拒绝连接。地址、口令和序列号写在两台机器各自的 `configs/devices/local/franka.yaml`（不提交），只写要覆盖的项：

```yaml
server:
  host: <NUC 在交换机一侧的地址>
  token: <两台机器相同的一段随机文本>
  robot_ip: <Franka 控制柜的地址，NUC 使用>
limits:
  workspace_min: [0.30, -0.30, 0.03]   # 按实际桌面填写，基座坐标系，单位 m
  workspace_max: [0.65, 0.30, 0.50]
```

**相机**：`cameras.agentview` 和 `cameras.wrist` 各自配置，可以换型号。

| 项 | 说明 |
| --- | --- |
| `model` | 型号，例如 `D435`、`D405`。启动时核对，两路接反会报错 |
| `serial` | 序列号；同型号有多台时才需要，写成带引号的文本 |
| `width`、`height`、`fps` | 采集分辨率和帧率 |
| `rotate_180` | 相机倒装时设为 `true` |
| `crop` | `[左, 上, 边长]`，按摆正后的画面计；空为居中正方形。最终缩放到 256×256 |
| `exposure` | 固定曝光（微秒）；空为自动曝光 |

**运动限制**（在 NUC 上对每条指令执行）：

| 项 | 默认 |
| --- | --- |
| 单步平移、转动 | 1.5 cm、0.05 rad（0.3 m/s、1 rad/s） |
| 目标与实测位姿的最大距离 | 4 cm、0.2 rad，防止接触时目标越推越远 |
| 工作空间 | `workspace_min`／`workspace_max`，只限制末端，不检查手臂其余部分的碰撞 |
| 看门狗 | 200 ms 没有指令即停用运动，机械臂停在当前目标 |

动作单位与仿真相同：±1 表示每步 5 cm 或 0.5 rad，超过限制的部分按原方向缩短。

**任务**：在 `configs/tasks/real_robot.yaml` 中登记，ID 以 `REAL::` 开头，写明名称和提示词。

## 3. 连接测试

在 NUC 上启动控制服务（见下一节第 1 步），在 PC 上启动平台，进入「工具」→「真机测试」。两项各自独立，只读取状态，不使能、不移动机械臂。「真机」页已连接时需要先断开。

| 测试 | 检查内容 |
| --- | --- |
| 机械臂连接 | 平台 → 控制服务：地址、口令、两台机器的配置是否一致，以及往返时间（超过 50 ms 的控制周期时提示）<br>控制服务 → 机械臂：停机原因、末端位置，以及是否在工作空间内<br>夹爪：状态和张开宽度 |
| 相机通信 | 两路同时打开约 2 秒：型号、序列号、USB 版本、实际帧率、最长画面间隔（超过 `max_age_ms` 时不通过），并显示策略看到的画面，用来核对方向和位置 |

## 4. 采集一条轨迹

1. 在 NUC 的仓库根目录启动控制服务：

   ```bash
   conda activate franka-control
   python -m studio.robot.server
   ```

2. 在 PC 上启动平台，进入「真机」页，点「连接」，检查两路画面的方向和位置。
3. 点「校准」并松开 SpaceMouse。没有校准好的接管设备时不能启动回合。
4. 需要时点「回初始位」：机械臂低速移动到初始关节角，并张开夹爪。途中点「停止」会减速停下；平台与 NUC 断开时同样停下。
5. 选择任务、模型、步数上限，点「准备回合」。模型加载期间机械臂不动。
6. 确认周围安全，点「开始运行」。
7. 运行中：

| 操作 | 效果 |
| --- | --- |
| 推动 SpaceMouse、按空格键、点「接管」 | 立即由人控制，策略正在进行的推理和剩余动作作废。夹爪保持原状态 |
| 松开 SpaceMouse | 机械臂停住，仍由人控制 |
| 「交还策略」 | 策略根据当前画面重新推理。手还压在 SpaceMouse 上时不会马上又被接管，回中后再推才接管 |
| 「成功结束」「失败结束」 | 结束并标记结果。成功由操作员判断 |
| 「停止」 | 结束，不标记成功 |

SpaceMouse 左键张开夹爪，右键闭合。每次推理期间机械臂停在当前目标。

机械臂因碰撞反射等原因停机时，回合以错误结束，已录的部分保留但不用于训练。排除原因后点「恢复」，机械臂不会自动运动。

## 5. 数据

真机记录与仿真记录放在一起，格式相同，可以在「数据集」「训练」中直接使用。差别：

- `platform: real`，每步的 `action_source` 为 `policy` 或 `human`，`handoff_steps` 记录每次交接。训练样本不跨交接点。
- `env_action` 是限制后实际执行的动作，`raw_action` 是策略或操作员的原始输出，`action_limited` 标出被限制的步。
- `time_seconds` 为标准 20 Hz 网格，推理等待不计入；真实时刻在 `wall_time_seconds`。另存实测关节角、目标位置和外力估计。
- 没有 `sim_state`。末端位姿换算到仿真的世界坐标系（`proprioception`），与仿真训练的模型输入一致。
- 成功时最后 5 步标为 `done`，来源记为操作员。

## 6. 不接硬件时

在本地配置中把 `driver` 和两路相机的 `driver` 设为 `mock`，然后在本机启动控制服务和平台，可以走完整个流程。录下的轨迹自动标为测试，不进入训练数据。仍需要一个校准好的 SpaceMouse。
