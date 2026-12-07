# HandsOn 床旁操作

患者坐在病床边，双臂机器人停靠在床旁桌对面。桌上有杯子和红盘。团队可以用这间病房布置导航展示；个人操作演示使用 HandsOn 的 `t25_place_cup_on_plate` 放杯任务、FastWAM 动作和本机 Isaac Sim 5.1。

## 首次还原

从新分支克隆后，进入床旁项目目录运行以下命令。源码与场景资源分别按固定 Git 版本和文件哈希核验。重放使用已保存的模型动作，不需要另起 FastWAM 服务。

```bash
git clone --branch v1 --single-branch https://github.com/QuincyQAQ/HandsOn-FastWAM-Reproduction.git
cd HandsOn-FastWAM-Reproduction/HandsOn-Bedside
python3 restore_handson.py
python3 scene/restore_assets.py
```

分支直接提供场景组合层、工作站的无损压缩文件、图片、视频与实验回执。还原脚本从固定版本的 HandsOn 和 Isaac Lab 获取运行文件，按清单取回 NVIDIA 的医院与人物资产。执行渲染和回放需要装有 Isaac Sim 5.1 的 Python 环境；设置 `HANDSON_SIM_PYTHON` 为该解释器的绝对路径，或将环境放在仓库根目录的 `.venvs/handson-sim`。本机沿用已有环境时可在上面两条 Python 命令之后运行：

```bash
export HANDSON_SIM_PYTHON="$HOME/code/Robotics/.venvs/handson-sim/bin/python"
```

## 病房场景

在 Isaac Sim 5.1 的 **File → Open** 中打开 [bedside-face-to-face.usda](scene/bedside-face-to-face.usda)。视口选 `/World/FaceToFace` 可从侧面同时看到病床、桌子和机器人，选 `/World/LayoutTop` 可从正上方核对相对位置。

[面对面全景](scene/previews/FaceToFace.png) · [俯视图](scene/previews/LayoutTop.png)

HandsOn 原工作站使用 ROKAE AR5 双臂和 Wuji 灵巧手。独立病房里的轮式底盘由本项目用两个驱动轮和脚轮搭建，双臂的外观随车移动，场景相机固定。放杯回合使用 HandsOn 原版可控双臂，底盘仅作停靠外观。导航与操作交接尚待接入。[HandsOn 资产说明](https://github.com/TsinghuaC3I/HandsOn/blob/e357cb500709857bb92d86e22c4577af2118eb22/README.md#default-rendering)

换回原桌后，底盘在独立病房前进 23.62 厘米、倒车 22.95 厘米、原地左转 27.24°。这些动作期间，桌面视觉边界与碰撞边界的位移均为零。[新版底盘与桌面位姿记录](outputs/face-to-face-native-table-base-drive.json)

在本项目根目录可用同一台机器上的仿真环境重新渲染这两个机位。

```bash
bash HandsOn/run_handson_sim.sh "$PWD/scene/render_previews.py"
```

## 放杯任务

原桌版本的完整回合存放在 `outputs/t25-native-table-final`。本机回放原录像 seed 0 的 161 条 FastWAM 指令后，HandsOn 在第 161 步判定放杯成功，奖励为 1。各相机图像和物理状态均在病房里重新生成。[床旁全景录像](outputs/t25-native-table-final/bedside.mp4) · [杯盘近景录像](outputs/t25-native-table-final/task-detail.mp4) · [原录像与病房首帧对照](outputs/t25-native-table-final/tabletop-comparison.jpg) · [与原回合逐步核对](outputs/t25-native-table-final/TABLE_COMPARISON.json)

运行入口位于 [bedside_action](bedside_action)。动作演示使用 HandsOn 自己的可控机械臂、刚体杯盘和任务成功判据；病房提供可见的病床、患者和停靠底盘。该演示中患者保持坐姿，底盘保持停靠。

机器人按照原任务以 30 Hz 接收控制指令，主相机和两只腕部相机观察当前场景。另有床旁全景和杯盘近景供人观看。同一任务的原生物理保持一致，更换布景会改变相机拍到的内容。患者在本次操作回合中只参与画面展示。

在项目根目录执行下面的命令，可以按原录像的采样质量（32 次/像素）和帧间隔（16 个控制步）回放 seed 0。物理控制频率仍为 30 Hz。每次运行使用新的输出目录。

```bash
bash HandsOn/run_handson_sim.sh "$PWD/bedside_action/run.py" --replay --record-stride 16 --samples-per-pixel 32 \
  --output "$PWD/outputs/t25-replay-$(date +%Y%m%d-%H%M%S)"
```

五个视角同时录制时，本机 RTX 3070 以默认的每像素 32 次采样渲染较慢。只想快速预览时可附加 `--samples-per-pixel 4 --record-stride 8`，以较少的 RTX 采样和录像帧换取速度。

若有已启动的 HandsOn FastWAM 推理服务，可以用 `--policy-url` 取代 `--replay`。在线模式根据当时的相机观测和机器人状态重新请求动作。两个模式均由同一原生任务判断结果。

```bash
bash HandsOn/run_handson_sim.sh "$PWD/bedside_action/run.py" \
  --policy-url "${FASTWAM_URL:?请设置为运行中的推理服务地址}" \
  --output "$PWD/outputs/t25-live-$(date +%Y%m%d-%H%M%S)"
```

本次接入面对面病房的操作任务是放杯。其他原始桌面任务仍可从 [HandsOn 单任务入口](../overlay/run_fastwam_task.sh) 选择，使用各自原有的场景与任务配置。

放杯回合直接加载原任务的 160 × 80 厘米桌面、碰撞面和木纹材质。seed 0 的桌面高 91.74 厘米。主相机首帧中的桌面远边与原录像仅差 1 像素。病房背景与照明会改变模型收到的图像，在线成功率需另行评估。迁移其他任务时使用各自的原始操作空间，例如开门任务要求前方无桌。[放杯桌面定义](https://github.com/TsinghuaC3I/HandsOn/blob/e357cb500709857bb92d86e22c4577af2118eb22/handson/handson/sim/envs/xmls/t25_place_cup_on_plate_scene.xml) · [画面测量](outputs/t25-native-table-final/TABLE_RGB_AUDIT.json) · [开门场景配置](https://github.com/TsinghuaC3I/HandsOn/blob/e357cb500709857bb92d86e22c4577af2118eb22/configs/multi_task/t17_open_latched_door.yaml)

## 源码与资产

运行使用官方 HandsOn 提交 `e357cb5`、Isaac Lab 提交 `37ddf62` 和本仓库 `1d42d40` 的运行补丁。[源码核验清单](runtime/restore.json) · [场景资产与哈希](scene/assets-manifest.json) · [上游声明](../NOTICE) · [机械臂与灵巧手的来源与许可](scene/licenses)
