# 面对面病房

`bedside-face-to-face.usda` 是这个场景的入口。患者坐在床沿，HandsOn 放杯任务的原版工作桌位于患者与机器人之间。默认相机是 `/World/FaceToFace`，正上方相机为 `/World/LayoutTop`。

[侧面全景](previews/FaceToFace.png) · [俯视图](previews/LayoutTop.png)

工作桌、杯子和盘子沿用 t25 原始录像 seed 0 的相对位姿。场景复用 `/World/Task/table` 的可见桌面和碰撞几何。两者实测均为 160 × 80 厘米，顶面离地 91.744 厘米，底盘前进、后退和转向期间桌面保持固定。[原始回合状态](../bedside_action/reference/STATE_CONTRACT.json) · [几何与底盘的 PhysX 测量](../outputs/face-to-face-native-table-base-drive.json)

病房预览中的轮式机器人由项目搭配的差速底盘与 HandsOn 工作站上身外观组成。独立场景支持底盘行驶，放杯动作在项目的 HandsOn 原生任务入口运行。底盘几何、轮轴、上身装配与左右轮速度换算见[底盘源代码](mobile_base.py)。[放杯入口](../bedside_action/run.py)

先完成[项目还原](../README.md#首次还原)，生成站体 USD 并准备引用的医院和人物资产。

## 在本机重拍

在 `HandsOn-Bedside` 根目录运行以下命令。脚本在 Isaac Sim 5.1 中打开本目录的 USD，使用上述两个相机生成 1440 × 810 PNG。它只渲染场景的初始状态。

```bash
bash HandsOn/run_handson_sim.sh "$PWD/scene/render_previews.py"
```

## 场景依赖

场景组合层保留原病房、坐姿患者、轮式底盘、HandsOn 双臂及桌面物体。NVIDIA 医院与人物 USD、纹理、HandsOn 导出的站体及其实际使用的材质都保存在本目录。USD 采用相对路径引用文件，材质模板 `OmniPBR.mdl` 由 Isaac Sim 自带。将整个 `scene` 目录放到另一台机器时，也可用安装了 Isaac Sim 5.1 的 Python 运行脚本，并用 `ISAACLAB_ROOT` 指定 Isaac Lab 2.3.2 的源码目录。
