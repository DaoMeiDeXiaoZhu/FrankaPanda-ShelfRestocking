# V-JEPA 超市补货 · Panda 轻量版

本包用于从源码复现六商品 MuJoCo 采集流程。保留 Panda、双指夹爪、全局与腕部 A 相机、商品网格和贴图、IK、1,440 条冻结计划、动作回放、质检以及 V-JEPA 训练和评测脚本。模型与贴图都是普通文件，解压后无需链接到原电脑。未包含示范轨迹、权重、视觉特征缓存、实验输出、VLA-JEPA、上游示例、Git 历史和虚拟环境。

## 三视角采集演示

[五段视频与动作时间说明](07_数采演示/README.md)  ·  [直接看六商品混合补货](https://daomeidexiaozhu.github.io/Panda-ShelfRestocking/#05)  ·  [录制脚本](01_仿真与数采/franka_emika_panda/ik_expert_v2/record_views.py)

五段视频分别演示 1、2、3、4、6 件商品的采集过程，从开始抓取到最后收臂均为原速。画面仅标注三个同步视角，左侧为“第三视角”，右上为“机械臂视角”，右下为“桌面视角”。视频可直接播放，无需安装 Python。

[![Panda 扶正横倒商品并上架](07_数采演示/混合补货预览.webp)](https://daomeidexiaozhu.github.io/Panda-ShelfRestocking/#05)

**[▶ 在线播放全部演示](https://daomeidexiaozhu.github.io/Panda-ShelfRestocking/)** · [单件上架](https://daomeidexiaozhu.github.io/Panda-ShelfRestocking/#01) · [双件扶正](https://daomeidexiaozhu.github.io/Panda-ShelfRestocking/#02) · [三件混合](https://daomeidexiaozhu.github.io/Panda-ShelfRestocking/#03) · [四件扶正](https://daomeidexiaozhu.github.io/Panda-ShelfRestocking/#04) · [六商品补货](https://daomeidexiaozhu.github.io/Panda-ShelfRestocking/#05)

视频由逆运动学专家脚本按采集计划生成，展示数据采集过程。V-JEPA 策略表现需使用训练权重另行评估。

## 六商品模型

[六商品 v2 场景](01_仿真与数采/franka_emika_panda/supermarket_panda_v2.xml) 加载[碰撞定义](01_仿真与数采/franka_emika_panda/drink_geometry/assets_v2.xml)和 [90 个优化碰撞网格](01_仿真与数采/franka_emika_panda/drink_geometry/meshes/)。[外观模型与贴图](01_仿真与数采/franka_emika_panda/user_drinks/)每款各有一个 OBJ 与 PNG，均已包含在包内。

|商品|外观文件名|v2 碰撞网格前缀|网格数|
|---|---|---|---:|
|可口可乐|`cola_gz`|`col_cola_`|10|
|雪碧|`sprite_gz`|`col_sprite_`|7|
|脉动|`md_mgptkw`|`col_mizone_`|25|
|红牛|`redbull`|`col_redbull_`|11|
|营养快线|`yykx`|`col_yykx_`|25|
|Costa 咖啡|`costa_btwlqrc`|`col_costa_`|12|

## 安装与自检

建议使用 Linux 和 Python 3.10。系统需要提供 FFmpeg 的 libx264rgb 和 libx264 编码器、EGL/OpenGL 驱动。交互式预览需要桌面环境和中文字体，建议安装 fonts-noto-cjk。下面的命令都从解压后的项目根目录运行。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -B 数采自检.py
```

[自检](数采自检.py)核对全量计划，在内存里回放 19 号场景，再到临时目录完成一次 IK、HDF5 记录、双相机渲染与逐帧解码校验。退出时自动清理样本。无需 PyTorch、CUDA 工具包或神经网络权重，不会启动批量采集或训练。

有图形桌面时，用 `bash 打开MuJoCo采集预览.sh` 查看场景。空格暂停，方向键切换，W 切换相机，Esc 退出。预览没有数据输出。

## 采集与回放

脚本目录为 `01_仿真与数采/franka_emika_panda/ik_expert_v2`，先读[流程与质检说明](01_仿真与数采/franka_emika_panda/ik_expert_v2/README.md)。路径按目录结构解析。请保留两个仿真子目录，Panda 仍调用 ufactory_xarm7 中的三个公共 Python 模块。

|阶段|脚本及操作|
|---|---|
|验证计划|运行 `sampling_plan.py`，冻结清单涵盖 728 种状态和 5,040 件商品。仅保留旧计划的种子及校验用场景描述。|
|试采|运行 `collect_pilot.py` 采集 120 场。有失败时按原种子使用 `--replan`。试采完成后用 `convert_actions.py` 生成兼容的独立动作文件。|
|全量计划|先执行 `collect_full.py copy`，再用 `collect_full.py simulate` 处理其余 1,320 场。失败项用 `replan_full.py` 在原布局重试。依次运行 `collect_full.py render` 和 `collect_full.py finalize`。|
|验收|使用 `check_coverage_full.py`、`replay_full.py`、`audit_full.py` 及 `report_full.py`。这些脚本需要已完成的数据。|

## 可选训练与辅助工具

[训练依赖](requirements-train.txt)适用于 Panda 主线 V-JEPA 代码。先为显卡驱动安装匹配的 PyTorch 与 torchvision，然后执行 `python -m pip install -r requirements-train.txt`。无需安装上游仓库的完整依赖。小样本训练配置沿用原 RTX 5090 实验，需另备视觉权重 `05_检查点/vjepa2-ac-vitg.pt` 和对应采集数据，先运行 `02_训练与评估/panda_fm_pilot/data.py` 建立特征缓存。策略推理还需匹配的策略权重。详见[训练条件](02_训练与评估/panda_fm_pilot/README.md)。历史评测说明中的输出路径需在重跑后生成。

仅绘制训练或评测图时额外安装 matplotlib。仅重新构建碰撞模型时额外安装 trimesh。已包含构建完成的几何文件，日常采集无需这两项。开源组件版本和许可在 06_开源代码 下。
