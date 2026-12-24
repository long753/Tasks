# 变更记录

## V4 泛化增强（旧 V3 检查点不再兼容）

- 语言条件改为 MiniLM 逐词 token 序列（带 padding 掩码），与视觉、本体 token 经 2 层融合后由动作流交叉注意力按掩码读取，避免 "on"/"next to" 等介词在均值池化中被淹没。
- 视觉网格由 4×4 改为 7×7（DINOv3 14×14 patch 精确 2×2 池化），每视角 49 个 token。
- 训练增强：主视角随机平移 ±8 px（历史帧与未来目标一致，腕部视角不变）；归一化本体状态加 σ=0.02 噪声，并以 0.2 概率遮盖整个本体 token。
- 学习率 500 步线性预热后余弦衰减至 0.1 倍（作用于全部参数组），默认训练 12000 步。
- `bash scripts/train/train_v4_spatial_b32_3090.sh` 使用 GPU 6、7 各 16 条（全局 batch 32）训练 Spatial 12000 步，保留 6000 步与最终检查点，支持续训。
- 修复多卡联合训练 LIBERO 全部 40 个任务时，数据加载进程因 `too many fds` 无法启动的问题。
- `bash scripts/eval/eval_full_libero.sh` 批量评测 V4 全任务 50k 至 10k 检查点，跳过已完成的套件；加 `--dry-run` 可预览待评测清单。

## `src` 模块精简与 V3 单一架构整理

- 移除历史兼容包袱（V1/V2 旧版 `WAM`、10Hz `cadence` 动作合并拆分、`joint_views` 联合补丁编码），`src/task_wam/` 收敛为 5 个顶层模块：`encoders.py`、`flow.py`、`model.py`、`data.py`、`policy.py`（总代码量减半至 ~680 行），公开数据读取与归一化接口。
- `serve_wam.py` 与评测进度条 `progress.py` 归位至 `scripts/eval/`，同步精简训练、评测与离线诊断脚本。

## V3 多跨度联合训练

- `scripts/train/train.py` 默认使用独立双视角视觉编码（`joint_views: false`）与 384 维、8 层的 Generation Expert：干净观测条件经融合后通过独立交叉注意力提供给流匹配主干，未来视觉增加独立线性输入/输出投影（解耦 `vision_dim=256` 与 `width=384`），训练时联合预测未来 12 步主相机特征、4 步腕部特征（权重各 0.15）和 8 步动作（权重 1.0）。轨迹末尾仅使用有效标签。
- 静态和动态评测对 V3 只生成动作；V1/V2 检查点仍可评测，不能用于 V3 续训。训练日志分别记录三个分支的损失和仅采样动作的验证误差。
- `bash scripts/train/train_v3_spatial_3090.sh` 仅训练静态 Spatial，GPU 5、6、7 各 32 条。最多 4500 步，每 500 步保留检查点；每次启动约 55 分钟后提前保存退出，预留收尾时间，整次限时一小时。支持 `--dry-run` 和 `last.pt` 续训。
- `bash scripts/train/train_v3_spatial_b32_3090.sh` 使用 GPU 6、7 各 16 条（全局 batch 32），训练 Spatial 至 20000 步，保留 10000 步与最终检查点（`outputs/v3_spatial_b32/`），支持从 `last.pt` 续训。

## 视觉编码器诊断

- `bash scripts/eval/diagnose_encoder.sh` 对比原始 DINOv3 与 40k、90k、100k 编码器投影前后的状态解码、时间连续性和 Top-5 检索，结果保存在 `outputs/encoder_diagnostics/`。

## 离线模型诊断

- `scripts/eval/diagnose.py --checkpoint <模型>` 对比双视角特征、训练与验证损失、真实与预测子目标的动作误差。`bash scripts/eval/diagnose_all.sh` 批量评估静态 LIBERO 检查点，结果保存到模型目录下的 `diagnostics/`。

## 静态 LIBERO 40 任务

- `bash scripts/train/train_libero40_3090.sh` 从头训练 100k 步，默认双卡、全局 batch 32。每 10k 步保留完整检查点，重启从 `last.pt` 续训。

## Spatial 混合微调

- 服务器训练默认使用 GPU 5、6，保持全局 batch 32。用 `GPU=5` 切换为单卡，混合阶段每卡静态和动态样本各半。
- 动态示范使用观测后的下一条动作，末帧仍用于未来图像监督。原始数据与静态示范不变。
- `bash scripts/train/train_mixed_spatial_3090.sh` 直接从已有的静态 Spatial 20k 检查点混合微调 3k 步，已有混合检查点时自动续训。`bash scripts/eval/eval_mixed_spatial.sh` 分别评测静态、动态零延迟及动态实测延迟。

## Spatial 原始动作训练

- 静态和动态示范均按每行一个 20 Hz 控制步训练，视频按原时间戳读取。历史间隔 100 ms，预测 8 步（400 ms），每次执行两条原始指令再规划。
- `bash scripts/train/train_spatial.sh` 本地默认 batch size 4、2 个数据加载进程，按静态 30k 步、动态 10k 步顺序训练，重启自动续训。
- `bash scripts/train/train_spatial_3090.sh` 在 zju3090 的 `chenlong` 容器中使用 GPU 7、batch size 16，静态训练 30k 步后动态微调 10k 步。支持断点续训，旧 10 Hz 检查点仍按原方式评测。

## 轨迹末段监督

- 静态和动态训练保留每条示范的最后几步。未来图像最多取到原始末帧，补齐的动作不参与注意力、训练损失和验证误差。

## Spatial 时序融合与动作频率

- 两路图像与本体状态分别用门控注意力融合过去四帧，再结合任务文本，供世界模型与动作专家共享。
- `bash scripts/train/train_spatial.sh` 按数据标注统一到 10 Hz，预测 800 ms 后的视觉特征和 8 步动作。评测时每步拆为两条 20 Hz 控制指令，旧检查点沿用原节奏。
- `bash scripts/train/resume_dynamic_5k.sh` 从动态 Spatial 10k 检查点续训至 15k，单独保存到 `dynamic_15k/`，保留原模型。

## 2026-12-15：静态评测

- 静态评测与示范回放使用和动态评测一致的总进度条，显示当前任务、回合、累计成功率和预计剩余时间。

## 2026-12-15：Spatial 两阶段训练

- `bash scripts/train/train_spatial.sh` 先训练静态 Spatial 20k 步，再迁移权重到动态 Spatial 微调 10k 步。两阶段独立保存、支持续训；切换数据集时使用目标训练集的归一化统计量。

## 2026-12-15：动态示范数据

- `uv run scripts/prepare_dynamic.py` 将 `pi05_raw` 整理为项目可读的 `datasets/lerobot_libero_dynamic`，按指令匹配静态任务编号，核对评测 ID 和双视角帧数。视频使用相对链接，需保留原始目录。

## 2026-12-15：历史观测

- 训练默认使用当前及前三次双视角观测和本体状态（`--history-length 4 --history-stride 2`），`--temporal-lr` 单独设置时序模块学习率。用 `--init-from` 从单帧模型微调，`--history-length 1` 保留单帧训练。
- 静态和动态评测按回合缓存历史特征，旧检查点仍按单帧推理。

## 2026-12-15：LIBERO-Dynamic 评测

- `scripts/eval_dynamic.py` 用 `libero-dynamic` 环境（需 `openpi-client`）同步评测指定检查点，自动标定时延，支持按速度、运动类型与任务筛选，逐回合续测并保存成功率、物理诊断和可选双视角视频。
- 动态评测终端显示跨任务、速度的总进度条、累计成功率和预计剩余时间，续测时计入已完成回合。
- 动态评测每回合更新汇总、CSV、成功率图和可选的 `videos/`、`traces/`，临时文件保存在项目缓存中。中断后用原命令续测。

## 2026-12-12：LIBERO-Dynamic 预检

- `scripts/preflight_dynamic_configs.py` 默认对 L1 任务执行无渲染物理预检，支持物理载台，汇总通过和失败数；指定 `--camera-size` 可同时检查相机渲染。配置缺失或未匹配到任务时返回错误。

## 2026-12-08：World Model 离线评估

- `scripts/eval_world.py` 在检查点的留出轨迹上比较单次采样、采样均值和复制当前，保存逐窗口误差与分相机汇总。
- `tests/compare_world_goals.py` 用同一初始状态和动作噪声闭环对比三种子目标，输出配对成功率和双视角录像。
- `tests/eval_action_oracle.py` 从同一仿真初始状态筛选可成功重放的示范，按操作进度对齐真实未来帧，对照 Action Expert 使用真实子目标与 WM 单次采样的闭环成功率。
- `scripts/eval.py` 和闭环对照共用采样及环境重置；使用 `--output` 或 `--video-dir` 时保存逐回合结果和成功率汇总。
- WM 和 Action Expert 的默认共享宽度从 256 提至 384，DiT 深度与动作预测长度不变；旧权重续训仍需原配置。
- `tests/compare_action_experts.py` 在同一留出集上交换真实和生成的子目标，分开统计动作块前两步的平移、旋转和夹爪切换误差。
- 训练可从已有检查点分出冻结对照和视觉全量微调实验；正值 `--vision-lr` 启用 EMA 未来目标，评估从检查点恢复微调后的在线权重。
- `--world-context-fusion` 为 WM 增加一层条件 Transformer；可从旧检查点以零残差热启动，已微调的视觉与 EMA 权重会一起继承。

## 2026-12-07：切换到 LIBERO

- 移除 FourRoom 代码；`scripts/train.py` 直接读取本地 LeRobot v3 轨迹，只支持双 FM 联合训练。
- 双 FM 训练始终使用真实未来图像特征作为动作条件；闭环评估只使用模型生成的未来特征。
- 训练终端显示总步数、步速和预计剩余时间，续训时从检查点步数继续显示。
- 训练与验证指标同步写入 TensorBoard，事件文件保存在每个训练输出目录的 `tensorboard/` 下。
- LIBERO 评估和演示回放的录像并排显示第三人称和腕部视角。
- 训练可通过 `--task-index` 一次筛选多个任务，在同一个模型中联合训练。
- 训练完成后在输出目录保存 `loss_curves.png`，分别展示训练损失和两条分支的验证误差。
- `scripts/train_suites.sh` 顺序训练 LIBERO 的四个套件，并从各输出目录已有的 `last.pt` 续训。

## 2026-12-01：深度精简 `uv` 依赖并拆分 Action Expert

- 在 `src/jepa_wam/model.py` 中以纯 PyTorch `ViT` 替换 `transformers.ViTModel`（保留完全一致的参数键名与 `LayerNorm(eps=1e-12)`，兼容现有 `fourroom_lewm_vit.pt` 与 `last.pt`），并在 `src/stable_worldmodel/world.py` 移除 `rich` 导入。
- 从 `pyproject.toml` 移除 `torchvision`、`transformers`、`imageio[ffmpeg]`、`rich` 及 `dev` 组（`ruff`、`ty`），并更新 `uv.lock`（第三方包由 68 个降至 37 个）。
- 将 Action Expert 从 `src/jepa_wam/model.py` 拆分至独立模块 `src/model/action_expert.py`（提供 `ActionExpert.forward/loss/sample`，权重键名与原 `last.pt` 完全兼容），并在 `pyproject.toml` 注册 `model` 包。

## 2026-11-21：迁入单层 WAM 基线

- 从 `task_jepa` 迁入 `src/jepa_wam`、FourRoom 仿真依赖和训练、批量评估、单任务录像入口，保留模型、训练目标与评估协议。
- 独立配置放在 `config/fourroom.yaml`。使用 Python 3.11、`uv` 锁文件和 CUDA 12.8 版 PyTorch；不依赖旧工程或 Conda 环境运行。
- 复制现有 WAM `last.pt`，从 FourRoom LeWM 离线导出 ViT 初始化权重；未复制数据和历史输出。`.gitignore` 原样复制，`README.md` 留空。
- 按要求未执行训练、评估、冒烟测试或 Ruff/ty 检查。
