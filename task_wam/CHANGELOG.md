# 变更记录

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
