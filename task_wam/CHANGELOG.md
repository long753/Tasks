# 变更记录

## 2026-12-01：深度精简 `uv` 依赖并拆分 Action Expert

- 在 `src/jepa_wam/model.py` 中以纯 PyTorch `ViT` 替换 `transformers.ViTModel`（保留完全一致的参数键名与 `LayerNorm(eps=1e-12)`，兼容现有 `fourroom_lewm_vit.pt` 与 `last.pt`），并在 `src/stable_worldmodel/world.py` 移除 `rich` 导入。
- 从 `pyproject.toml` 移除 `torchvision`、`transformers`、`imageio[ffmpeg]`、`rich` 及 `dev` 组（`ruff`、`ty`），并更新 `uv.lock`（第三方包由 68 个降至 37 个）。
- 将 Action Expert 从 `src/jepa_wam/model.py` 拆分至独立模块 `src/model/action_expert.py`（提供 `ActionExpert.forward/loss/sample`，权重键名与原 `last.pt` 完全兼容），并在 `pyproject.toml` 注册 `model` 包。

## 2026-11-21：迁入单层 WAM 基线

- 从 `task_jepa` 迁入 `src/jepa_wam`、FourRoom 仿真依赖和训练、批量评估、单任务录像入口，保留模型、训练目标与评估协议。
- 独立配置放在 `config/fourroom.yaml`。使用 Python 3.11、`uv` 锁文件和 CUDA 12.8 版 PyTorch；不依赖旧工程或 Conda 环境运行。
- 复制现有 WAM `last.pt`，从 FourRoom LeWM 离线导出 ViT 初始化权重；未复制数据和历史输出。`.gitignore` 原样复制，`README.md` 留空。
- 按要求未执行训练、评估、冒烟测试或 Ruff/ty 检查。
