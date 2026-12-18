# Task WAM

本项目为一个 JEPA-Based WAM，使用 LIBERO 数据集训练一个端侧的轻量 WAM 模型。(现有实现主要是针对 Fourroom 设计的，现在我是计划把他用在机器人操作上面)

## 目录

- `config`：参数设置
- `scripts`：训练、测试脚本
- `src`：代码的核心实现程序
- `datasets/`、`models/`、`outputs/`：本地数据、权重和运行结果，不纳入 Git


## 数据集

- `lerobot_libero`: LeRobot 格式的 LIBERO 数据集
- `libero_pro`: 原始 LIBERO 数据集
- `libero_pro2.0_eval`: 原始 LIBERO-Pro2.0-Eval 数据集
- `libero_pro2.0_train`: 原始 LIBERO-Pro2.0-Train 数据集，后面需要转换成 LeRobot Datasets 3.0 版本
- `libero_dynamic`：

```bash
uv run hf download rsj2003/libero-dynamic-strict-nonbenchmark-1800 \
    --repo-type dataset \
    --local-dir datasets/libero_dynamic \
    --max-workers 2
```

## 模型训练
训练指令：
```bash
uv run --locked scripts/train.py \
  --task-index 30 31 32 33 34 35 36 37 38 39 \
  --world-context-fusion \
  --device cuda --steps 20000 --batch-size 4 --workers 2 \
  --lr 1e-4 --vision-lr 3e-6 --ema-momentum 0.996 \
  --output outputs/train_spatial_jepa_wm_fusion_s20000_b4
```

libero 任务说明：
- libero-long: 0-9
- libero-goal: 10-19
- libero-object:20-29
- libero-spatial:30-39


## 模型测试
测试指令：
```bash
uv run --locked scripts/eval/eval.py \
  --checkpoint outputs/train_full_gated_s100k_b32/step_10000.pt \
  --suite libero_spatial --episodes 5 \
  --video-dir outputs/train_full_gated_s100k_b32/eval_step_10000/spatial
```

libero-dynamic 测试：
```bash
uv run --locked scripts/eval/eval_dynamic.py \
  --checkpoint outputs/train_gated_spatial_20hz_s20k_ft10k_b32/mixed/last.pt \
  --suite libero_spatial \
  --levels l1 \
  --speeds 0.03 \
  --replan-steps 2 \
  --save-videos \
  --output outputs/train_gated_spatial_20hz_s20k_ft10k_b32/mixed/eval_dynamic
```

## 实验项目
**实验一： Vision Encoder 选择**
实验结果：`outputs/compare_encoder`

对比模型：
- DINOv3-ViT-B
- DINOv3-ViT-L
- DINOv3-ViT-S
- DINOv3-ViT-S+
- 标准 ViT 重零训练


**实验二：JEPA 的消融实验**
实验结果：`outputs/compare_jepa`


**实验三：模型 Scalling 测评**
实验结果：`outputs/train_full_gated_s100k_b32`


**实验四：libero-dynamic 测试**
测试模型：
