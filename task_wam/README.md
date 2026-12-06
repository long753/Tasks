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

## 模型架构
整个算法由如下几个模块构成：

**编码器：**
1. Image Encoder: 用于编码两个相机的信息，使用 ViT-Tiny 架构
2. Text Encoder: 用于编码任务，
3. State Encoder: 用于编码机器人关节状态，使用双层 MLP
4. Target Encoder: 用于编码 H 步后的两个相机的信息，使用 ViT-Tiny 架构

**模型：**
1. World Model:
2. Action Expert: