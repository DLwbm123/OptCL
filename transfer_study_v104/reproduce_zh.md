# 复现与数据分离

本目录使用 [v56 的项目布局](../cifar100_official_v56/reproduce_zh.md)中相同的 ResNet-18 权重和 CIFAR-100 train 链接，不打开图像 test 文件。新增两个同级目录。一个是本仓库的 `response_control`，另一个为运行机上不发布的 `resources_v104`。

## 独立资源

- 仅使用 [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B/tree/8faed761d45a263340a0528343f099c05c9a4323) 的 Apache 2.0 版本。将模型卡中的权重文件 `model.safetensors`、本地分词器所需文件、配置和许可证放在资源目录。程序关闭动态远程代码、本地目录以外的下载、缓存推理与遥测。原模型 1,543,714,304 个冻结参数，低秩因子另加 311,296 个参数。
- 使用 Larson 等人发表的 [An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction](https://aclanthology.org/D19-1131/) 的 [CLINC150 训练文件](https://huggingface.co/datasets/clinc/clinc_oos/tree/155b9c710419136e17307b80d0a13e68cd46b4ec/plus)。数据集标记为 [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)。在有 PyArrow 和 requests 的环境运行 `python -B prepare.py > ../resources_v104/records.json`。该程序保留训练分区中的范围内意图，去除首尾空白并重编号，遇到重复文本会停止。不要把输出放入 Git。
- 仅保留汇总指标、分组计数、代码和代号规则。公开仓库不包含模型、训练文本、适配器或梯度记忆。没有把旧样本回放进训练损失。代码中的低秩因子跨任务共享，词表与嵌入权重保持绑定。

## 验证与运行

在运行机的 PyTorch 2.7.1、Transformers 4.51.3、NumPy 与 SciPy 上先以 CPU 运行 `response_control/check.py` 和本目录的 `check.py`。前者的 120 个对偶对照中，和独立原问题的最大归一化目标差约 2.39×10⁻⁸。44 次实写更新的累计有符号作用与直接重算偏差约 1.21×10⁻⁸。后者只用人工 token 对照完整词表前向和末位前向、右填充、反传、冻结参数与因子重置。词表有 150 个互异代号，真实提示最长 45 token。该版本 Transformers 提示 SDPA 不支持滑动窗口。本配置关闭滑动窗口，配置长度为 131,072，实际短序列用普通因果注意力。

数据准备后，使用 [v56 限时入口](../cifar100_official_v56/start.sh) 指定相同的 BASE、缓存和数值环境。以独立训练目录为工作目录运行 `python -u run.py`。保留当前脚本、清单及代码的相对路径。每个任务在文件系统内原子替换聚合记录。重新启动只跳过完整十任务轨迹，未完成的轨迹从相同的初始点重跑。使用原始首次启动时间计算总预算。

所有轨迹结束后将训练目录内的 JSON 复制到本目录的 `results`，再用 `python -B analyze.py`。复算只需要 NumPy 和 SciPy，并不依赖模型或训练集。
