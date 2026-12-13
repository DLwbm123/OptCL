# 复核方法

进入本目录后，用 Python 3.10 或更高版本及标准库执行以下命令。

```bash
python3 -B analyze.py
python3 -B diagnose.py
```

第一项从 results 中的 worlds.json、六份 pair 文件及 [v130 配置](../transfer_pilot_v130/lock.json) 核对任务、种子、更新数、候选组合、受控精确性与状态大小，再复算 [判定](results/decision.json)。第二项只读探针汇总以解释符号变化，不新增通过条件。

- [主表](results/summary.csv) 中 main 为 144 个非径向方向与步长组合，模型名后依次为轨迹 1 至 6、半径、各方向，radial 单独列出。每条记录中 harmful 与 helpful 是实测旧损失上升和下降的数量，detect 为损害检出率，retain 为有益保留率，ba 是两者平均。空值表示缺少对应标签。误差包含不可辨的探针。不同模型的损失尺度不直接比较。
- [探针](results/probes.csv) 给出测试的实际损失差 truth 和限制到图像旧十类的 inside。语言模型两者相同。local 列为实际开发集起点的一阶导数，不能给训练端使用。seen 与 inside 两张表单独分析图像。模型代号 cnn、transformer、language 依次为 ResNet-18、DeiT-Tiny、Qwen2.5-1.5B LoRA。
- [受控数据](results/quadratic.csv) 每个场景含 64 个配对世界，每个 12 个有符号探针。原始标量保存在 worlds.json。模型的训练梯度、权重、输入均未上传。
- [符号变化](results/changes.csv) 的 corrected 与 lost 分别是从前者换到后者后改对和改错的次数。绝对值中位数按可辨探针计算。transport 是 dynamic 减 static，finite_term 是 static 减 fixed。
- [资源记录](results/costs.csv) 的 fp32_entry、guard、diagonal、lowrank、full 为字节，guard 是双份曲率状态且与 dynamic 共用，另需加入口参数。峰值为整个配对诊断的 PyTorch 分配峰值，单位 MiB。采样包含入口拷贝，收集与分解仅在 T1 末端做一次，transport 是计算当前斜率，predict_one 是重算 28 个探针均值及上限的平均耗时，单位秒，不能直接当作优化器每步额外开销。

## 重新执行训练

保留仓库目录结构，沿用 [v130 数据与初始化](../transfer_pilot_v130/reproduce_zh.md) 中的图像分类与意图识别资源、[原环境记录](results/environment.json)及相同离线加载选项。工作目录下 data 和 resources 分别链接到 v130 的同名目录，语言模型使用仓库同级实验共享的 resources_v104。无需分割数据。

[启动脚本](start.sh) 为原服务器配置，其他设备须按实际挂载、设备和解释器调整。在干净工作副本的本目录执行 `bash start.sh`，不要开启跳过断言的 Python 优化选项。若中断，保留已有完整文件和首次时钟，在相同协议下重新启动。退出码为零且六个 pair 文件、worlds.json、environment.json 均已生成后，在新副本内放入空 results 子目录，再复算。不得覆盖原始实验记录。
