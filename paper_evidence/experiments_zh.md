# OptCL 实验清单

[v161 系列总结](v161_zh.md) · [相对 Adam 的六组结果](assessment_zh.md) · [一页四方正式表](shuffled/comparison.pdf) · [不同类序下的 Adam 对照](orders_zh.md) · [同一批旧图能保住多少](retention_zh.md) · [理论与实现](../response_optimizer/algorithm_zh.md) · [二阶统计的局限](moment_limit/README.md)

按研究问题整理，编号沿用仓库版本。多版复用相同流、模型或统计，一版往往包含多个实验。目录数不能当作实验次数、独立样本数或论文主表数量。

截至北京时间 2026 年 12 月 14 日 15:13，清单共 134 条版本记录，含仅列独立协议的 v54。[v151 至 v154 的累计旋转研究](boundary_zh.md)、[v155 的旧判别方向](../transfer_memory_v155/report_zh.md)、[v156 的按需纠偏](../transfer_residual_v156/report_zh.md)、[v157 的迁移验证](../transfer_consensus_v157/report_zh.md)及其[等幅复核](../transfer_matched_v157b/report_zh.md)、[v158 的旧教师约束](../transfer_exchange_v158/report_zh.md)及其[纠错补验](../transfer_recovery_v158b/report_zh.md)和[整数求解核查](../transfer_integer_v158c/report_zh.md)，以及 [v159 的直接边界约束](../transfer_boundary_v159/report_zh.md)及其[净错误补验](../transfer_signed_v159b/report_zh.md)、[联合求解](../transfer_joint_v159c/report_zh.md)、[独立复核](../transfer_confirm_v159d/report_zh.md)、[同流优化器比较](../transfer_compare_v159e/report_zh.md)与 [v160 的新旧竞争方向](../transfer_competition_v160/report_zh.md)及其[独立复核](../transfer_replication_v160b/report_zh.md)、[一致性限幅与重算](../transfer_stable_v160c/report_zh.md)、[教师分解](../transfer_evidence_v160d/report_zh.md)、[反复重算的独立复核](../transfer_repeat_v160e/report_zh.md)、[v161 的旧方向收益下限](../transfer_reserve_v161/report_zh.md)、[固定旋转角度](../transfer_path_v161b/report_zh.md)、[新类序复核](../transfer_confirm_v161c/report_zh.md)、[逆序逐位置改向](../transfer_backward_v161d/report_zh.md)、[逆序共同下降复核](../transfer_recheck_v161e/report_zh.md)共覆盖一百二十组类序与种子，均为开发实验。

|研究问题|版本记录数|主要结果|
|---|---:|---|
|CIFAR-100 正式对照|3|[无回放](../cifar100_official_v56/report_zh.md)和 [EWC](../cifar100_combinations_v103/report_zh.md) 的两个读出均由 OptCL 领先，DER++ 原始头由 Adam 领先|
|CIFAR-100 两任务开发|12|[逐类约束](../cifar100_classwise_v32/report_zh.md)提升旧组 5.13 个点，新组低 0.28 个点|
|十任务更新与分类器|29|[固定比例和临时部署](../cifar100_controls_v69/report_zh.md)需要分开比较，在线求解的独立收益尚未证实|
|十任务漂移与竞争|16|[逐层改善](../cifar100_fidelity_v96/report_zh.md)和[整网目标改善](../cifar100_tangent_v100/report_zh.md)都可能伴随实际分类退步|
|图像方法近期机制与效率|9|[压缩与分块](../cifar100_workspace_v118/report_zh.md)通过，漂移、动量及[完整入口特征](../cifar100_information_v128/report_zh.md)未通过性能或诊断要求|
|PACS 两域|14|[Photo 与 Sketch 双向开发](../pacs_directed_v88/report_zh.md)未达到进入四域主表的要求|
|跨模型与低秩微调|37|[跨模型补偿](../transfer_direction_v131/report_zh.md)、[动态曲率估计](../transfer_curvature_v133/report_zh.md)未通过。[累积谱实验](../transfer_spectrum_v134/report_zh.md)仅有八对满足学习程度匹配条件。[固定谱旋转](../transfer_rotation_v135/report_zh.md)仅当前旧梯度通过方向要求。[仅用新样本选向](../transfer_margin_v137/report_zh.md)平均减少遗忘 2.29 点，未通过联合要求。[在线旋转](../transfer_joint_v140/report_zh.md)约束了训练线性项，未能稳定兼顾新旧成绩。[累计响应](dynamics_zh.md)分开了历史矩的延续和重算梯度的反馈|
|最初的受控研究|13|[二维联合回归](../validation_v12/results/summary.md)提高验证通过率，[完整矩阵](../rco_operator_v15/README.md)未超过同信息的曲率对照|

## 正式测试

三版合计 258 条十任务流，包括 240 条实际训练和 18 条冻结表征轨迹，共 1,440,000 次梯度更新。四方主表用其中 96 条，另有消融、诊断和固定类序重复。不同读出复用同一批轨迹。首个组合类序曾提前看过一次，随后单独锁定 Adam。无回放正式实验按要求从 GPU 5 迁至 GPU 0，保留完整轨迹和原计时。[执行记录](../cifar100_official_v56/report_zh.md)

|记录|做了什么或得到什么结果|
|---|---|
|[v56](../cifar100_official_v56/report_zh.md)|完整无回放十任务主试验，12 个新类序与固定类序 6 次重复分报|
|[v102](../cifar100_combinations_v102/report_zh.md)|EWC 和 DER++，Muon、FOGO、OptCL 三方，36 条十任务训练|
|[v103](../cifar100_combinations_v103/report_zh.md)|独立补跑 Adam 的 12 条十任务训练，并与前 36 条合表|

## 图像主线最近的机制与效率实验

均为原训练文件内的开发或核对。相同轨迹的重建和内存复核不增加独立性能样本。

|记录|做了什么或得到什么结果|
|---|---|
|[v110](../cifar100_storage_v110/report_zh.md)|临时部署的额外备份减少 95.46%，末组仍落后原始 Adam|
|[v111](../cifar100_storage_confirmation_v111/report_zh.md)|六个新类序通过存储复核，同时暴露了训练工作区开销|
|[v112](../cifar100_deploy_v112/report_zh.md)|27 次同时降低两项训练误差，27 次降低统一开发准确率|
|[v118](../cifar100_workspace_v118/report_zh.md)|可逆写入的训练峰值回到未压缩水平|
|[v120](../cifar100_drift_check_v120/report_zh.md)|旧矩测不到本轮旧特征的共同移动|
|[v121](../cifar100_shift_v121/report_zh.md)|漂移修正后，旧新误差同时下降的 22 次中旧类准确率仍下降 10 次。最终 AP 仅升 0.05 个点|
|[v122](../cifar100_momentum_v122/report_zh.md)|撤回参数后，旧动量贡献了下一轮同向位移的约三分之一|
|[v124](../cifar100_state_v124/report_zh.md)|实际投影 Adam 一阶状态，改动量减少，AP 相对原方案低 0.03 个点，原始头低 0.80 个点|
|[v128](../cifar100_information_v128/report_zh.md)|给出完整旧特征并用新图估计平均移动，旧类准确率变化方向只命中 8/23，逐图改变识别 F1 为 0.057|

## 跨模型与大模型开发

使用 CIFAR-100 与 CLINC150 的训练文件。后者是 Qwen2.5-1.5B 的 LoRA 意图代号预测。v126 仅在语言端做机制拆分。v130、v131 另含分割和策略梯度，只检查两任务末端的一次写回。v132 重演 v131 的非零写回，不增加独立样本。

|记录|做了什么或得到什么结果|
|---|---|
|[v104](../transfer_study_v104/report_zh.md)|历史梯度量化，ResNet-18 和 Qwen2.5-1.5B 的联合开发检查未通过|
|[v106](../transfer_study_v106/report_zh.md)|固定秩求解与事后截断，54 次旧组改善均伴随新组下降|
|[v108](../transfer_study_v108/report_zh.md)|双侧投影，早期改善未延续到两个模型的终点|
|[v114](../transfer_study_v114/report_zh.md)|逐例余量保护与真实学习。一次数值中断已恢复，保留首次计时|
|[v116](../transfer_study_v116/report_zh.md)|保持梯度内积和步长上界，累计约束损害后续实际学习|
|[v126](../transfer_geometry_v126/report_zh.md)|分离与历史输入无关的 LoRA 输出限制，恢复了新学习，仍未改善旧意图保持|
|[v130](../transfer_pilot_v130/report_zh.md)|ResNet-18、DeiT、Qwen LoRA、U-Net 和策略网络共享同一补偿求解器。仅 ResNet-18 通过，固定回撤量后五项旧分都下降|
|[v131](../transfer_direction_v131/report_zh.md)|两组新配对。旧梯度预测补偿方向命中 19/40，能量代价命中 30/40。五类模型均未通过性能要求|
|[v132](../transfer_attribution_v132/report_zh.md)|逐条复核八次非零补偿，比较旧训练梯度、开发梯度、求导位置、类别竞争和有限步长的影响|
|[v133](../transfer_curvature_v133/report_zh.md)|64 组受控问题与六条真实训练流。144 个主探针上动态估计的平衡准确率 73.10%，低于固定梯度的 74.54%|
|[v134](../transfer_spectrum_v134/report_zh.md)|Adam、Muon、FOGO 的 18 条两任务流和 54 个终点干预。分散累积谱后图像旧分 12/12 上升，新分 10/12 下降。Qwen 上 FOGO 首任务未学会|
|[v135](../transfer_rotation_v135/report_zh.md)|18 条重演，648 次固定奇异值干预。当前旧梯度双侧旋转在 16 条有效轨迹上旧分平均提高 9.41 个点，新分下降 3.15 个点。边界信号未通过方向判据|
|[v136](../transfer_guard_v136/report_zh.md)|新样本上的教师目标加交叉熵保护，旧分 +1.13、新分 −0.21 个点。32 次选角中 12 次退回原点|
|[v137](../transfer_margin_v137/report_zh.md)|改用分类余量梯度，旧分 +2.29、新分 −0.18 个点。ResNet 旧分增益不足，两条 Qwen 新分下降超过 1 点|
|[v138](../transfer_online_v138/report_zh.md)|训练中六次校正，旧分 +1.07、新分 +1.17 个点。旧分未超过仅在终点旋转|
|[v139](../transfer_step_v139/report_zh.md)|逐步旋转单步矩阵。2,160 次更新满足新任务一阶约束，旧分 +2.72、新分 −2.37 个点，三条新分超限|
|[v140](../transfer_joint_v140/report_zh.md)|四条新图像流额外保护完整二十类。最差新分降幅从 7.40 缩小到 1.20 个点，旧分从 +2.25 变为 −0.25 个点|
|[v141](../transfer_state_v141/report_zh.md)|固定历史权重、替换第一矩和第二矩，终点间距相对自然漂移的中位数 0.774。切点预测远期误差仍有 0.842|
|[v142](../transfer_feedback_v142/report_zh.md)|共享梯度副本分离反馈。终点反馈与历史矩直接作用范数比中位数 8.84。刷新两条轨迹后五步误差 0.120 降至 0.084|
|[v143](../transfer_observe_v143/report_zh.md)|每五步一次额外反传无法恢复对照路径，全局漂移误差 0.892、最近一块误差 0.734|
|[v144](../transfer_transport_v144/report_zh.md)|旋转新增位移，联合写回权重与第一矩。旧分 +1.24、新分 −1.27，五步前瞻未稳定胜过当前步|
|[v145](../transfer_impulse_v145/report_zh.md)|单步联合动作的五步响应。共享未来梯度时九条都通过，重算梯度时只有三条通过，微小干预对精度敏感|
|[v146](../transfer_release_v146/report_zh.md)|新批次触发撤回权重和第一矩，旧分 +0.85、新分 −0.61 个点，未超过固定停转|
|[v147](../transfer_history_v147/report_zh.md)|九条流沿历史方向的回退量都降低，平均降 10.83%。旧分 +1.82、新分 −0.41，未证明真实方向优于保持奇异值的符号对照|
|[v148](../transfer_balance_v148/report_zh.md)|保持响应改动量和两项弦坐标评分，九条流中七条选择样本风险下降、四条独立面板风险下降，终点旧分 −0.40、新分 −0.02|
|[v149](../transfer_scale_v149/report_zh.md)|重演 v148，比对 27 个位置。十度累计位移的即时改动长度中位比为 408 倍。分组归因显示旧收益与新代价受组间竞争影响|
|[v150](../transfer_pressure_v150/report_zh.md)|九条新种子的终点干预。全局线性对照旧分 +2.99、新分 −0.49，三条新分跌超 1 点。主方案仅一条写入，未通过|
|[v151](../transfer_boundary_v151/report_zh.md)|在累计旋转中限制原本正确的新样本余量损失，旧组内提高 1.16 点，新分下降 1.13 点。额外旧条件约束未改善实际成绩|
|[v152](../transfer_ranking_v152/report_zh.md)|重演 v151。九条新旧排序均改善，平均 AUC +0.53 点。统一偏移足以复现相近的平均旧分涨幅|
|[v153](../transfer_profile_v153/report_zh.md)|在新种子上消去辅助损失的共同偏移，旧分 +0.20、新分 +1.09。另复核 v151，两个批次均有四条新任务超限|
|[v154](../transfer_cone_v154/report_zh.md)|按可达到的下降量联合选向，旧分 +3.57、新分 +0.63。两条 DeiT 分别在组内和组间失分，单列旧开发输入的离线诊断|
|[v155](../transfer_memory_v155/report_zh.md)|用类别梯度低秩汇总和累计位移估计旧方向，旧组内 +1.16、旧完整 +2.10、新完整 +0.42。均分九条都升，组内和跨组保护仍有失败|
|[v156](../transfer_residual_v156/report_zh.md)|只纠正预测受损的分量，旧分 +3.84、新分 −0.06、均分 +1.89。宽松探索判据通过，记忆和双边界保护的独立作用仍不明确|
|[v157](../transfer_consensus_v157/report_zh.md)|新样本互评校准的两批均分 +1.57、+1.37。另做[独立等幅复核](../transfer_matched_v157b/report_zh.md)，逐平面取低值可改善新跨组，旧完整收益有代价|
|[v158](../transfer_exchange_v158/report_zh.md)|全网旧教师收益约束满足 18/18，均分相对普通训练 +1.46 点。相对直接平均，少纠错超过少翻错，D 新跨组 −0.17 点。[独立纠错补验](../transfer_recovery_v158b/report_zh.md)纠正率与翻错率同时增加。[整数核查](../transfer_integer_v158c/report_zh.md)的双约束方案相对直接平均提高 0.33 点，原方案跨三轮相对逐平面保护仅多 0.006 点|
|[v160](../transfer_competition_v160/report_zh.md)|在新读出行出现后，用压缩类统计重建旧对新竞争方向，做双侧矩阵旋转。36 条旧类序复演的 gate 4/4 通过，视觉均分 68.24%，FOGO 65.45%。相对 v159d 旧分 +4.41、新分 −0.82 点。同预算仅教师对照也有明显收益。[12 组新类序复核](../transfer_replication_v160b/report_zh.md)上，v160 的视觉旧分相对 v159d +3.31、均分 +0.70 点。新分比 FOGO 高 5.14 点，但比 v159d 低 1.90 点。[一致性限幅与重算](../transfer_stable_v160c/report_zh.md)分别体现新分和旧分的收益，主方案相对 v160 的视觉新分 +0.65 点。[教师分解](../transfer_evidence_v160d/report_zh.md)显示，移除旧组总量保护后旧跨组错误多 5.27 点。[反复重算的独立复核](../transfer_repeat_v160e/report_zh.md)在另外 12 组上的视觉均分 73.99%，比 Adam 高 4.73 点，新分低 4.09 点。比 FOGO 均分高 4.07 点，遗忘差区间含零|
|[v159](../transfer_boundary_v159/report_zh.md)|直接约束两条分类分差的方案在四轮 90 条配对上相对 v158c 旧分 +0.020、新分 +0.062、均分 +0.041。[净错误上界](../transfer_signed_v159b/report_zh.md)与[教师联合求解](../transfer_joint_v159c/report_zh.md)的探索性信号在[36 条独立复核](../transfer_confirm_v159d/report_zh.md)中未重复，放宽 gate 4/4 通过，相对 v158c 旧分 +0.191、新分 −0.120。[72 条新增参照](../transfer_compare_v159e/report_zh.md)中，v159d 视觉均分较 Muon +1.34、较 FOGO +1.00 点，但旧分比 FOGO 低 6.85 点。Qwen 落后 Muon 2.14 点，FOGO 语言配置首任务零分|
|[v161](../transfer_reserve_v161/report_zh.md)|保留压缩旧竞争风险与教师的局部下降量，在当前样本上保护同流 Adam 的组内与对外分差。视觉均分 72.12%，原 v160e 为 73.99%。新分追回 67.4%，保留抗遗忘收益 52.0%。放宽 gate 四批通过。[固定旋转角度](../transfer_path_v161b/report_zh.md)主方案旧分升 0.78 点、新分降 0.16 点，相对分差对照两项均值上升。[新类序复核](../transfer_confirm_v161c/report_zh.md)相对 v160e 视觉旧分 +0.93、新分 +0.38、均分 +0.65 点，九组同升。[逆序逐位置改向](../transfer_backward_v161d/report_zh.md)主方案新分 +1.64 点、旧分 −0.34 点，额外分配旧代理余量未显示独立贡献。[逆序共同下降复核](../transfer_recheck_v161e/report_zh.md)视觉旧分提高 0.93 点，新分提高 0.71 点，7/12 组两项同升。|

## PACS 两域开发和确认

Photo 与 Sketch 在相同七个类别上双向切换。四域 EWC 与 DER++ 正式表的门槛未通过，未启动。最近一次两域开发 v88 的 AP 是 94.59% 对 FOGO 的 94.27%，AF 是 5.39 对 5.17 个百分点。

|记录|做了什么或得到什么结果|
|---|---|
|[v16](../pacs_gate_v16/results/summary.md)|Photo 与 Sketch 双向，24 条校准和 48 条独立确认均已完成，确认未通过|
|[v17](../pacs_attribution_v17/results/report.md)|六个共同旧域检查点，42 条续训分解目标、强度和学习率|
|[v18](../pacs_projection_v18/results/report.md)|同六个检查点，2.5×10⁻⁵ 的完整投影续训|
|[v19](../pacs_margin_v19/report_zh.md)|未压缩的全网分类余量梯度，相对等学习率 Adam 的旧域终点低 0.50 个点|
|[v20](../pacs_spectral_v20/report_zh.md)|全层谱加权累计响应预算，六对旧域终点低于 Adam 0.49 个点|
|[v50](../pacs_response_v50/report_zh.md)|共享分类头的两域迁移未通过|
|[v59](../pacs_motion_v59/report_zh.md)|滚动参考点恢复了大部分新域学习，仍未达标|
|[v63](../pacs_carry_v63/report_zh.md)|补回未实现分数没有保住两域性能|
|[v66](../pacs_overlap_v66/report_zh.md)|只看旧域支持上的可回归部分，低估了共享更新代价|
|[v70](../pacs_joint_v70/report_zh.md)|联合补偿过于依赖对旧域漂移的估计|
|[v77](../pacs_shadow_v77/report_zh.md)|允许训练参数自由学习后旧域保持较好，新域仍受部署限制|
|[v79](../pacs_relative_v79/report_zh.md)|归一化改善了新域终点，按未舍入数值仍未通过|
|[v83](../pacs_realized_v83/report_zh.md)|实际代价能校正，域间学习差距仍在|
|[v88](../pacs_directed_v88/report_zh.md)|方向性余量保护恢复了新域性能，却过于接近完整提议|

## CIFAR-100 两任务

早期改变过任务规模、分类头和损失设置。这些结果不能直接合并。v23 之后的主要约定是每任务十类，训练当前任务切片交叉熵，测试全体已见类。

|记录|做了什么或得到什么结果|
|---|---|
|[v21](../cifar100_two_task_v21/report_zh.md)|最初的 50 类加 50 类，单头和两个顺序|
|[v22](../cifar100_ten_per_task_v22/report_zh.md)|改为每任务十类，分离切换时的候选类别扩大效应|
|[v23](../cifar100_pycil_v23/report_zh.md)|与 PyCIL 的训练和推断方式对齐，新十行交叉熵，测试使用全部已见类|
|[v24](../cifar100_offset_v24/report_zh.md)|固定新类准确率时的旧类保持|
|[v25](../cifar100_competition_v25/report_zh.md)|混用两个模型时点的特征矩会误导新旧类判断|
|[v26](../cifar100_transport_v26/report_zh.md)|同时点判别恢复了部分新旧类区分，漂移补偿仍未通过|
|[v27](../cifar100_margin_v27/report_zh.md)|标准化余量对齐在六个新种子上的表现|
|[v28](../cifar100_repair_v28/report_zh.md)|在新、旧类别子空间之间分配骨干更新|
|[v29](../cifar100_online_v29/report_zh.md)|在线平均响应的保持与代价|
|[v30](../cifar100_dual_v30/report_zh.md)|当前交叉熵和跨组分数差各自保护了什么|
|[v31](../cifar100_risk_v31/report_zh.md)|按新旧组竞争风险加权的一阶约束|
|[v32](../cifar100_classwise_v32/report_zh.md)|逐类约束 Adam，六个新种子各两个顺序的旧组全部提高，平均 +5.13 个点|

## 十任务的更新、对照与读出

主要用每类 450 张训练、50 张开发。包含更新规则、读出、计算与固定日程对照。v54 仅给出实现与独立协议，结果沿同问题的 v61 核对。

|记录|做了什么或得到什么结果|
|---|---|
|[v33](../cifar100_stream_v33/report_zh.md)|两任务收益在十任务中减弱|
|[v34](../cifar100_feedback_v34/report_zh.md)|累计响应误差缩小，旧类准确率反而下降|
|[v35](../cifar100_transfer_v35/report_zh.md)|转移任务内输出能保住分类能力，仍输给固定特征上的联合回归|
|[v36](../cifar100_reference_v36/report_zh.md)|同协议预训练优化器参照|
|[v37](../cifar100_compensation_v37/report_zh.md)|只保当前任务的覆盖率会积累分数偏移|
|[v38](../cifar100_joint_v38/report_zh.md)|统一证据能避免逐个抬高新组，组内强制保序没有额外收益|
|[v39](../cifar100_innovation_v39/report_zh.md)|可转移响应决定共享更新比例|
|[v40](../cifar100_secant_v40/report_zh.md)|层间联合解的代理更优，实测依赖历史敏感性|
|[v41](../cifar100_schedule_v41/report_zh.md)|相同平均收缩量下的对照|
|[v42](../cifar100_support_v42/report_zh.md)|预测旧响应变好，分类表现没有同步改善|
|[v43](../cifar100_interval_v43/report_zh.md)|稀疏修正节省计算，尚未保住全过程优势|
|[v44](../cifar100_orders_v44/report_zh.md)|十任务六组开发确认只通过了部分条件|
|[v45](../cifar100_accounting_v45/report_zh.md)|优化器改变了遗忘的来源|
|[v46](../cifar100_competitive_v46/report_zh.md)|可行的局部约束没有转化为可靠的竞争保护|
|[v47](../cifar100_panel_v47/report_zh.md)|条件响应界通过数值核对，缩减面板损害新任务学习|
|[v48](../cifar100_contrast_v48/report_zh.md)|强化当前域的可分性加剧了后续竞争|
|[v49](../cifar100_readouts_v49/report_zh.md)|同一分类读出不能解释更新规则的全部差距|
|[v51](../cifar100_recompute_v51/report_zh.md)|保留全部当前样本，重算入口前缀|
|[v52](../cifar100_schedule_v52/report_zh.md)|显式日程复现了动态分层的大部分效果|
|[v53](../cifar100_residual_v53/report_zh.md)|消除批公共方向后，新组学习也下降|
|[v54](../cifar100_substrate_v54/protocol.md)|在同一 FOGO 提议下隔离响应修正，只有独立协议和实现。实际对照见 v61|
|[v55](../cifar100_exclusion_v55/report_zh.md)|降低旧样本上的新行能量，仍会牺牲原始头学习|
|[v57](../cifar100_floor_v57/report_zh.md)|直接给当期学习设置下限会过度放松长期更新|
|[v58](../cifar100_dual_v58/report_zh.md)|多次累积只解释了部分性能损失|
|[v60](../cifar100_repeat_v60/report_zh.md)|确定性更新使同种子复算和两个训练入口一致|
|[v61](../cifar100_matched_v61/report_zh.md)|对预训练 FOGO 提议做同一响应修正|
|[v62](../cifar100_transport_v62/report_zh.md)|历史坐标的旋转修正通过了单流筛查|
|[v64](../cifar100_frame_v64/report_zh.md)|训练时扣除旋转没有改善主要指标|
|[v65](../cifar100_replication_v65/report_zh.md)|六个新类序上，临时位移部分挽回新类学习，仍未达到末组要求|

## 十任务的漂移、竞争与整网响应

多项方法能改善所设计的训练代价，最终准确率和末组学习仍须按实测判定。

|记录|做了什么或得到什么结果|
|---|---|
|[v67](../cifar100_drift_v67/report_zh.md)|单靠当前训练图估计的坐标变化能预测部分旧输入漂移|
|[v68](../cifar100_orbit_v68/report_zh.md)|视角一致性降低了追加位移，但没有提高统一分类|
|[v69](../cifar100_controls_v69/report_zh.md)|两个实时决策在开发序列上同时略高于固定对照|
|[v71](../cifar100_history_v71/report_zh.md)|把上一轮和新增位移分开后，代理目标更好，精度增幅很小|
|[v72](../cifar100_deployment_v72/report_zh.md)|三段分配改善了九次最坏响应风险，未改善统一分类|
|[v73](../cifar100_transfer_v73/report_zh.md)|保留候选分类行能减小拟合残差，但不利于后续训练|
|[v76](../cifar100_invariance_v76/report_zh.md)|保住新类行和均值处分数，仍要付出旧组损失|
|[v81](../cifar100_strata_v81/report_zh.md)|每个历史组的响应代价都能单独限定，准确率没有相应提升|
|[v85](../cifar100_conflicts_v85/report_zh.md)|任何组偏置都至少留下 1,076 个竞争错误|
|[v86](../cifar100_rotation_v86/report_zh.md)|梯度的内积可以保持，准确率仍与未旋转方案持平|
|[v90](../cifar100_pairs_v90/report_zh.md)|保持各组内部不变的校正没有解决新增类竞争|
|[v92](../cifar100_lag_v92/report_zh.md)|未参与上一轮训练的输入预测漂移更准，末组却损失 2.8 pp|
|[v94](../cifar100_geometry_v94/report_zh.md)|调整历史类别对的代价只提高了 0.21 个百分点|
|[v96](../cifar100_fidelity_v96/report_zh.md)|逐层改善了类对比，完整网络只有 2/27 次改善|
|[v98](../cifar100_centers_v98/report_zh.md)|分类中心满足余量，百类准确率下降 20.53 个百分点|
|[v100](../cifar100_tangent_v100/report_zh.md)|整网判别目标 27 次都改善，最终准确率仍下降 0.96 个点|

## 最早的受控实验

从动量与噪声出发，逐步检验方向覆盖、学习时机和目标响应。使用解析模型、受控数据流或矩阵回归，指标与图像 AP 不通用。

|记录|做了什么或得到什么结果|
|---|---|
|[v02](../rco_noise_design/README.md)|最初的 RCO 噪声探针与动量监测器|
|[v03](../rco_gate_probe_v03/README.md)|门控校准和单次反向信息，秩一噪声暴露误报|
|[v04](../quadratic_v04/results.md)|变化二次目标上的单批门控、恢复速度和旧目标损失|
|[v05](../quadratic_v05/results.md)|三批确认，分别测试均值反向、噪声扩大和两者同时发生|
|[v07](../compatible_v07/results.md)|相容回归任务中的方向保护与真实敏感轴对照|
|[v08](../direction_v08/results.md)|历史方向的在线估计，分别检查覆盖与遗漏的方向|
|[v09](../observability_v09/results/summary.md)|分离可存方向数、观测到的信息及实际更新的作用|
|[v10](../matrix_v10/README.md)|隐藏边界矩阵回归，包含短任务与弱方向|
|[v11](../partial_v11/results/summary.md)|部分巩固与强弱方向学习的联合条件|
|[v12](../validation_v12/results/summary.md)|只换二维联合回归验证器，配对达标数由 4/64 提高到 44/64|
|[v13](../nomination_v13/results/summary.md)|联合回归提名在另 64 个种子上将达标数从 34 提高到 46|
|[v14](../acceptance_v14/results/summary.md)|目标响应验收在新配对中达到 54/64，仍低于 95% 要求|
|[v15](../rco_operator_v15/README.md)|完整矩阵、逐方向更新、风险约束和相容任务的单步对照|
