# RCO v0.2 统计核心与设计探针

先阅读 `RCO_v02_Design_zh.md`。这是下一版方法的设计和监测组件，**不是已经证明优于v0.1或已有优化器的成品**。

本轮保留的核心：利用原始EMA动量和一个标量，精确递推跨时间梯度一致性。该统计量在固定条件均值、异方差噪声下均值消偏。当前经验尺度/累积门控仍会在方差突变附近集中误报，原始结果没有删选。

## 运行

只需NumPy。验证环境为Python3.12.16、NumPy2.3.5，CPU。

```bash
python -m pip install -r requirements.txt
python -m unittest test_monitor.py -v
python verify_statistic.py
python probe.py --output results_reproduced.json
```

`verify_statistic.py`会写它的默认验证文件；如需保留原始文件，先复制目录。探针在本次环境约8秒，但速度不构成优化器运行时间比较。

## 监测接口

```python
from monitor import CrossTimeMonitor

detector = CrossTimeMonitor(beta=0.9, threshold=2.5)
# g是当前梯度；m是尚未纳入g的原始EMA；n是已观察的梯度数。
stats = detector.observe(g, m, n)
# 此后由外部按固定beta更新m，再按设计决定执行哪个参数步。
```

检测器不保存或修改任何参数规模向量，仅更新C、V、S三个标量。阈值2.5来自本轮校准，不能解释成置信水平；局部误报尚未过关，暂不推荐作为真实训练的默认干预规则。

完整证明见`math_derivation.md`，完整探针结果见`results.json`。探针没有改变被监测的动量，也没有训练神经网络。对原RCO的接入方案写在设计文档中，尚未实施完整集成。
