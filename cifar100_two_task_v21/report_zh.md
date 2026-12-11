# CIFAR-100 两任务类增量快速实验

同一 50+50 类别划分、两个顺序、一个初始化种子。100 类单头 Adam 的旧任务准确率从 80.98% 下降到 0.58%，平均遗忘 80.40 个百分点。谱预算通过预定开发筛查。

|顺序|方法|切换旧任务 %|第 1 轮旧任务 %|第 5 轮旧任务 %|末轮旧任务 %|遗忘 pp|末轮新任务 %|新任务轮均 %|末轮两任务均值 %|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|A→B|Adam|81.08|0.64|0.64|0.80|80.28|80.76|78.03|40.78|
|A→B|硬投影|81.08|69.48|2.76|0.12|80.96|68.88|42.71|34.50|
|A→B|20% 谱预算|81.08|2.20|3.32|3.24|77.84|80.36|77.52|41.80|
|B→A|Adam|80.88|1.28|0.52|0.36|80.52|81.60|79.24|40.98|
|B→A|硬投影|80.88|74.04|1.48|0.36|80.52|72.28|46.56|36.32|
|B→A|20% 谱预算|80.88|3.00|2.12|2.04|78.84|81.08|79.02|41.56|

|方法|旧任务最终 %|新任务最终 %|两任务最终均值 %|比 Adam 旧任务差 pp|比 Adam 新任务差 pp|
|---|---:|---:|---:|---:|---:|
|Adam|0.58|81.18|40.88|+0.00|+0.00|
|硬投影|0.24|70.58|35.41|-0.34|-10.60|
|20% 谱预算|2.64|80.72|41.68|+2.06|-0.46|

## 区分任务间竞争与旧类内部辨别

两个诊断均在同一旧任务 decision 集和同一模型输出上计算。50 选 1 使用真实任务身份，仅用于定位错误。跨任务比例为所有旧输入中，100 类预测落入新 50 类的比例。不同类的排序、输出标度和偏置都可能造成这种现象。

|顺序|方法|切换时旧 50 选 1 %|末轮旧 50 选 1 %|末轮旧 100 选 1 %|旧样本判为新类 %|执行投影步 / 第二阶段总步|
|---|---|---:|---:|---:|---:|---:|
|A→B|Adam|81.08|46.00|0.80|99.20|0/2640|
|A→B|硬投影|81.08|7.72|0.12|99.80|2640/2640|
|A→B|20% 谱预算|81.08|50.80|3.24|96.60|2610/2640|
|B→A|Adam|80.88|50.12|0.36|99.64|0/2640|
|B→A|硬投影|80.88|7.60|0.36|99.32|2640/2640|
|B→A|20% 谱预算|80.88|54.32|2.04|97.80|2600/2640|

两个任务的标签互不重叠，第二任务训练只见新类，100 类交叉熵仍包含旧类。此前 PACS 是共享标签的域增量。比较两组遗忘可以衡量这两个具体设置的难度差，无法将差异单独归给图像数据集、标签空间或训练配置。两种顺序和三个分支都使用开发留出集，官方测试集未读取。单一划分和种子没有独立重复。

见 [冻结协议](protocol.md) 和 [逐轮原始数据](results/)。

**A 组的 50 个细类**

pine_tree, chimpanzee, palm_tree, caterpillar, forest, leopard, mouse, crocodile, tulip, sea, baby, couch, cockroach, oak_tree, streetcar, worm, mushroom, plate, beaver, wolf, wardrobe, house, cup, squirrel, beetle, pear, spider, crab, skyscraper, snake, kangaroo, apple, telephone, man, bowl, dinosaur, rose, lobster, castle, keyboard, trout, lamp, tractor, bed, road, aquarium_fish, whale, table, porcupine, bear

**B 组的 50 个细类**

sweet_pepper, turtle, chair, television, lion, shark, flatfish, skunk, cloud, willow_tree, rocket, camel, motorcycle, otter, plain, bottle, poppy, elephant, seal, can, lizard, sunflower, ray, fox, dolphin, pickup_truck, shrew, tiger, woman, orchid, mountain, bee, train, boy, tank, lawn_mower, clock, cattle, girl, possum, maple_tree, bridge, orange, butterfly, bus, raccoon, hamster, rabbit, snail, bicycle
