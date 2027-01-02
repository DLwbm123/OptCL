# Office-Home 五组扩展已提前结束

2027 年 1 月 2 日在训练过程中调整研究范围，撤除 Office-Home 后续实验。[登记的 57 条](plan.json)中仅前 8 条完成、已按[原规则](records.py)校验。第 9 条在第四域内终止，后续 48 条未启动。新实验没有完成任意一颗种子的三序五组配对，不能作原先的机制检验、跨种子推断或新数据集确认。保留[已完成的两种子结果](../matrix_independent_v380/report_zh.md)，其中 ResponseAdam 的 AP 比连续 Adam 高 5.27 点，比原生 FOGO 低 1.01 点。

以下按原始行号披露新增的完整轨迹，均为种子 2。AP、首学、旧域和末域为百分数，AF 为百分点。唯一完整的五组比较中，ResponseAdam 比原生 FOGO 低 1.00 点 AP。看过这批结果后调整数据集范围，不据后续实验推断对全部数据集的优势。

|行号|域序|方法|AP|AF|首学|旧域终点|末域|
|---:|---:|---|---:|---:|---:|---:|---:|
|0|0|[sign](results/run-0.json)|65.36|20.88|79.22|57.79|88.08|
|1|0|[reset](results/run-1.json)|68.81|16.79|80.07|62.17|88.75|
|2|0|[response](results/run-2.json)|73.72|9.93|79.36|68.48|89.43|
|3|0|[continuous](results/run-3.json)|65.48|19.59|79.08|57.98|87.96|
|4|0|[fogo](results/run-4.json)|74.72|9.04|81.03|69.78|89.54|
|5|1|[reset](results/run-5.json)|69.47|13.51|79.26|65.36|81.79|
|6|1|[response](results/run-6.json)|72.14|10.77|79.15|68.81|82.13|
|7|1|[continuous](results/run-7.json)|70.17|12.65|79.05|66.33|81.67|

域序 0 为 Real World、Art、Clipart、Product，域序 1 为 Art、Clipart、Product、Real World。复核时使用 [analyze.py](analyze.py) 的 collect(partial=True)，并按 source 等于 381 过滤。未完成的轨迹不进入任何汇总。
