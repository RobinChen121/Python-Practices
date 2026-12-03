# DeepAR

使用 `time_series_forecaster/data/carparts.rda` 训练负二项 DeepAR，并预测每个产品之后 8 个月的需求。依赖见仓库根目录的 `requirements.txt`。

从仓库根目录运行：

```powershell
python -m time_series_forecaster.deep_ar.main --epochs 1000 --scenarios 100 --plot-item 0
```

`--plot-item` 是从 0 开始的产品位置；`--output-dir` 可指定输出目录，默认是 `deep_ar/output`。输出包括所有产品的 `forecast.csv`（真实值、预测均值、中位数及 10%/90% 分位数）和所选产品的 `forecast.png`（历史值、真实值、预测均值及 80% 预测区间）。`--seed` 默认是 42。

训练时用前一期真实需求预测当前需求；预测时先用历史数据初始化 LSTM，再逐步采样并将每条轨迹的上期样本作为下一期输入，未来真实需求不会作为输入。窗口缩放值只由对应的历史编码窗口计算。早停依据训练损失，而不是独立验证集，因此结果不代表调参后的泛化性能。
