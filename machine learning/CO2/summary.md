- 对于这种规模的数据，arima 非常慢， exponential smoothing 很快
- 效果仍然是 exponential smoothing, arima 优于 lstm
- lstm-qr 的效果很一般

- arima, exponential smoothing 在 mac 和 windows 上的结果差不多

## LSTM

Windows:

MAE  : 0.3721
MAPE : 0.1011%
RMSE : 0.4746
MASE : 0.2911
Seasonal Naive MASE: 4.0427

## LSTM ML without annual growth

Windows:
MAE  : 3.6789
MAPE : 0.9969%
RMSE : 4.0826
MASE : 2.8778
Seasonal Naive MASE: 4.0427
95% Interval Coverage: 13.97%
Mean Interval Width: 4.6622

Mac:
MAE  : 5.8884
MAPE : 1.5949%
RMSE : 6.4461
MASE : 4.6061
Seasonal Naive MASE: 4.0427
95% Interval Coverage: 7.42%
Mean Interval Width: 6.1074

## LSTM ML with annual growth

Windows:
MAE  : 0.8917
MAPE : 0.2423%
RMSE : 1.0542
MASE : 0.6975
Seasonal Naive MASE: 4.0427
95% Interval Coverage: 95.20%
Mean Interval Width: 4.9151

MAC:
MAE  : 0.9410
MAPE : 0.2556%
RMSE : 1.1614
MASE : 0.7361
Seasonal Naive MASE: 4.0427
95% Interval Coverage: 88.21%
Mean Interval Width: 8.3886

## LSTM QR

MAC:
with annual growth:
MAE  : 5.0607
MAPE : 1.3792%
RMSE : 6.0059
MASE : 4.0723
Seasonal Naive MASE: 6.4330
95% Interval Coverage: 23.63%

without annual growth:
MAE  : 5.0774
MAPE : 1.3835%
RMSE : 6.0176
MASE : 4.0858
Seasonal Naive MASE: 6.4330
95% Interval Coverage: 23.19%

## Exponential Smoothing

MAE  : 0.9166
MAPE : 0.2493%
RMSE : 1.1643
MASE : 0.7170
Seasonal Naive MASE: 4.0427
95% Interval Coverage: 94.32%

## ARIMA

MAE  : 0.7570
MAPE : 0.2056%
RMSE : 0.9090
MASE : 0.5921
Seasonal Naive MASE: 4.0427
95% Interval Coverage: 99.56%
