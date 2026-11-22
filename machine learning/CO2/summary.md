对于这种规模的数据，arima 非常慢

# Windows

## LSTM

MAE  : 0.3721
MAPE : 0.1011%
RMSE : 0.4746
MASE : 0.2911
Seasonal Naive MASE: 4.0427

## LSTM ML without annual growth

MAE  : 3.6789
MAPE : 0.9969%
RMSE : 4.0826
MASE : 2.8778
Seasonal Naive MASE: 4.0427
95% Interval Coverage: 13.97%
Mean Interval Width: 4.6622

## LSTM ML with annual growth

MAE  : 0.8917
MAPE : 0.2423%
RMSE : 1.0542
MASE : 0.6975
Seasonal Naive MASE: 4.0427
95% Interval Coverage: 95.20%
Mean Interval Width: 4.9151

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
