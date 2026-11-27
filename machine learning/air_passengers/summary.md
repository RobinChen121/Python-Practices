- 没想到最终的预测效果反而是指数平滑最好，其次是 arima，然后是 lstm，最后是 rnn
- 对于小规模、趋势和季节性明显的时间序列，传统统计预测方法完全可能显著优于更加复杂的深度学习模型

MAC 和 Windows 有浮点运算差异

## LSTM

#### LSTM predict the next 12 months:

Windows:

测试集 MAE: 41.2750
测试集 MAPE: 8.97%
测试集 RMSE: 52.9585
测试集 MASE: 1.4031
Seasonal Naive MASE: 2.2014

MAC:

测试集 MAE: 44.5509
测试集 MAPE: 9.66%
测试集 RMSE: 56.7856
测试集 MASE: 1.5144
Seasonal Naive MASE: 2.2014

### predict the next 1 month

MAC:
测试集 MAE: 34.3774
测试集 MAPE: 7.64%
测试集 RMSE: 42.0127
测试集 MASE: 1.1686
Seasonal Naive MASE: 2.2014

Windows:
测试集 MAE: 38.7248
测试集 MAPE: 8.62%
测试集 RMSE: 47.1403
测试集 MASE: 1.3164
Seasonal Naive MASE: 2.2014

## LSTM with maximum likelihood estimation

Windows：
测试集 MAE: 35.1940
测试集 MAPE: 8.12%
测试集 RMSE: 39.8371
测试集 MASE: 1.1964
Seasonal Naive MASE: 2.2014
95% Interval Coverage: 13.79%

## LSTM with Quantile Regression

Windows:

with baseline seasonal value:
测试集 MAE: 38.5233
测试集 MAPE: 8.55%
测试集 RMSE: 48.4670
测试集 MASE: 1.3095
Seasonal Naive MASE: 2.2014
95% Interval Coverage: 20.69%

without baseline seasonal value:
测试集 MAE: 45.8029
测试集 MAPE: 9.77%
测试集 RMSE: 61.3099
测试集 MASE: 1.5570
Seasonal Naive MASE: 2.2014
95% Interval Coverage: 37.93%

MAC:
with baseline seasonal value:
测试集 MAE: 39.2574
测试集 MAPE: 8.76%
测试集 RMSE: 48.1208
测试集 MASE: 1.3345
Seasonal Naive MASE: 2.2014
95% Interval Coverage: 6.90%
Average 95% Interval Width: 19.0574

without baseline seasonal value:
测试集 MAE: 50.0775
测试集 MAPE: 10.70%
测试集 RMSE: 60.9582
测试集 MASE: 1.7023
Seasonal Naive MASE: 2.2014
95% Interval Coverage: 20.69%

## Exponential Smoothing

MAC:

MAE  : 17.4627
MAPE : 4.2565%
RMSE : 21.3371
MASE : 0.5936
Seasonal Naive MASE: 2.2014
95% Interval Coverage: 89.66%

Windows:
MAE  : 17.4665
MAPE : 4.2574%
RMSE : 21.3402
MASE : 0.5937
Seasonal Naive MASE: 2.2014

## Seasonal Arima

MAC:

MAE  : 18.6288
MAPE : 4.1505%
RMSE : 23.4691
MASE : 0.6333
Seasonal Naive MASE: 2.2014
95% Interval Coverage: 89.66%

Windows:

MAE  : 18.6289
MAPE : 4.1505%
RMSE : 23.4692
MASE : 0.6333
Seasonal Naive MASE: 2.2014

## Decision Tree

windows:
MAE  : 30.6828
MAPE : 6.7835%
RMSE : 41.7212
MASE : 1.0430
Seasonal Naive MASE: 2.2014

## Decision tree with Quantile Regression

Windows:
MAE  : 25.2631
MAPE : 5.4540%
RMSE : 31.4580
MASE : 0.8588
Seasonal Naive MASE: 2.2014
95% Interval Coverage: 75.86%

MAC:
with baseline seasonal value:
MAE  : 25.2631
MAPE : 5.4540%
RMSE : 31.4580
MASE : 0.8588
Seasonal Naive MASE: 2.2014
95% Interval Coverage: 75.86%

## Random Forest

windows:
MAE  : 28.4046
MAPE : 6.2633%
RMSE : 37.2546
MASE : 0.9656
Seasonal Naive MASE: 2.2014

## Random Forest with Quantile Regression

Windows:
MAE  : 21.1263
MAPE : 4.6257%
RMSE : 27.5736
MASE : 0.7182
Seasonal Naive MASE: 2.2014
95% Interval Coverage: 86.21%

MAC:
MAE  : 21.1263
MAPE : 4.6257%
RMSE : 27.5736
MASE : 0.7182
Seasonal Naive MASE: 2.2014
95% Interval Coverage: 86.21%
Mean Interval Width: 76.1784

## XGBoost

windows:
MAE  : 34.2861
MAPE : 7.5765%
RMSE : 47.1478
MASE : 1.1655
Seasonal Naive MASE: 2.2014

## XGBoost with Quantile Regression

MAC:
MAE  : 25.2199
MAPE : 5.5651%
RMSE : 32.4239
MASE : 0.8573
Seasonal Naive MASE: 2.2014
95% Interval Coverage: 82.76%