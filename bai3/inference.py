import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import StandardScaler
from TimeSeriesTransformer import TimeSeriesTransformer, PositionalEncoding
from sklearn.metrics import mean_squared_error, mean_absolute_error

df = pd.read_csv(
    './clean.csv',
    index_col='dt',
    parse_dates=True
)

# 2. Định nghĩa feature & target
feature_cols = [
    'Global_active_power','Global_reactive_power','Voltage','Global_intensity',
    'Sub_metering_1','Sub_metering_2','Sub_metering_3',
    'sin_hour','cos_hour','sin_dow','cos_dow','is_holiday',
    'lag1','lag24','lag168','roll_mean_3h'
]
target_col = 'Global_active_power'

# 3. Lấy X, y dưới dạng numpy array
X = df[feature_cols].values.astype('float32')   # shape (N, num_features)
y = df[[target_col]].values.astype('float32')   # shape (N, 1)

# 4. Khởi tạo và fit scaler trên toàn bộ X, y
scaler_X = StandardScaler().fit(X)
scaler_y = StandardScaler().fit(y)

# 5. Scale rồi mới chia
train_size = int(len(df) * 0.8)
import torch 
import numpy as np 
import matplotlib .pyplot as plt 
import pandas as pd 
from sklearn .preprocessing import StandardScaler 
from TimeSeriesTransformer import TimeSeriesTransformer ,PositionalEncoding 
from sklearn .metrics import mean_squared_error ,mean_absolute_error 

df =pd .read_csv (
    './clean.csv',
    index_col ='dt',
    parse_dates =True 
)


feature_cols =[
    'Global_active_power','Global_reactive_power','Voltage','Global_intensity',
    'Sub_metering_1','Sub_metering_2','Sub_metering_3',
    'sin_hour','cos_hour','sin_dow','cos_dow','is_holiday',
    'lag1','lag24','lag168','roll_mean_3h'
]
target_col ='Global_active_power'


X =df [feature_cols ].values .astype ('float32')
y =df [[target_col ]].values .astype ('float32')


scaler_X =StandardScaler ().fit (X )
scaler_y =StandardScaler ().fit (y )


train_size =int (len (df )*0.8 )

X_train =scaler_X .transform (X [:train_size ])
X_val =scaler_X .transform (X [train_size :])

y_train =scaler_y .transform (y [:train_size ]).squeeze ()
y_val =scaler_y .transform (y [train_size :]).squeeze ()


train_idx =df .index [:train_size ]
val_idx =df .index [train_size :]

train_scaled_df =pd .DataFrame (
    X_train ,
    index =train_idx ,
    columns =feature_cols 
)
train_scaled_df [target_col ]=y_train 

val_scaled_df =pd .DataFrame (
    X_val ,
    index =val_idx ,
    columns =feature_cols 
)
val_scaled_df [target_col ]=y_val 
device =torch .device ("cuda"if torch .cuda .is_available ()else "cpu")
seq_len =14 
pred_len =1 
target_col ="Global_active_power"


model3 =torch .load (
    "C:\\code\\prepare\\bai3\\TSTransformer.pth",
    weights_only =False ,
    map_location =device 
)
model3 .to (device )
model3 .eval ()


N =len (val_scaled_df )
max_start =N -seq_len -pred_len +1 
starts =np .arange (0 ,max_start ,pred_len )

y_preds_scaled =[]
y_trues_scaled =[]
time_segs =[]

with torch .no_grad ():
    for s in starts :

        window =val_scaled_df .iloc [s :s +seq_len ].values .astype ('float32')
        x =torch .from_numpy (window ).unsqueeze (0 ).to (device )


        decoder_input =torch .zeros ((1 ,pred_len ),device =device )




        pred_scaled =model3 (x ,decoder_input )
        pred =pred_scaled .cpu ().numpy ().reshape (-1 )


        true =val_scaled_df [target_col ].iloc [
        s +seq_len :s +seq_len +pred_len 
        ].values .astype ('float32')

        times =val_scaled_df .index [
        s +seq_len :s +seq_len +pred_len 
        ]

        y_preds_scaled .append (pred )
        y_trues_scaled .append (true )
        time_segs .append (times )


y_preds_scaled =np .concatenate (y_preds_scaled ,axis =0 )
y_trues_scaled =np .concatenate (y_trues_scaled ,axis =0 )
times_flat =np .concatenate ([t .values for t in time_segs ],axis =0 )


y_preds =scaler_y .inverse_transform (
    y_preds_scaled .reshape (-1 ,1 )
).ravel ()
y_trues =scaler_y .inverse_transform (
    y_trues_scaled .reshape (-1 ,1 )
).ravel ()


times_plot =times_flat [-200 :]
y_true_plot =y_trues [-200 :]
y_pred_plot =y_preds [-200 :]

plt .figure (figsize =(10 ,4 ))
plt .plot (times_plot ,y_true_plot ,label ='Actual')
plt .plot (times_plot ,y_pred_plot ,label ='Predicted',linestyle ='--')
plt .xlabel ('Time')
plt .ylabel ('Global_active_power')
plt .xticks (rotation =45 )
plt .title ('Transformer Actual vs Predicted (last 200 points, stride=1)')
plt .legend ()
plt .tight_layout ()

plt .savefig ("transformer_predictions.png",dpi =300 )
plt .show ()


mse =mean_squared_error (y_trues ,y_preds )
mae =mean_absolute_error (y_trues ,y_preds )
print (f'MSE on validation dataset: {mse :.4f}')
print (f'MAE on validation dataset: {mae :.4f}')