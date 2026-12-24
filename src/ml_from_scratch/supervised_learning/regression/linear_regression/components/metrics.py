import numpy as np

def mean_squared_error(y,y_pred):
    if(y.shape != y_pred.shape):
        raise ValueError("Input shape don't match") 
    y_diff = y-y_pred
    y_diff_squared = y_diff**2
    mse =  np.mean(y_diff_squared)
    return mse

def mean_absolute_error(y,y_pred):
    if(y.shape != y_pred.shape):
        raise ValueError("Input shapes don't match")
    residuals = y-y_pred
    mae = np.mean(np.abs(residuals))
    return mae

def root_mean_squared_error(y,y_pred):
    return np.sqrt(mean_squared_error(y,y_pred))

def r2_score(y,y_pred):
    if(y.shape!=y_pred.shape):
        raise ValueError("Input shapes don't match")
    y_mean = np.mean(y)
    sst = np.sum((y-y_mean)**2)
    sse = np.sum((y-y_pred)**2)
    if(sse==0 and sst==0):
        return 1
    elif(sst==0):
        return 0
    r2 = 1-(sse/sst)
    return r2

