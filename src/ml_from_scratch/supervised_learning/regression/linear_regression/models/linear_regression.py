
import numpy as np
from ..components.gradients import calculate_gradients
from ..components.predict import predict as training_predict
from ..components.update import update_parameters 
from ..components.metrics import mean_squared_error
class LinearRegression:
    def __init__(self,learning_rate,n_iterations):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.w = None
        self.b = None
        self.loss_history = []

    def fit(self,X,y,optimizer='bgd',batch_size=None):
        if(optimizer not in ['bgd','sgd','mgd']):
            raise ValueError("select optimizer only from bgd, sgd, mgd")

        if optimizer == 'mgd':
            if batch_size is None:
                raise ValueError("batch_size is required for mgd")

            if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)):
                raise ValueError("batch_size must be a positive integer")

            if batch_size <= 0:
                raise ValueError("batch_size must be greater than 0")
        
        self.w = np.zeros((X.shape[1],1))
        self.b = 0.0
        self.loss_history = []
        for _ in range(self.n_iterations):

            if(optimizer=="sgd"):
                indices = np.random.permutation(X.shape[0])
                for i in indices:
                    y_pred_sample = training_predict(X[i:i+1],self.w,self.b)
                    dw,db = calculate_gradients(X[i:i+1],y[i:i+1],y_pred_sample)
                    w_new,b_new = update_parameters(self.w,self.b,dw,db,self.learning_rate)
                    self.w,self.b = w_new,b_new
                
            elif(optimizer=="mgd"):

                indices = np.random.permutation(X.shape[0])
                X_shuffled = X[indices]
                y_shuffled = y[indices]
                for start in range(0,X.shape[0],batch_size):
                    
                    end = start + batch_size
                    X_batch = X_shuffled[start:end]
                    y_batch = y_shuffled[start:end]
                    y_pred_sample = training_predict(X_batch,self.w,self.b)
                    dw,db = calculate_gradients(X_batch,y_batch,y_pred_sample)
                    w_new,b_new = update_parameters(self.w,self.b,dw,db,self.learning_rate)
                    self.w,self.b = w_new,b_new

            else:
                y_pred_sample = training_predict(X,self.w,self.b)
                dw,db = calculate_gradients(X,y,y_pred_sample)
                w_new,b_new = update_parameters(self.w,self.b,dw,db,self.learning_rate)
                self.w,self.b =w_new,b_new

            y_pred = training_predict(X,self.w,self.b)
            mse = mean_squared_error(y,y_pred)
            self.loss_history.append(mse)

        return self

    def predict(self,X_new):
        if self.w is None or self.b is None:
            raise RuntimeError("Model has not been trained yet")
        y_new = training_predict(X_new,self.w,self.b)
        return y_new 
            








