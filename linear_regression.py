import numpy as np


#function for linear regression calculation
#function for Gradient descent
#function for Loss function / cost 
#function for training 
#function to run all these??

def mse(y_true , y_pred):
    return np.mean((y_true - y_pred)**2)


def diff_wrtb( y_true , y_pred,x):
    return (-2 / len(x)) * np.sum(y_true - y_pred)

def diff_wrtw( y_true, y_pred,x):
    return (-2 / len(x)) * np.sum((y_true - y_pred) * x)

def optimize(w,b,lr, dw, db):

    w -= lr*dw
    b -= lr*db
    return w, b

def generate_values():
    x = [i**2 for i in range(100000)]
    y = [i**3 for i in range(100000)]
    x = np.array(x)
    y=np.array(y)
    return x, y


def fit(x , y, epochs,lr):
    w=0.0
    b=0.0
    N = len(y)
    y_pred=np.array([])
    print(f"----------- Training model for {epochs} epochs ------------")
    for i in range(epochs +1):
        y_pred = x*w + b
        mse1 = mse(y, y_pred)
        dw=diff_wrtw( y, y_pred,x)
        db = diff_wrtb(y,y_pred,x)
        w,b=optimize(w,b,lr, dw, db)
        r2 = r2_score(y,y_pred)
        if i%10==0:

            print(f"epoch {i} ")
            print(f"mse:{mse1}\n")
            print(f"R2_score:{r2}")
    return w,b
def r2_score(y_true , y_pred):
    numerator = np.sum((y_true - y_pred)**2)
    denominator = np.sum((y_true - np.mean(y_true))**2)
    r2 = 1-(numerator/denominator)
    return r2

def model_predict(w,b ,x):
    y=w*x+b
    return y

x,y=generate_values()
x = (x - x.mean())/x.std()
y = (y - y.mean())/y.std()
x_test , y_test = x[90000:] , y[90000:]
print(x,y)
model=fit(x,y,1000,0.01)
print(model)
y_pred = model_predict(model[0],model[1],x_test)
print(f"R2 score is {r2_score(y_test, y_pred)}")



