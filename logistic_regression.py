import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import math 
#Hyper Parameters
ALPHA = 0.001
ITERATIONS = 5000

def qual_attr(dataset,name):
    dummies = pd.get_dummies(dataset[name],prefix=name)
    return dummies.columns.tolist()

def qual(dataset,name):
    dummies = pd.get_dummies(dataset[name],prefix=name)
    return dummies.to_numpy()
def prediction(x,THETA):
    """
    x : 1 x m But also  X : n x m 
    THETA : m x 1
    return : 1 x 1
    """
    z = -x.dot(THETA)
    return 1/(1+np.exp(z))
def cost(X,THETA,y):
    """ 
    X: n x m 
    THETA : m x 1 
    y : 1 x n 
    """
    n = len(y)
    return (-1*n)*np.sum( y*np.log(prediction(X,THETA) ) + (1-y)*np.log(1-prediction(X,THETA)))

def calculate_gradient(X,THETA,y):
    n = len(y)
    # I tried using my own calculated gradient, but np.sum struggles to figure out what should be a vector and what should be a scalar
    # return (-1/n) * np.sum( y * ( 1 - prediction(X,THETA)  )*X - (1-y)*prediction(X,THETA)*X )
    # so i went to classical programming
    #sigma = np.zeros(X.shape[1])
    #for i in range(n):
    #    xi = X[i]
    #    sigma += y[i]*(1-prediction(xi,THETA))*xi - (1-y[i])*prediction(xi,THETA)*xi
    #return (-1/n)*sigma 
    # Instead we will use the most famous gradient of log loss function 
    return (1/n) * X.T.dot(prediction(X,THETA)-y) 


def preprocess_features(df,reference_columns=None):
    df = df.copy()
    df['Age'].fillna(df['Age'].median(),inplace=True)
    df['Fare'].fillna(df['Fare'].median(),inplace=True)

    df['Age'] = (df['Age'] - age_mean) / age_std 
    df['Fare'] = (df['Fare'] - fare_mean) / fare_std 

    dummies = pd.get_dummies(df[['Pclass','Sex','Embarked']],drop_first=False)

    dummies['Age'] = df['Age']
    dummies['SibSp'] = df['SibSp']
    dummies['Parch'] = df['Parch']
    dummies['Fare'] = df['Fare']
    dummies['Bias'] = 1.0 

    if reference_columns is not None:
        dummies = dummies.reindex(columns=reference_columns,fill_value=0)
    return dummies.astype(float)

dataset = pd.read_csv("train.csv")
dataset = dataset.drop(['Name','Ticket','Cabin','PassengerId'],axis=1) # We'll handle Cabin later on...

age_mean = dataset['Age'].mean()
age_std = dataset['Age'].std()
fare_mean = dataset['Fare'].mean()
fare_std = dataset['Fare'].std()
X_df = preprocess_features(dataset)
X = X_df.to_numpy()

y = dataset['Survived'].to_numpy()
N = 1000
ALPHA =0.001
ATTR = X_df.columns.tolist() 
n = len(y)
m = len(ATTR)

THETA = np.random.uniform(-0.01,0.01,m)

J = []


for i in range(ITERATIONS):
    THETA = THETA - ALPHA*calculate_gradient(X,THETA,y)
    J.append(cost(X,THETA,y))


# Let's check predictions
test_ds = pd.read_csv("test.csv")


test_ds = pd.read_csv("test.csv")
test_ds = test_ds.drop(['Name','Ticket','Cabin','PassengerId'],axis=1) # We'll handle Cabin later on...



n = len(test_ds['Age'])

test_X = preprocess_features(test_ds,reference_columns=ATTR).to_numpy()

res = pd.read_csv("gender_submission.csv")
res_y = res["Survived"]
test_n = len(res_y)


correct=0
wrong=0
for i in range(test_n):
    if round(prediction(test_X[i],THETA)) == res_y[i]:
        correct+=1
    else:
        wrong+=1





print("--- Parameters ---")
for i in range(m):
    print(f"{ATTR[i]} : {THETA[i]}")
print(f"Correct: {correct}, Wrong: {wrong}. Success Rate: {(correct/(correct+wrong)) *100}%")