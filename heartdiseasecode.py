#importing dependencies 

import numpy as py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Data collection and Processing

heart_disease = pd.read_csv('heart_disease_data.csv')

##print(heart_disease.shape)

## checking for missing data 
# print(heart_disease.info())
# print(heart_disease.isnull().sum)

print(heart_disease.describe())
print(heart_disease.tail)

#checking the distribution of target variable
print(heart_disease['target'].value_counts())

# Splitting features and target 

X = heart_disease.drop(columns='target', axis=1)
Y = heart_disease['target']

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, stratify=Y, random_state=2)

# Model training

model = LogisticRegression()

# Training the logistic regression moddl with training data

model.fit(X_train, Y_train)

# Model Evaluation 

X_train_pred = model.predict(X_train)
training_data_accuracy = accuracy_score(X_train_pred, Y_train)
print('Accuracy on Training data = ', training_data_accuracy)

X_test_pred = model.predict(X_test)
test_data_accuracy = accuracy_score(X_test_pred, Y_test)
print('Accuracy on Training data = ', test_data_accuracy)

# Building the predictive system 
# Use data from the dataset without taking the 'target'
input_data = (57,0,0,140,241,0,1,123,1,0.2,1,0,3)

input_data_as_array = py.asarray(input_data)

input_data_reshape = input_data_as_array.reshape(1, -1)

pred = model.predict(input_data_reshape)


if (pred [0] == 0):
    print('The patient has no heart disease')
else:
    print('The patient has heart disease')

