import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler,LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

df=pd.read_csv("C:/Users/chsai/OneDrive/Desktop/machine learning/knn/KNNAlgorithmDataset.csv")
pd.set_option("display.max_columns", None)
#print(df.sample(10))

#removing unwanted columns
#print(df.columns)
df=df.drop(columns=['id','Unnamed: 32'])

#label-encoding the categorical columns
encoder = LabelEncoder()
df['diagnosis']=encoder.fit_transform(df['diagnosis'])
#print(df.sample(5))

#splitting into training and testing dataset
x=df.drop('diagnosis',axis=1)
y=df['diagnosis']
xtrain,xtest,ytrain,ytest=train_test_split(x,y,test_size=0.3,random_state=42)

#scaling the numerical columns
scaler=StandardScaler()
xtrain_scaled=scaler.fit_transform(xtrain)
xtest_scaaled=scaler.transform(xtest)

#training the model
model=KNeighborsClassifier(n_neighbors=5)
model.fit(xtrain_scaled,ytrain)

#predictions using the model
predictions=model.predict(xtest_scaaled)

#Step 10: Evaluation
print("Accuracy:", accuracy_score(ytest,predictions))
print("\nConfusion Matrix:\n", confusion_matrix(ytest,predictions))
print("\nClassification Report:\n", classification_report(ytest,predictions))