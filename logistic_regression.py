import  numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler,OrdinalEncoder,OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report

df=pd.read_csv("C:/Users/chsai/OneDrive/Desktop/machine learning/logistic regression/HR_comma_sep _1_.csv")
pd.set_option("display.max_columns", None)

#checking for missing values
  #print(df.info())  
  #there are no missing values to be filled

#encoding the columns
order=[['low','medium','high']]
ord_encoder=OrdinalEncoder(categories=order)
df['salary']=ord_encoder.fit_transform(df[['salary']])

one_encoder=OneHotEncoder(sparse_output=False,drop='first')
encoded=one_encoder.fit_transform(df[['Department']])
encoded_df=pd.DataFrame(encoded,columns=one_encoder.get_feature_names_out(['Department']))
df=pd.concat([df.drop('Department',axis=1),encoded_df],axis=1)

#print(df.sample(10))

#dropping the unnecessary columns

#splitting the dataset
x=df.drop('left',axis=1)
y=df['left']
xtrain,xtest,ytrain,ytest=train_test_split(x,y,test_size=0.3,random_state=42)

#scaling the numerical features
scalable_columns=['number_project','average_montly_hours','time_spend_company']
scaler=StandardScaler()
xtrain[scalable_columns]=scaler.fit_transform(xtrain[scalable_columns])
xtest[scalable_columns]=scaler.transform(xtest[scalable_columns])

#training the model
model=LogisticRegression(max_iter=1000)
model.fit(xtrain,ytrain)

#making predictions
ypred=model.predict(xtest)

#evaluation
print("accuracy score: ",accuracy_score(ytest,ypred))
print("confusion matrix: ",confusion_matrix(ytest,ypred))
print("classification report: ",classification_report(ytest,ypred))