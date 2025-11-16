import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,classification_report
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.svm import SVC

url="c:/Users/chsai/Downloads/mixed_features_dataset.csv"
df=pd.read_csv(url)

size_mapping={'Small':0,'Medium':1,'Large':2}
df['Size']=df['Size'].map(size_mapping)
continious_columns=df.select_dtypes(include=['float64','int64']).columns.tolist()
categorical_columns=df.select_dtypes(include=['object']).columns.tolist()
continious_columns.remove('Target')
continious_columns.remove('IsFragile')

X=df.drop('Target',axis=1)
Y=df['Target']
x_train,x_test,y_train,y_test=train_test_split(X,Y,test_size=0.2,random_state=42)
x_train_scaled=x_train.copy()
x_test_scaled=x_test.copy()

#scaling
scaler=StandardScaler()
x_train_scaled_cont=scaler.fit_transform(x_train[continious_columns])
x_test_scaled_cont=scaler.transform(x_test[continious_columns])
x_train_scaled[continious_columns]=x_train_scaled_cont
x_test_scaled[continious_columns]=x_test_scaled_cont

#encoding
encoder=OneHotEncoder(sparse_output=False,drop='first')
x_train_scaled_cat=encoder.fit_transform(x_train_scaled[categorical_columns])
x_test_scaled_cat=encoder.transform(x_test_scaled[categorical_columns])
x_train_df=pd.DataFrame(x_train_scaled_cat,columns=encoder.get_feature_names_out(categorical_columns),index=x_train.index)
x_test_df=pd.DataFrame(x_test_scaled_cat,columns=encoder.get_feature_names_out(categorical_columns),index=x_test.index)
x_train_prepared=pd.concat([x_train_scaled.drop(categorical_columns,axis=1,errors='ignore'),x_train_df],axis=1)
x_test_prepared=pd.concat([x_test_scaled.drop(categorical_columns,axis=1,errors='ignore'),x_test_df],axis=1)

model=SVC(kernel='linear',C=1)
model.fit(x_train_prepared,y_train)
y_pred=model.predict(x_test_prepared)
print(accuracy_score(y_test,y_pred))
