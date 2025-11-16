import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn import linear_model,preprocessing
from sklearn.metrics import mean_squared_error,r2_score

url= "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBMDeveloperSkillsNetwork-ML0101EN-SkillsNetwork/labs/Module%202/data/FuelConsumptionCo2.csv"
df=pd.read_csv(url)
print(df.describe())

##after the describe we see that some features which are not numerical are not displayed
##model yera foe all the cars is also same so we are droping some useless features
df = df.drop(['MODELYEAR', 'MAKE', 'MODEL', 'VEHICLECLASS', 'TRANSMISSION', 'FUELTYPE',],axis=1)

pd.set_option('display.max_columns', None)
print(df.corr())


'''📌 What the text says:
"Look at the bottom row, which shows the correlation between each variable and the target, 'CO2EMISSIONS'. Each of these shows a fairly high level of correlation, each exceeding 85% in magnitude. Thus all of these features are good candidates."

👉 Meaning:
Features like:

ENGINESIZE

CYLINDERS

FUELCONSUMPTION_CITY

FUELCONSUMPTION_HWY

FUELCONSUMPTION_COMB

FUELCONSUMPTION_COMB_MPG

all have high correlation with the target (CO2EMISSIONS).

So at first glance → all seem like good predictors.

✅ Step 2: Check for Redundancy (Multicollinearity)
📌 What the text says:
"'ENGINESIZE' and 'CYLINDERS' are highly correlated, but 'ENGINESIZE' is more correlated with the target, so we can drop 'CYLINDERS'."

👉 Meaning:
ENGINESIZE and CYLINDERS move almost the same way.

But since ENGINESIZE is more directly correlated with the target, we can:

Keep ENGINESIZE

Drop CYLINDERS

Because keeping both is redundant → They bring the same information, but one is slightly better.

✅ Step 3: Redundancy Among Fuel Economy Features
📌 What the text says:
"Each of the four fuel economy variables is highly correlated with each other. Since FUELCONSUMPTION_COMB_MPG is the most correlated with the target, you can drop the others."

👉 Meaning:
FUELCONSUMPTION_CITY, FUELCONSUMPTION_HWY, and FUELCONSUMPTION_COMB all describe the same thing: fuel consumption.

FUELCONSUMPTION_COMB_MPG is the most correlated with the target → Keep this one.

Drop the other three → because they bring the same information but with less predictive power.

✅ Step 4: Why COMB and COMB_MPG Should Be Perfectly Correlated
📌 What the text says:
"FUELCONSUMPTION_COMB and FUELCONSUMPTION_COMB_MPG should be perfectly correlated because they measure the same thing in different units."

👉 Meaning:
Fuel Consumption and MPG (Miles per Gallon) are inversely related.

They should have perfect negative correlation (close to -1).

But if their correlation is not exactly -1, it could mean:

Data entry mistakes

Calculation errors

Unit mismatches

Some outlier rows might be incorrect

👉 In real-world projects:
When something that should be mathematically perfect is not perfect in the data, it’s a red flag to inspect the dataset further.'''


df = df.drop(['CYLINDERS', 'FUELCONSUMPTION_CITY', 'FUELCONSUMPTION_HWY','FUELCONSUMPTION_COMB',],axis=1)

##extracting the features
X=df.iloc[:,[0,1]].to_numpy()
Y=df.iloc[:,[2]].to_numpy()

##preprocessing the features X-mu/sigma /normalization
std_scaler=preprocessing.StandardScaler()
x_std=std_scaler.fit_transform(X)

##training and testing sets
x_train,x_test,y_train,y_test=train_test_split(x_std,Y,test_size=0.2,random_state=42)

##building and training the model
regressor=linear_model.LinearRegression()
regressor.fit(x_train,y_train)
w=regressor.coef_
b=regressor.intercept_
print("w:",w)
print("b:",b)

##converting the coefficients back to the original scale
means=std_scaler.mean_
std_devs=np.sqrt(std_scaler.var_)
w_original=w/std_devs
b_original=b-np.sum((means*w)/std_devs)
print("w original:",w_original)
print("b original:",b_original)

##making predictions
y_pred=regressor.predict(x_test)

#model evaluation
mse=mean_squared_error(y_test,y_pred)
r2=r2_score(y_test,y_pred)
print("mse:",mse)
print("r2 score:",r2)

#plotting
'''plt.scatter(y_test, y_pred, color='blue')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red', linestyle='--')
plt.xlabel('Actual CO2 Emissions')
plt.ylabel('Predicted CO2 Emissions')
plt.title('Actual vs Predicted CO2 Emissions')
plt.show()'''

residuals = y_test - y_pred

plt.scatter(y_pred, residuals)
plt.axhline(y=0, color='red', linestyle='--')
plt.xlabel('Predicted CO2 Emissions')
plt.ylabel('Residuals')
plt.title('Residual Plot')
plt.show()


