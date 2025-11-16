import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

url = "C:/Users/chsai/Downloads/rich_student_scores_dataset.csv"
df = pd.read_csv(url)
pd.set_option('display.max_columns', None)

df = df.drop(['BreakTime', 'PhoneUsage'], axis=1)
print(df.corr())

X = df.drop(['ExamScore'], axis=1)
Y = df[['ExamScore']]

# split the data first
x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

# normalize the features
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

# generate polynomial features
poly = PolynomialFeatures(degree=2, include_bias=False)
x_train_poly = poly.fit_transform(x_train_scaled)
x_test_poly = poly.transform(x_test_scaled)

# train linear regression
regressor = LinearRegression()
regressor.fit(x_train_poly, y_train)

# model parameters
w_scaled = regressor.coef_
b_scaled = regressor.intercept_
print("w:", w_scaled)
print("b:", b_scaled)

# predictions
y_pred = regressor.predict(x_test_poly)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print("mse:", mse)
print("r2:", r2)

# plot actual vs predicted
plt.scatter(y_test, y_pred, color='blue')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel('Actual Exam Scores')
plt.ylabel('Predicted Exam Scores')
plt.title('Actual vs Predicted - Polynomial Regression')
plt.show()
