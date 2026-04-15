import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# LOAD DATASET
data = pd.read_csv("House_Data_Advanced.csv")

print("FIRST 5 ROWS:")
print(data.head())

print("\nMISSING VALUES:")
print(data.isnull().sum())

# CLEAN DATA
data.dropna(inplace=True)

# FEATURES (Multiple Inputs)
# Columns: Area, Bedrooms, Age
x = data[['Area', 'Bedrooms', 'Age']]
y = data['Price']

# SPLIT DATA
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# TRAIN MODEL
model = LinearRegression()
model.fit(x_train, y_train)

# MODEL COEFFICIENTS
print("\nModel Coefficients:")
print("Area coef:", model.coef_[0])
print("Bedrooms coef:", model.coef_[1])
print("Age coef:", model.coef_[2])
print("Intercept:", model.intercept_)

# PREDICTION
y_pred = model.predict(x_test)

# EVALUATION
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print("\nRMSE:", rmse)

r2 = r2_score(y_test, y_pred)
print("R2 Score:", r2)

# TEST WITH NEW DATA
# Example: Area=2000, Bedrooms=3, Age=10
# TEST WITH NEW DATA
new_house = pd.DataFrame([[2000, 3, 10]], columns=['Area', 'Bedrooms', 'Age'])

predicted_price = model.predict(new_house)

print("\nPredicted Price for new house:", predicted_price[0])

# LINE PLOT
#AreaVSPrice
sorted_data = data.sort_values('Area')

plt.plot(sorted_data['Area'], sorted_data['Price'])
plt.xlabel("Area")
plt.ylabel("Price")
plt.title("Area vs Price (Trend Line)")

plt.show()

# BAR CHART
#bedroom VS avg price
avg_price = data.groupby('Bedrooms')['Price'].mean()

avg_price.plot(kind='bar')

plt.xlabel("Bedrooms")
plt.ylabel("Average Price")
plt.title("Average Price by Bedrooms")

plt.show()

# HISTOGRAM
#price distribution
plt.hist(data['Price'], bins=5)

plt.xlabel("Price")
plt.ylabel("Frequency")
plt.title("Price Distribution")

plt.show()

#detect outlier
# BOX PLOT
plt.boxplot(data['Price'])

plt.title("Box Plot of House Prices")

plt.show()

# ACTUAL vs PREDICTED
plt.plot(y_test.values, label='Actual')
plt.plot(y_pred, label='Predicted')

plt.legend()
plt.title("Actual vs Predicted Prices")

plt.show()
