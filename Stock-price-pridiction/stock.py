
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("random_stock_market_dataset.csv")

print("=== FIRST 5 ROWS ===")
print(df.head())

print("=== SHAPE (ROWS, COLUMNS) ===")
print(df.shape)

print("\n === COLUMN NAMES ===")
print(df.columns.tolist())

print("\n === DATA TYPES ===")
print(df.dtypes)

print("\n === BASIC STATISTICS ===")
print(df.describe())

print("\n === ANY MISSING VALUES? ===")
print(df.isnull().sum())


# VISUALIZING THE DATA

df['Date'] = pd.to_datetime(df['Date'])

plt.figure(figsize = (12,5))
plt.plot(df["Date"], df["Close"], label = "Close", color = "blue", linewidth = 1.5)
plt.title("Stock Closing Price Over Time")
plt.xlabel("Date")
plt.ylabel("Close price")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# CHART2 ALL PRICE TOGETHER(O,H,L,C)
plt.figure(figsize=(12,5))
plt.plot(df["Date"], df["Open"], label = "Open", color = "red")
plt.plot(df["Date"], df["High"], label = "High", color = "orange")
plt.plot(df["Date"], df["Low"], label = "Low", color = "green")
plt.plot(df["Date"], df["Open"], label = "Open", color = "yellow")
plt.title("Stock Prices - Open, Close, High, Low")
plt.xlabel("Date")
plt.ylabel("price")
plt.legend()
plt.grid(True)
plt.tight_layout
plt.show()

#VOLUME TRADE PER DAY
plt.figure(figsize=(12,5))
plt.bar(df["Date"], df["Volume"], color = "purple", width = 0.8)
plt.title("Volume Traded per Day")
plt.xlabel("Date")
plt.ylabel("Volume")
plt.grid(True)
plt.tight_layout()
plt.show()
           
x = df[["Open", "High", "Low", "Volume"]]
print("Features (x):")
print(x.head())

y = df["Close"]
print("\nTarget (y):")
print(y.head())

#split the dataset into training and testings sets

x_train, x_test, y_train, y_test = train_test_split(
    x,y,test_size=0.2,random_state=42)

print("Training Featture Shape:", x_train.shape)
print("Testing Feature Shape:",x_test.shape)

print("Training Target shape:",y_train.shape)
print("Testing Target shape:", y_test.shape)

model = LinearRegression()
model.fit(x_train, y_train)

print("\nIntercept:", model.intercept_)
print("\nCoefficients:",model.coef_)

predicitions  = model.predict(x_test)
print("\nPredicted CLosing Prices:", predicitions )
print("\n",predicitions)

mae = mean_absolute_error(y_test, predicitions)
mse = mean_squared_error(y_test, predicitions)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, predicitions)

print("\nMean Absolute error:",mae)
print("\nMean squared error:",mse)
print("\nRoot mean squared error:",rmse)
print("\nR2 score:",r2)

plt.figure(figsize=(14,5))
plt.figure(figsize=(10,5))
plt.plot(y_test.values, label="Actual Close Price", linewidth = 4)
plt.plot(predicitions, label="Predicted Close Price" )
plt.title("Actual vs Predicted Stock Closing Price")
plt.xlabel("Test Data Index")
plt.ylabel("Closing Price")
plt.legend()
plt.grid(True)
plt.show()