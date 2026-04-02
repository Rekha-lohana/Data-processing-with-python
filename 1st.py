
# TASK 1: Built-in Dataset (Iris)


from sklearn.datasets import load_iris
import pandas as pd


iris = load_iris()
df1 = pd.DataFrame(iris.data, columns=iris.feature_names)

print("=== Built-in Dataset Info ===")
print(df1.info())  

print("\n=== First 5 Rows of Iris Dataset ===")
print(df1.head())  

# # TASK 2: Load Your CSV File

df2 = pd.read_csv('data.csv')

print("\n=== CSV Dataset Info ===")
print(df2.info())  

print("\n=== First 5 Rows of CSV Dataset ===")
print(df2.head())  

# # TASK 3: Split Data for Training & Testing


from sklearn.model_selection import train_test_split

X = df1           
y = iris.target   


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

print("\n=== Train and Test Shapes ===")
print("Train Shape:", X_train.shape)
print("Test Shape:", X_test.shape)


# # TASK 4: Standardization 

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)  

print("\n=== Standardized Data Sample (First 5 Rows) ===")
print(X_scaled[:5])


# # TASK 5: Normalization 

from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
X_norm = scaler.fit_transform(X)  

print("\n=== Normalized Data Sample (First 5 Rows) ===")
print(X_norm[:5])