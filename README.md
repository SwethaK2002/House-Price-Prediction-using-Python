
# House Price Prediction using Machine Learning in Python


House price prediction is an important problem in the real estate industry, helping buyers, sellers, and investors make informed decisions. Using machine learning algorithms, we can predict the price of a house based on features such as location, size, number of bedrooms, building condition, and other relevant attributes.

This project demonstrates how to build a machine learning model in Python to predict house prices and extract meaningful insights from the dataset.


## Dataset Information

This project uses the **House Price Prediction Dataset**, which contains **13 features**:

| Feature      | Description                       |
| ------------ | --------------------------------- |
| Id           | Record index                      |
| MSSubClass   | Type of dwelling                  |
| MSZoning     | Zoning classification             |
| LotArea      | Lot size (sq. ft.)                |
| LotConfig    | Lot configuration                 |
| BldgType     | Building type                     |
| OverallCond  | Overall condition rating          |
| YearBuilt    | Original construction year        |
| YearRemodAdd | Year of remodeling                |
| Exterior1st  | Exterior covering material        |
| BsmtFinSF2   | Finished basement area            |
| TotalBsmtSF  | Total basement area               |
| SalePrice    | Target variable (to be predicted) |

---

## Step 1: Importing Libraries and Dataset

Required libraries:

* Pandas (Data loading)
* Matplotlib (Visualization)
* Seaborn (Correlation analysis)

Example:

```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

dataset = pd.read_excel("HousePricePrediction.xlsx")
print(dataset.head(5))
```


## Step 2: Data Preprocessing

Categorizing features by datatype:

* Categorical variables: 4
* Integer variables: 6
* Float variables: 3

---

## Step 3: Exploratory Data Analysis (EDA)

### 1. Correlation Heatmap

A correlation heatmap helps identify how numerical features relate to the target variable (SalePrice).

```python
numerical_dataset = dataset.select_dtypes(include=['number'])
plt.figure(figsize=(12,6))
sns.heatmap(numerical_dataset.corr(), cmap='BrBG', annot=True, linewidths=2)
```

### 2. Categorical Feature Distribution

Barplots of unique values for categorical columns:

```python
unique_values = []
for col in object_cols:
    unique_values.append(dataset[col].unique().size)

sns.barplot(x=object_cols, y=unique_values)
```

Detailed category distribution plots are generated for each categorical feature.


## Step 4: Data Cleaning

### 1. Dropping Irrelevant Features

The 'Id' column does not contribute to prediction.

```python
dataset.drop(['Id'], axis=1, inplace=True)
```

### 2. Handling Missing Values

* SalePrice missing values → replaced with mean
* Remaining missing values → removed

```python
dataset['SalePrice'] = dataset['SalePrice'].fillna(dataset['SalePrice'].mean())
new_dataset = dataset.dropna()
```


## Step 5: One-Hot Encoding (Categorical → Numerical)

Categorical features are encoded using `OneHotEncoder`:

```python
from sklearn.preprocessing import OneHotEncoder

OH_encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
OH_cols = pd.DataFrame(OH_encoder.fit_transform(new_dataset[object_cols]))
OH_cols.index = new_dataset.index
df_final = pd.concat([new_dataset.drop(object_cols, axis=1), OH_cols], axis=1)
```

---

## Step 6: Splitting Dataset

```python
from sklearn.model_selection import train_test_split

X = df_final.drop(['SalePrice'], axis=1)
Y = df_final['SalePrice']

X_train, X_valid, Y_train, Y_valid = train_test_split(X, Y, train_size=0.8, test_size=0.2, random_state=0)
```

---

## Step 7: Model Training and Evaluation

We use three regression models:

### 1. Support Vector Regression (SVR)

```python
from sklearn import svm
from sklearn.metrics import mean_absolute_percentage_error

model_SVR = svm.SVR()
model_SVR.fit(X_train, Y_train)
Y_pred = model_SVR.predict(X_valid)

mean_absolute_percentage_error(Y_valid, Y_pred)
```

**MAPE:** 0.18705

---

### 2. Random Forest Regressor

```python
from sklearn.ensemble import RandomForestRegressor

model_RFR = RandomForestRegressor(n_estimators=10)
model_RFR.fit(X_train, Y_train)
Y_pred = model_RFR.predict(X_valid)

mean_absolute_percentage_error(Y_valid, Y_pred)
```

### 3. Linear Regression

```python
from sklearn.linear_model import LinearRegression

model_LR = LinearRegression()
model_LR.fit(X_train, Y_train)
Y_pred = model_LR.predict(X_valid)

mean_absolute_percentage_error(Y_valid, Y_pred)
```


## Final Results

| Model             | MAPE Score |
| ----------------- | ---------- |
| SVR               | 0.18705    |
| Random Forest     | 0.19294    |
| Linear Regression | 0.18741    |

SVR and Linear Regression performed similarly well, while Random Forest showed slightly higher error due to small tree count.

### Files

- **House_price_prediction.ipynb**  --Jupyter Notebook containing the complete workflow, including data loading, preprocessing, EDA, feature engineering, model training, evaluation, and prediction generation.

- **House Price Prediciton-Report** -- Final project report summarizing methodology, findings, visualizations, and model comparison.                                                                             |



## Conclusion

This House Price Prediction project demonstrates how machine learning techniques can be applied to real estate datasets. Through data preprocessing, encoding, exploratory analysis, and model training, we built a system capable of predicting sale prices with reasonable accuracy.

The project highlights the importance of:

* Understanding feature types
* Handling missing values
* Encoding categorical variables
* Analyzing relationships between features and prices
* Testing multiple models to compare performance

This workflow serves as a strong foundation for more advanced predictive analytics in real-world housing market applications.

