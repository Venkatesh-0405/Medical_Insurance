

 Medical Insurance Cost Prediction (Regression) 
Dataset 
https://www.kaggle.com/datasets/mirichoi0218/insurance 
Problem Statement 
Predict insurance charges based on age, BMI, smoking habits, and 
region. 
Target 
charges 
Hint 
Preprocessing 
● Encode smoker and region 
● Normalize BMI
Models 
● Linear Regression 
● Random Forest 
● Gradient Boosting 
Evaluation 
● RMSE 
● MAE 
Insight 
Smoking strongly impacts insurance cost. 

Here is a simple explanation and workflow for the project Medical Insurance Cost Prediction (Regression). This will help you for assignment / project explanation.

Medical Insurance Cost Prediction (Regression)
1. Dataset
Dataset link:
Medical Cost Personal Dataset

It contains information about people and their medical insurance charges.

Features in Dataset
Feature	Description
age	Age of the person
sex	Gender (male/female)
bmi	Body Mass Index
children	Number of children
smoker	Whether the person smokes or not
region	Residential region
charges	Medical insurance cost (Target variable)
2. Problem Statement
The goal is to predict the medical insurance charges of a person based on factors like:

Age

BMI

Smoking habits

Region

Number of children

Gender

This is a Regression Problem because the output (charges) is a continuous numeric value.

3. Target Variable
Target: charges

The model will learn patterns and estimate future insurance costs.

4. Data Preprocessing
Before training models, data must be prepared.

1️⃣ Encode Categorical Variables
Convert text values into numbers.

Example:

smoker: yes → 1
smoker: no → 0
Region encoding using One Hot Encoding

Example:

region_northwest
region_southeast
region_southwest
region_northeast
2️⃣ Normalize BMI
Normalization helps models learn better because values are on the same scale.

Example using StandardScaler

BMI = (BMI - mean) / standard deviation
5. Models Used
1️⃣ Linear Regression
A simple regression model that finds a linear relationship between input variables and insurance charges.

Formula:

y
=
b
0
+
b
1
x
1
+
b
2
x
2
+
.
.
.
+
b
n
x
n
y=b0+b1x1+b2x2+...+bnxn
Advantages:

Easy to understand

Fast training

2️⃣ Random Forest Regression
An ensemble model that combines many decision trees.

Advantages:

Handles complex relationships

Less overfitting

High accuracy

3️⃣ Gradient Boosting Regression
A boosting algorithm that builds models sequentially and corrects previous errors.

Advantages:

Very powerful for prediction

Often higher accuracy

6. Evaluation Metrics
RMSE (Root Mean Squared Error)
Formula:

R
M
S
E
=
∑
(
y
−
y
^
)
2
n
RMSE= 
n
∑(y− 
y
^
​
 ) 
2
 
​
 
​
 
Meaning:

Measures average prediction error

Lower RMSE = better model

MAE (Mean Absolute Error)
Formula:

M
A
E
=
∑
∣
y
−
y
^
∣
n
MAE= 
n
∑∣y− 
y
^
​
 ∣
​
 
Meaning:

Average absolute difference between predicted and actual charges

Lower MAE = better predictions.

7. Key Insight
One important finding:

Smoking has a major impact on insurance cost.

Example:

Smoker	Average Charges
Non-Smoker	Low
Smoker	Very High
This means insurance companies charge more for smokers due to health risks.

8. Simple Workflow
Load dataset

Check missing values

Encode categorical features

Normalize BMI

Split dataset (Train/Test)

Train models

Linear Regression

Random Forest

Gradient Boosting

Evaluate using RMSE & MAE

Compare results

9. Simple Python Code (Example)
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Load dataset
df = pd.read_csv("insurance.csv")

# Encode categorical data
df = pd.get_dummies(df, drop_first=True)

# Split data
X = df.drop("charges", axis=1)
y = df["charges"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
pred = model.predict(X_test)

# Evaluation
rmse = mean_squared_error(y_test, pred, squared=False)
mae = mean_absolute_error(y_test, pred)

print("RMSE:", rmse)
print("MAE:", mae)
✅ If you want, I can also give:

Full project code (Random Forest + Gradient Boosting)

EDA graphs for the project

Step-by-step explanation for viva

Mini project report (PDF format).


# Install dependencies as needed:
# pip install kagglehub[pandas-datasets]
import kagglehub
from kagglehub import KaggleDatasetAdapter

# Set the path to the file you'd like to load
file_path = ""

# Load the latest version
df = kagglehub.load_dataset(
  KaggleDatasetAdapter.PANDAS,
  "mirichoi0218/insurance",
  file_path,
  # Provide any additional arguments like 
  # sql_query or pandas_kwargs. See the 
  # documenation for more information:
  # https://github.com/Kaggle/kagglehub/blob/main/README.md#kaggledatasetadapterpandas
)

print("First 5 records:", df.head())

give me the link for this dataset

Here is the direct dataset link you need:

🔗 Insurance Dataset (Kaggle):
Open the Medical Insurance Dataset on Kaggle

This dataset is commonly called the Medical Cost Personal Dataset, which contains 1338 rows and 7 columns including age, BMI, smoking status, region, and insurance charges. 

Columns in the dataset
age – Age of the person

sex – Gender (male/female)

bmi – Body Mass Index

children – Number of children

smoker – Smoking habit (yes/no)

region – Residential region

charges – Medical insurance cost (target variable)

Direct CSV file (for Python)
You can also directly load the CSV:

https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv
Example:

import pandas as pd

df = pd.read_csv("https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv")
print(df.head())
✅ If you want, I can also give:

Complete Jupyter Notebook code for this project

EDA graphs + model comparison

Best model (Random Forest / Gradient Boosting) code for your assignment.


complete google colab code

Here is the complete Google Colab code for the project Medical Insurance Cost Prediction (Regression) using:

Linear Regression

Random Forest

Gradient Boosting

Evaluation using RMSE and MAE

Dataset: Medical Cost Personal Dataset

Step 1 — Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
Step 2 — Load Dataset
url = "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv"

df = pd.read_csv(url)

df.head()
Step 3 — Explore Dataset
df.info()
df.describe()
df.isnull().sum()
Step 4 — Data Visualization (EDA)
Charges Distribution
sns.histplot(df["charges"], kde=True)
plt.show()
Smoking vs Charges
sns.boxplot(x="smoker", y="charges", data=df)
plt.show()
Age vs Charges
sns.scatterplot(x="age", y="charges", data=df)
plt.show()
Step 5 — Encode Categorical Variables
df = pd.get_dummies(df, drop_first=True)

df.head()
Step 6 — Feature and Target Split
X = df.drop("charges", axis=1)
y = df["charges"]
Step 7 — Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
Step 8 — Normalize BMI (Scaling)
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
Step 9 — Linear Regression Model
lr = LinearRegression()

lr.fit(X_train, y_train)

pred_lr = lr.predict(X_test)

rmse_lr = np.sqrt(mean_squared_error(y_test, pred_lr))
mae_lr = mean_absolute_error(y_test, pred_lr)

print("Linear Regression RMSE:", rmse_lr)
print("Linear Regression MAE:", mae_lr)
Step 10 — Random Forest Model
rf = RandomForestRegressor()

rf.fit(X_train, y_train)

pred_rf = rf.predict(X_test)

rmse_rf = np.sqrt(mean_squared_error(y_test, pred_rf))
mae_rf = mean_absolute_error(y_test, pred_rf)

print("Random Forest RMSE:", rmse_rf)
print("Random Forest MAE:", mae_rf)
Step 11 — Gradient Boosting Model
gb = GradientBoostingRegressor()

gb.fit(X_train, y_train)

pred_gb = gb.predict(X_test)

rmse_gb = np.sqrt(mean_squared_error(y_test, pred_gb))
mae_gb = mean_absolute_error(y_test, pred_gb)

print("Gradient Boosting RMSE:", rmse_gb)
print("Gradient Boosting MAE:", mae_gb)
Step 12 — Model Comparison
results = pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest", "Gradient Boosting"],
    "RMSE": [rmse_lr, rmse_rf, rmse_gb],
    "MAE": [mae_lr, mae_rf, mae_gb]
})

results
Step 13 — Feature Importance (Random Forest)
feature_importance = pd.Series(rf.feature_importances_, index=X.columns)

feature_importance.sort_values().plot(kind="barh")
plt.title("Feature Importance")
plt.show()
Final Insight
Important observations:

Smoking strongly increases insurance charges

Age and BMI also impact costs

Random Forest or Gradient Boosting usually perform better than Linear Regression

If you want, I can also give you:

✅ Full Mini Project Report (8–10 pages)
✅ EDA Visualizations for Presentation
✅ Viva Questions + Answers for this project
✅ Confusion Matrix / Model comparison explanation for exams.


give full code

Here is the FULL Google Colab Code (End-to-End) for the project Medical Insurance Cost Prediction (Regression) using:

Data Loading

EDA (Visualization)

Preprocessing

Feature Scaling

Linear Regression

Random Forest

Gradient Boosting

Model Evaluation (RMSE, MAE)

Dataset: Medical Cost Personal Dataset

Complete Google Colab Code
# ==============================
# 1 Import Libraries
# ==============================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

# ==============================
# 2 Load Dataset
# ==============================

url = "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv"
df = pd.read_csv(url)

print("First 5 rows")
print(df.head())

# ==============================
# 3 Dataset Information
# ==============================

print("\nDataset Info")
print(df.info())

print("\nStatistical Summary")
print(df.describe())

print("\nMissing Values")
print(df.isnull().sum())

# ==============================
# 4 Exploratory Data Analysis
# ==============================

# Charges distribution
plt.figure()
sns.histplot(df["charges"], kde=True)
plt.title("Charges Distribution")
plt.show()

# Age vs Charges
plt.figure()
sns.scatterplot(x="age", y="charges", data=df)
plt.title("Age vs Charges")
plt.show()

# BMI vs Charges
plt.figure()
sns.scatterplot(x="bmi", y="charges", data=df)
plt.title("BMI vs Charges")
plt.show()

# Smoking vs Charges
plt.figure()
sns.boxplot(x="smoker", y="charges", data=df)
plt.title("Smoker vs Charges")
plt.show()

# Region vs Charges
plt.figure()
sns.boxplot(x="region", y="charges", data=df)
plt.title("Region vs Charges")
plt.show()

# ==============================
# 5 Data Preprocessing
# ==============================

# Convert categorical variables into numerical
df_encoded = pd.get_dummies(df, drop_first=True)

print("\nEncoded Data")
print(df_encoded.head())

# ==============================
# 6 Feature and Target Split
# ==============================

X = df_encoded.drop("charges", axis=1)
y = df_encoded["charges"]

# ==============================
# 7 Train Test Split
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==============================
# 8 Feature Scaling
# ==============================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ==============================
# 9 Linear Regression Model
# ==============================

lr = LinearRegression()

lr.fit(X_train, y_train)

pred_lr = lr.predict(X_test)

rmse_lr = np.sqrt(mean_squared_error(y_test, pred_lr))
mae_lr = mean_absolute_error(y_test, pred_lr)

print("\nLinear Regression Results")
print("RMSE:", rmse_lr)
print("MAE:", mae_lr)

# ==============================
# 10 Random Forest Model
# ==============================

rf = RandomForestRegressor(n_estimators=100, random_state=42)

rf.fit(X_train, y_train)

pred_rf = rf.predict(X_test)

rmse_rf = np.sqrt(mean_squared_error(y_test, pred_rf))
mae_rf = mean_absolute_error(y_test, pred_rf)

print("\nRandom Forest Results")
print("RMSE:", rmse_rf)
print("MAE:", mae_rf)

# ==============================
# 11 Gradient Boosting Model
# ==============================

gb = GradientBoostingRegressor(random_state=42)

gb.fit(X_train, y_train)

pred_gb = gb.predict(X_test)

rmse_gb = np.sqrt(mean_squared_error(y_test, pred_gb))
mae_gb = mean_absolute_error(y_test, pred_gb)

print("\nGradient Boosting Results")
print("RMSE:", rmse_gb)
print("MAE:", mae_gb)

# ==============================
# 12 Model Comparison
# ==============================

results = pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest", "Gradient Boosting"],
    "RMSE": [rmse_lr, rmse_rf, rmse_gb],
    "MAE": [mae_lr, mae_rf, mae_gb]
})

print("\nModel Comparison")
print(results)

# ==============================
# 13 Feature Importance
# ==============================

importance = pd.Series(rf.feature_importances_, index=X.columns)

plt.figure()
importance.sort_values().plot(kind="barh")
plt.title("Feature Importance (Random Forest)")
plt.show()

# ==============================
# 14 Sample Prediction
# ==============================

sample = X_test[0].reshape(1, -1)

prediction = rf.predict(sample)

print("\nSample Predicted Insurance Cost:", prediction[0])
Expected Insight
From this model you will observe:

Smoker has the highest impact on insurance charges

Age and BMI also influence medical cost

Random Forest usually performs better than Linear Regression

If you want, I can also give:

✅ Step-by-step explanation for viva
✅ Project PPT (10–12 slides)
✅ Mini project report (8 pages)
✅ Advanced version with XGBoost (higher accuracy).


give only code

# Install libraries (if needed)
# !pip install pandas numpy seaborn scikit-learn matplotlib

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

# Load dataset
url = "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv"
df = pd.read_csv(url)

print(df.head())
print(df.info())
print(df.describe())

# Check missing values
print(df.isnull().sum())

# Visualization
sns.histplot(df["charges"], kde=True)
plt.show()

sns.boxplot(x="smoker", y="charges", data=df)
plt.show()

sns.scatterplot(x="age", y="charges", data=df)
plt.show()

sns.scatterplot(x="bmi", y="charges", data=df)
plt.show()

# Encode categorical variables
df = pd.get_dummies(df, drop_first=True)

# Feature and target split
X = df.drop("charges", axis=1)
y = df["charges"]

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)
pred_lr = lr.predict(X_test)

rmse_lr = np.sqrt(mean_squared_error(y_test, pred_lr))
mae_lr = mean_absolute_error(y_test, pred_lr)

print("Linear Regression RMSE:", rmse_lr)
print("Linear Regression MAE:", mae_lr)

# Random Forest
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
pred_rf = rf.predict(X_test)

rmse_rf = np.sqrt(mean_squared_error(y_test, pred_rf))
mae_rf = mean_absolute_error(y_test, pred_rf)

print("Random Forest RMSE:", rmse_rf)
print("Random Forest MAE:", mae_rf)

# Gradient Boosting
gb = GradientBoostingRegressor(random_state=42)
gb.fit(X_train, y_train)
pred_gb = gb.predict(X_test)

rmse_gb = np.sqrt(mean_squared_error(y_test, pred_gb))
mae_gb = mean_absolute_error(y_test, pred_gb)

print("Gradient Boosting RMSE:", rmse_gb)
print("Gradient Boosting MAE:", mae_gb)

# Model comparison
results = pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest", "Gradient Boosting"],
    "RMSE": [rmse_lr, rmse_rf, rmse_gb],
    "MAE": [mae_lr, mae_rf, mae_gb]
})

print(results)

# Feature importance
importance = pd.Series(rf.feature_importances_, index=X.columns)
importance.sort_values().plot(kind="barh")
plt.title("Feature Importance")
plt.show()




 Medical Insurance Cost Prediction (Regression) 
Dataset 
https://www.kaggle.com/datasets/mirichoi0218/insurance 
Problem Statement 
Predict insurance charges based on age, BMI, smoking habits, and 
region. 
Target 
charges 
Hint 
Preprocessing 
● Encode smoker and region 
● Normalize BMI
Models 
● Linear Regression 
● Random Forest 
● Gradient Boosting 
Evaluation 
● RMSE 
● MAE 
Insight 
Smoking strongly impacts insurance cost. 

Here is a simple explanation and workflow for the project Medical Insurance Cost Prediction (Regression). This will help you for assignment / project explanation.

Medical Insurance Cost Prediction (Regression)
1. Dataset
Dataset link:
Medical Cost Personal Dataset

It contains information about people and their medical insurance charges.

Features in Dataset
Feature	Description
age	Age of the person
sex	Gender (male/female)
bmi	Body Mass Index
children	Number of children
smoker	Whether the person smokes or not
region	Residential region
charges	Medical insurance cost (Target variable)
2. Problem Statement
The goal is to predict the medical insurance charges of a person based on factors like:

Age

BMI

Smoking habits

Region

Number of children

Gender

This is a Regression Problem because the output (charges) is a continuous numeric value.

3. Target Variable
Target: charges

The model will learn patterns and estimate future insurance costs.

4. Data Preprocessing
Before training models, data must be prepared.

1️⃣ Encode Categorical Variables
Convert text values into numbers.

Example:

smoker: yes → 1
smoker: no → 0
Region encoding using One Hot Encoding

Example:

region_northwest
region_southeast
region_southwest
region_northeast
2️⃣ Normalize BMI
Normalization helps models learn better because values are on the same scale.

Example using StandardScaler

BMI = (BMI - mean) / standard deviation
5. Models Used
1️⃣ Linear Regression
A simple regression model that finds a linear relationship between input variables and insurance charges.

Formula:

y
=
b
0
+
b
1
x
1
+
b
2
x
2
+
.
.
.
+
b
n
x
n
y=b0+b1x1+b2x2+...+bnxn
Advantages:

Easy to understand

Fast training

2️⃣ Random Forest Regression
An ensemble model that combines many decision trees.

Advantages:

Handles complex relationships

Less overfitting

High accuracy

3️⃣ Gradient Boosting Regression
A boosting algorithm that builds models sequentially and corrects previous errors.

Advantages:

Very powerful for prediction

Often higher accuracy

6. Evaluation Metrics
RMSE (Root Mean Squared Error)
Formula:

R
M
S
E
=
∑
(
y
−
y
^
)
2
n
RMSE= 
n
∑(y− 
y
^
​
 ) 
2
 
​
 
​
 
Meaning:

Measures average prediction error

Lower RMSE = better model

MAE (Mean Absolute Error)
Formula:

M
A
E
=
∑
∣
y
−
y
^
∣
n
MAE= 
n
∑∣y− 
y
^
​
 ∣
​
 
Meaning:

Average absolute difference between predicted and actual charges

Lower MAE = better predictions.

7. Key Insight
One important finding:

Smoking has a major impact on insurance cost.

Example:

Smoker	Average Charges
Non-Smoker	Low
Smoker	Very High
This means insurance companies charge more for smokers due to health risks.

8. Simple Workflow
Load dataset

Check missing values

Encode categorical features

Normalize BMI

Split dataset (Train/Test)

Train models

Linear Regression

Random Forest

Gradient Boosting

Evaluate using RMSE & MAE

Compare results

9. Simple Python Code (Example)
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Load dataset
df = pd.read_csv("insurance.csv")

# Encode categorical data
df = pd.get_dummies(df, drop_first=True)

# Split data
X = df.drop("charges", axis=1)
y = df["charges"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
pred = model.predict(X_test)

# Evaluation
rmse = mean_squared_error(y_test, pred, squared=False)
mae = mean_absolute_error(y_test, pred)

print("RMSE:", rmse)
print("MAE:", mae)
✅ If you want, I can also give:

Full project code (Random Forest + Gradient Boosting)

EDA graphs for the project

Step-by-step explanation for viva

Mini project report (PDF format).


# Install dependencies as needed:
# pip install kagglehub[pandas-datasets]
import kagglehub
from kagglehub import KaggleDatasetAdapter

# Set the path to the file you'd like to load
file_path = ""

# Load the latest version
df = kagglehub.load_dataset(
  KaggleDatasetAdapter.PANDAS,
  "mirichoi0218/insurance",
  file_path,
  # Provide any additional arguments like 
  # sql_query or pandas_kwargs. See the 
  # documenation for more information:
  # https://github.com/Kaggle/kagglehub/blob/main/README.md#kaggledatasetadapterpandas
)

print("First 5 records:", df.head())

give me the link for this dataset

Here is the direct dataset link you need:

🔗 Insurance Dataset (Kaggle):
Open the Medical Insurance Dataset on Kaggle

This dataset is commonly called the Medical Cost Personal Dataset, which contains 1338 rows and 7 columns including age, BMI, smoking status, region, and insurance charges. 

Columns in the dataset
age – Age of the person

sex – Gender (male/female)

bmi – Body Mass Index

children – Number of children

smoker – Smoking habit (yes/no)

region – Residential region

charges – Medical insurance cost (target variable)

Direct CSV file (for Python)
You can also directly load the CSV:

https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv
Example:

import pandas as pd

df = pd.read_csv("https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv")
print(df.head())
✅ If you want, I can also give:

Complete Jupyter Notebook code for this project

EDA graphs + model comparison

Best model (Random Forest / Gradient Boosting) code for your assignment.


complete google colab code

Here is the complete Google Colab code for the project Medical Insurance Cost Prediction (Regression) using:

Linear Regression

Random Forest

Gradient Boosting

Evaluation using RMSE and MAE

Dataset: Medical Cost Personal Dataset

Step 1 — Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
Step 2 — Load Dataset
url = "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv"

df = pd.read_csv(url)

df.head()
Step 3 — Explore Dataset
df.info()
df.describe()
df.isnull().sum()
Step 4 — Data Visualization (EDA)
Charges Distribution
sns.histplot(df["charges"], kde=True)
plt.show()
Smoking vs Charges
sns.boxplot(x="smoker", y="charges", data=df)
plt.show()
Age vs Charges
sns.scatterplot(x="age", y="charges", data=df)
plt.show()
Step 5 — Encode Categorical Variables
df = pd.get_dummies(df, drop_first=True)

df.head()
Step 6 — Feature and Target Split
X = df.drop("charges", axis=1)
y = df["charges"]
Step 7 — Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
Step 8 — Normalize BMI (Scaling)
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
Step 9 — Linear Regression Model
lr = LinearRegression()

lr.fit(X_train, y_train)

pred_lr = lr.predict(X_test)

rmse_lr = np.sqrt(mean_squared_error(y_test, pred_lr))
mae_lr = mean_absolute_error(y_test, pred_lr)

print("Linear Regression RMSE:", rmse_lr)
print("Linear Regression MAE:", mae_lr)
Step 10 — Random Forest Model
rf = RandomForestRegressor()

rf.fit(X_train, y_train)

pred_rf = rf.predict(X_test)

rmse_rf = np.sqrt(mean_squared_error(y_test, pred_rf))
mae_rf = mean_absolute_error(y_test, pred_rf)

print("Random Forest RMSE:", rmse_rf)
print("Random Forest MAE:", mae_rf)
Step 11 — Gradient Boosting Model
gb = GradientBoostingRegressor()

gb.fit(X_train, y_train)

pred_gb = gb.predict(X_test)

rmse_gb = np.sqrt(mean_squared_error(y_test, pred_gb))
mae_gb = mean_absolute_error(y_test, pred_gb)

print("Gradient Boosting RMSE:", rmse_gb)
print("Gradient Boosting MAE:", mae_gb)
Step 12 — Model Comparison
results = pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest", "Gradient Boosting"],
    "RMSE": [rmse_lr, rmse_rf, rmse_gb],
    "MAE": [mae_lr, mae_rf, mae_gb]
})

results
Step 13 — Feature Importance (Random Forest)
feature_importance = pd.Series(rf.feature_importances_, index=X.columns)

feature_importance.sort_values().plot(kind="barh")
plt.title("Feature Importance")
plt.show()
Final Insight
Important observations:

Smoking strongly increases insurance charges

Age and BMI also impact costs

Random Forest or Gradient Boosting usually perform better than Linear Regression

If you want, I can also give you:

✅ Full Mini Project Report (8–10 pages)
✅ EDA Visualizations for Presentation
✅ Viva Questions + Answers for this project
✅ Confusion Matrix / Model comparison explanation for exams.


give full code

Here is the FULL Google Colab Code (End-to-End) for the project Medical Insurance Cost Prediction (Regression) using:

Data Loading

EDA (Visualization)

Preprocessing

Feature Scaling

Linear Regression

Random Forest

Gradient Boosting

Model Evaluation (RMSE, MAE)

Dataset: Medical Cost Personal Dataset

Complete Google Colab Code
# ==============================
# 1 Import Libraries
# ==============================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

# ==============================
# 2 Load Dataset
# ==============================

url = "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv"
df = pd.read_csv(url)

print("First 5 rows")
print(df.head())

# ==============================
# 3 Dataset Information
# ==============================

print("\nDataset Info")
print(df.info())

print("\nStatistical Summary")
print(df.describe())

print("\nMissing Values")
print(df.isnull().sum())

# ==============================
# 4 Exploratory Data Analysis
# ==============================

# Charges distribution
plt.figure()
sns.histplot(df["charges"], kde=True)
plt.title("Charges Distribution")
plt.show()

# Age vs Charges
plt.figure()
sns.scatterplot(x="age", y="charges", data=df)
plt.title("Age vs Charges")
plt.show()

# BMI vs Charges
plt.figure()
sns.scatterplot(x="bmi", y="charges", data=df)
plt.title("BMI vs Charges")
plt.show()

# Smoking vs Charges
plt.figure()
sns.boxplot(x="smoker", y="charges", data=df)
plt.title("Smoker vs Charges")
plt.show()

# Region vs Charges
plt.figure()
sns.boxplot(x="region", y="charges", data=df)
plt.title("Region vs Charges")
plt.show()

# ==============================
# 5 Data Preprocessing
# ==============================

# Convert categorical variables into numerical
df_encoded = pd.get_dummies(df, drop_first=True)

print("\nEncoded Data")
print(df_encoded.head())

# ==============================
# 6 Feature and Target Split
# ==============================

X = df_encoded.drop("charges", axis=1)
y = df_encoded["charges"]

# ==============================
# 7 Train Test Split
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==============================
# 8 Feature Scaling
# ==============================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ==============================
# 9 Linear Regression Model
# ==============================

lr = LinearRegression()

lr.fit(X_train, y_train)

pred_lr = lr.predict(X_test)

rmse_lr = np.sqrt(mean_squared_error(y_test, pred_lr))
mae_lr = mean_absolute_error(y_test, pred_lr)

print("\nLinear Regression Results")
print("RMSE:", rmse_lr)
print("MAE:", mae_lr)

# ==============================
# 10 Random Forest Model
# ==============================

rf = RandomForestRegressor(n_estimators=100, random_state=42)

rf.fit(X_train, y_train)

pred_rf = rf.predict(X_test)

rmse_rf = np.sqrt(mean_squared_error(y_test, pred_rf))
mae_rf = mean_absolute_error(y_test, pred_rf)

print("\nRandom Forest Results")
print("RMSE:", rmse_rf)
print("MAE:", mae_rf)

# ==============================
# 11 Gradient Boosting Model
# ==============================

gb = GradientBoostingRegressor(random_state=42)

gb.fit(X_train, y_train)

pred_gb = gb.predict(X_test)

rmse_gb = np.sqrt(mean_squared_error(y_test, pred_gb))
mae_gb = mean_absolute_error(y_test, pred_gb)

print("\nGradient Boosting Results")
print("RMSE:", rmse_gb)
print("MAE:", mae_gb)

# ==============================
# 12 Model Comparison
# ==============================

results = pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest", "Gradient Boosting"],
    "RMSE": [rmse_lr, rmse_rf, rmse_gb],
    "MAE": [mae_lr, mae_rf, mae_gb]
})

print("\nModel Comparison")
print(results)

# ==============================
# 13 Feature Importance
# ==============================

importance = pd.Series(rf.feature_importances_, index=X.columns)

plt.figure()
importance.sort_values().plot(kind="barh")
plt.title("Feature Importance (Random Forest)")
plt.show()

# ==============================
# 14 Sample Prediction
# ==============================

sample = X_test[0].reshape(1, -1)

prediction = rf.predict(sample)

print("\nSample Predicted Insurance Cost:", prediction[0])
Expected Insight
From this model you will observe:

Smoker has the highest impact on insurance charges

Age and BMI also influence medical cost

Random Forest usually performs better than Linear Regression

If you want, I can also give:

✅ Step-by-step explanation for viva
✅ Project PPT (10–12 slides)
✅ Mini project report (8 pages)
✅ Advanced version with XGBoost (higher accuracy).


give only code

# Install libraries (if needed)
# !pip install pandas numpy seaborn scikit-learn matplotlib

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

# Load dataset
url = "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv"
df = pd.read_csv(url)

print(df.head())
print(df.info())
print(df.describe())

# Check missing values
print(df.isnull().sum())

# Visualization
sns.histplot(df["charges"], kde=True)
plt.show()

sns.boxplot(x="smoker", y="charges", data=df)
plt.show()

sns.scatterplot(x="age", y="charges", data=df)
plt.show()

sns.scatterplot(x="bmi", y="charges", data=df)
plt.show()

# Encode categorical variables
df = pd.get_dummies(df, drop_first=True)

# Feature and target split
X = df.drop("charges", axis=1)
y = df["charges"]

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)
pred_lr = lr.predict(X_test)

rmse_lr = np.sqrt(mean_squared_error(y_test, pred_lr))
mae_lr = mean_absolute_error(y_test, pred_lr)

print("Linear Regression RMSE:", rmse_lr)
print("Linear Regression MAE:", mae_lr)

# Random Forest
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
pred_rf = rf.predict(X_test)

rmse_rf = np.sqrt(mean_squared_error(y_test, pred_rf))
mae_rf = mean_absolute_error(y_test, pred_rf)

print("Random Forest RMSE:", rmse_rf)
print("Random Forest MAE:", mae_rf)

# Gradient Boosting
gb = GradientBoostingRegressor(random_state=42)
gb.fit(X_train, y_train)
pred_gb = gb.predict(X_test)

rmse_gb = np.sqrt(mean_squared_error(y_test, pred_gb))
mae_gb = mean_absolute_error(y_test, pred_gb)

print("Gradient Boosting RMSE:", rmse_gb)
print("Gradient Boosting MAE:", mae_gb)

# Model comparison
results = pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest", "Gradient Boosting"],
    "RMSE": [rmse_lr, rmse_rf, rmse_gb],
    "MAE": [mae_lr, mae_rf, mae_gb]
})

print(results)

# Feature importance
importance = pd.Series(rf.feature_importances_, index=X.columns)
importance.sort_values().plot(kind="barh")
plt.title("Feature Importance")
plt.show()


