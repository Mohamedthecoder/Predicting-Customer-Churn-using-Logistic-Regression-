import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScalaer, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import  accuracy_score , confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns



### Simulated Data for customer churn
data = {
    'Age': [25, 45, 39, 50, 30, 28, 55, 23, 40, 35],
    'MonthlyCharges': [50, 80, 70, 100, 60, 55, 90, 45, 75, 65],
    'Contract': ['Month-to-month', 'Two year', 'Month-to-month', 'One year', 'Two year',
                 'Month-to-month', 'One year', 'Month-to-month', 'Two year', 'One year'],
    'Tenure': [1, 24, 5, 18, 36, 3, 20, 2, 28, 12],
    'Churn': ['Yes', 'No', 'Yes', 'No', 'No', 'Yes', 'No', 'Yes', 'No', 'No']
}


df = pd.DataFrame(data)


### Exploring first 5 rows of the data
print(df.head())

### Exploring the data types of the columns
print(df.dtypes)

### Exploring the summary statistics of the data
print(df.describe())



import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import  accuracy_score , confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns



### Simulated Data for customer churn
data = {
    'Age': [25, 45, 39, 50, 30, 28, 55, 23, 40, 35],
    'MonthlyCharges': [50, 80, 70, 100, 60, 55, 90, 45, 75, 65],
    'Contract': ['Month-to-month', 'Two year', 'Month-to-month', 'One year', 'Two year',
                 'Month-to-month', 'One year', 'Month-to-month', 'Two year', 'One year'],
    'Tenure': [1, 24, 5, 18, 36, 3, 20, 2, 28, 12],
    'Churn': ['Yes', 'No', 'Yes', 'No', 'No', 'Yes', 'No', 'Yes', 'No', 'No']
}


df = pd.DataFrame(data)


### Exploring first 5 rows of the data
print(df.head())

### Exploring the data types of the columns
print(df.dtypes)

### Exploring the summary statistics of the data
print(df.describe())



### 2- Encode Categorical Values 
le = LabelEncoder()
df['Contract'] = le.fit_transform(df['Contract'])
df['Churn'] = le.fit_transform(df['Churn'])


## 3- Splitting the data into features and target
X = df.drop('Churn', axis=1)
y = df['Churn']


### 4- Scale Features 
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

## 5- Splitting the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)


## 5- Training the model
model = LogisticRegression()
model.fit(X_train, y_train)


### Predicting customer decision to churn or stay
y_pred = model.predict(X_test)


### Evaluating the model
print('Accuracy:', accuracy_score(y_test, y_pred))
print(" Classification Report /n : ",  classification_report(y_test, y_pred))




cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', xticklabels=['No', 'Yes'], yticklabels=['No', 'Yes'])
plt.title("Confusion Matrix - Customer Churn")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()






