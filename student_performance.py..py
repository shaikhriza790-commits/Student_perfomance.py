
import pandas as pd

# Load student dataset
file_path =r"C:\Users\shaik\OneDrive\Documents\student\student-mat.csv"

df = pd.read_csv(file_path, sep=";")

# Display first five records
print("STUDENT PERFORMANCE DATASET")
print(df.head())

# Display dataset shape
print("\nDataset Shape:")
print(df.shape)

# Display column names
print("\nColumn Names:")
print(df.columns.tolist())

# Display dataset information
print("\nDataset Information:")
df.info()

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Statistical summary
print("\nStatistical Summary:")
print(df.describe())

import matplotlib.pyplot as plt

# 1. Average student marks
print("\nAVERAGE STUDENT MARKS")
print("First Grade Average:", df["G1"].mean())
print("Second Grade Average:", df["G2"].mean())
print("Final Grade Average:", df["G3"].mean())

# 2. Highest and lowest final marks
print("\nFINAL GRADE ANALYSIS")
print("Highest Marks:", df["G3"].max())
print("Lowest Marks:", df["G3"].min())

# 3. Number of students
print("\nTOTAL STUDENTS:", len(df))

# 4. Average marks according to study time
print("\nSTUDY TIME AND PERFORMANCE")
print(df.groupby("studytime")["G3"].mean())

# 5. Average marks according to absences
print("\nABSENCES AND PERFORMANCE")
print(df.groupby("absences")["G3"].mean().head(10))

# 6. Average marks according to age
print("\nAGE AND PERFORMANCE")
print(df.groupby("age")["G3"].mean())


# GRAPH 1: Distribution of Final Grades

plt.figure(figsize=(8,5))
plt.hist(df["G3"], bins=10, edgecolor="black")
plt.title("Distribution of Student Final Grades")
plt.xlabel("Final Marks")
plt.ylabel("Number of Students")
plt.grid(axis="y")
plt.show()


# GRAPH 2: Study Time vs Final Grades

study_marks = df.groupby("studytime")["G3"].mean()

plt.figure(figsize=(8,5))
plt.bar(study_marks.index, study_marks.values,
        edgecolor="black")
plt.title("Study Time vs Student Performance")
plt.xlabel("Study Time")
plt.ylabel("Average Final Marks")
plt.show()


# GRAPH 3: Absences vs Final Grades

plt.figure(figsize=(8,5))
plt.scatter(df["absences"], df["G3"])
plt.title("Absences vs Final Grades")
plt.xlabel("Number of Absences")
plt.ylabel("Final Marks")
plt.grid(True)
plt.show()


# GRAPH 4: Age vs Final Grades

age_marks = df.groupby("age")["G3"].mean()

plt.figure(figsize=(8,5))
plt.plot(age_marks.index, age_marks.values,
         marker="o")
plt.title("Age vs Student Performance")
plt.xlabel("Student Age")
plt.ylabel("Average Final Marks")
plt.grid(True)
plt.show()


# STEP 5: DATA CLEANING AND PREPROCESSING

# 1. Check missing values
print("\nCHECKING MISSING VALUES")
print(df.isnull().sum().sum())

# 2. Check duplicate records
print("\nCHECKING DUPLICATE RECORDS")
print("Duplicate Records:", df.duplicated().sum())

# 3. Remove duplicate records
df = df.drop_duplicates()

# 4. Separate input features and target variable
X = df.drop("G3", axis=1)
y = df["G3"]

# 5. Convert categorical data into numerical data
X = pd.get_dummies(X, drop_first=True)

# 6. Split dataset into training and testing data
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 7. Display the results
print("\nDATA PREPROCESSING RESULTS")

print("Total Records:", len(df))
print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

print("Input Features:", X.shape[1])
print("Target Variable: G3")

print("\nPreprocessing Completed Successfully!")


# STEP 6: MACHINE LEARNING MODEL TRAINING

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

# 1. Create Linear Regression model
model = LinearRegression()

# 2. Train the model
model.fit(X_train, y_train)

print("\nMODEL TRAINED SUCCESSFULLY!")

# 3. Predict student final grades
y_pred = model.predict(X_test)

# 4. Compare actual and predicted grades
results = pd.DataFrame({
    "Actual Marks": y_test.values,
    "Predicted Marks": np.round(y_pred, 2)
})

print("\nACTUAL VS PREDICTED STUDENT MARKS")
print(results.head(10))

# 5. Evaluate model performance
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nMODEL PERFORMANCE")
print("Mean Absolute Error (MAE):", round(mae, 2))
print("Mean Squared Error (MSE):", round(mse, 2))
print("Root Mean Squared Error (RMSE):", round(rmse, 2))
print("R2 Score:", round(r2, 2))
print("R2 Accuracy Percentage:", round(r2 * 100, 2), "%")


# GRAPH: ACTUAL VS PREDICTED MARKS

plt.figure(figsize=(8, 5))

plt.scatter(y_test, y_pred)

plt.plot(
    [0, 20],
    [0, 20],
    linestyle="--"
)

plt.title("Actual Marks vs Predicted Marks")
plt.xlabel("Actual Final Marks")
plt.ylabel("Predicted Final Marks")
plt.grid(True)

plt.show()


# STEP 7: PREDICT PERFORMANCE FOR A NEW STUDENT

# Create new student details
new_student = pd.DataFrame([{
    "age": 17,
    "Medu": 3,
    "Fedu": 2,
    "studytime": 3,
    "failures": 0,
    "absences": 2,
    "G1": 12,
    "G2": 14
}])

# Add missing columns required by the model
new_student = pd.get_dummies(new_student)

new_student = new_student.reindex(
    columns=X_train.columns,
    fill_value=0
)

# Predict final grade
predicted_marks = model.predict(new_student)

print("\nNEW STUDENT PERFORMANCE PREDICTION")
print("Age:", 17)
print("Study Time:", 3)
print("Previous First Grade:", 12)
print("Previous Second Grade:", 14)
print("Predicted Final Grade:", round(predicted_marks[0], 2))

