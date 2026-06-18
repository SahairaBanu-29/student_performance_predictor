import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

data = pd.read_csv("student_data.csv")

x = data[['Hours_Studied', 'Attendance']]
y = data['Marks']

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 42)

model = LinearRegression()

model.fit(x_train, y_train)

y_pred = model.predict(x_test)
score = r2_score(y_test, y_pred)
print("R2 Score : ", score)

hours = float(input("Enter hours studied : "))
attendance = float(input("Enter attendance percentage : "))

prediction = model.predict([[hours, attendance]])

print("Predicted marks : ", round(prediction[0],2))