import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
import numpy as np

st.title("📚 Student Performance Predictor")
st.write("Predict student marks using ML")

data = pd.read_csv("student_data.csv")

x = data[["Hours_Studied", "Attendance", "Previous_Marks"]]
y = data["Marks"]

model = LinearRegression()
model.fit(x,y)

hours = st.number_input(
    "Hours Studied",
    min_value = 0.0,
    max_value = 24.0,
    value = 5.0
)

attendance = st.number_input(
    "Attendance Percentage",
    min_value = 0.0,
    max_value = 100.0,
    value = 75.0
)

previous_marks = st.number_input(
    "Previous Marks",
    min_value = 0.0,
    max_value = 100.0,
    value = 60.0
)

if st.button("Predict"):

    prediction = model.predict(
        [[hours, attendance, previous_marks]]
    )[0]

    prediction = round(prediction, 2)

    st.success(f"🎯 Predicted Marks: {prediction}")

    if prediction >= 90:
        category = "Excellent 🤩"
        st.balloons()

    elif prediction >= 75:
        category = "Good 👍"

    elif prediction >= 50:
        category = "Average 🙂"

    else:
        category = "Needs Improvement 📚💪🏻"

    st.subheader(f"Performance: {category}")

    progress_value = min(int(prediction), 100)

    st.progress(progress_value)


    future_prediction = model.predict(
        [[hours + 1, attendance, previous_marks]]
    )[0]

    increase = round(
        future_prediction - prediction, 
        2
    )

    st.info(
        f"📈 Studying 1 extra hour may increase marks by approximately {increase}"
    )

    if prediction < 90:
        
        needed_hours = hours

        while needed_hours <= 24:

            temp = model.predict(
                [[needed_hours, attendance, previous_marks]]
            )[0]

            if temp >= 90:
                break

            needed_hours += 1

        extra_needed = max(
            0,
            round(needed_hours - hours, 1)
        )

        st.warning(
            f"💡 To reach around 90 marks, try studying about {extra_needed} more hour(s)."
        )

    st.subheader("📊 Study Hours vs Predicted Marks")

    graph_hours = np.arange(1, 13)

    graph_Predictions = []

    for h in graph_hours:

        score = model.predict(
            [[h, attendance, previous_marks]]
        )[0]

        graph_Predictions.append(score)

    graph_df = pd.DataFrame({
        "Hours Studied": graph_hours,
        "Predicted Marks": graph_Predictions
    })

    st.line_chart(
        graph_df.set_index("Hours Studied")
    )

    

