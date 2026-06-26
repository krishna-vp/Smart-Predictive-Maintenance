from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("model.pkl")
print("Model Loaded Successfully")

scaler = joblib.load("scaler.pkl")
print("Scaler Loaded Successfully")

@app.route('/')
def home():
    return render_template("index.html")


@app.route('/predict', methods=['GET', 'POST'])
def predict():

    if request.method == 'POST':

        try:

        
            machine_type = request.form["type"]
            print(machine_type)

            air_temp = float(request.form["air_temp"])
            print(air_temp)

            process_temp = float(request.form["process_temp"])
            print(process_temp)

            rotational_speed = float(request.form["rotational_speed"])
            print(rotational_speed)

            torque = float(request.form["torque"])
            print(torque)

            tool_wear = float(request.form["tool_wear"])
            print(tool_wear)


            if machine_type == "H":
                machine_type = 0

            elif machine_type == "L":
                machine_type = 1

            else:
                machine_type = 2

            details = [
                machine_type,
                air_temp,
                process_temp,
                rotational_speed,
                torque,
                tool_wear
            ]

            print(details)

            data = np.array(details).reshape(1, -1)

            print(data)
            print(data.shape)

            data_scaled = scaler.transform(data)

            # Prediction

            prediction = model.predict(data_scaled)

            print(prediction)

            if prediction[0] == 1:

                result = "⚠️ Machine Failure Predicted"

            else:

                result = "✅ No Machine Failure"

            return render_template(
                "index.html",
                prediction_text=result
            )

        except Exception as e:

            return render_template(
                "index.html",
                prediction_text=f"Error : {str(e)}"
            )


import os

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)