from flask import Flask, render_template, request
import pandas as pd
import pickle
import numpy as np
import os

app = Flask(__name__)
data = pd.read_csv("clean_data.csv")
pipe = pickle.load(open('RidgeModel.pkl','rb'))

@app.route('/')
def index():
    locations = sorted(data['location'].unique())
    return render_template('index.html', locations=locations)

@app.route('/predict', methods=['POST'])
def predict():
    locations = request.form.get('location')
    bhk = request.form.get('bhk')
    bath = request.form.get('bath')
    sqft = request.form.get('total_sqft')

    print(locations, bhk, bath, sqft)
    input = pd.DataFrame([[locations, sqft, bath, bhk]], columns=['location','total_sqft','bath','bhk'])
    prediction = pipe.predict(input)[0] * 100000

    result = np.round(prediction, 2)

    return render_template('index.html', locations=locations, prediction=result)

if __name__ == "__main__":
    port = int(os.environ.get('POST',5001))
    app.run(host='0.0.0.0',port=port)