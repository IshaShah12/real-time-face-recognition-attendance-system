from flask import Flask, render_template
import pandas as pd

app = Flask(__name__)

@app.route("/")
def home():
    df = pd.read_csv("attendance_master.csv")
    return render_template("index.html", tables=[df.to_html(classes='data')])

if __name__ == "__main__":
    # app.run(debug=True)
    app.run(host = "0.0.0.0", port=5000)