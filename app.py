import os
import pickle

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "svc.pkl")
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# Text shown to the user -> number the model receives.
# Check these against the encoding used in your training notebook.
YES_NO = {"No": 0, "Yes": 1}
CHOICES = {
    "Gender": ("Gender", {"Female": 0, "Male": 1}),
    "Married": ("Married", YES_NO),
    "Dependents": ("Dependents", {"0": 0, "1": 1, "2": 2, "3 or more": 3}),
    "Education": ("Education", {"Graduate": 0, "Not graduate": 1}),
    "Self_Employed": ("Self-employed", YES_NO),
    "Credit_History": ("Credit history", {"Meets guidelines": 1, "Does not meet guidelines": 0}),
    "Property_Area": ("Property area", {"Rural": 0, "Semiurban": 1, "Urban": 2}),
}
# name: (label, minimum, example)
NUMBERS = {
    "ApplicantIncome": ("Applicant monthly income", 0, 5000),
    "CoapplicantIncome": ("Co-applicant monthly income", 0, 1500),
    "LoanAmount": ("Loan amount (in thousands)", 1, 128),
    "Loan_Amount_Term": ("Loan term (months)", 1, 360),
}

PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Loan eligibility check</title>
<link href="https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700&display=swap" rel="stylesheet">
<style>
  :root { --ink:#102a43; --teal:#0f766e; --mint:#d8f3ea; --gold:#f2b134; --rose:#ffe1e1; --bg:#eef4f7; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:Sora,Segoe UI,sans-serif; background:var(--bg); color:var(--ink); }
  header { background:linear-gradient(120deg,var(--ink),var(--teal)); color:#fff; padding:40px 20px 100px; }
  .wrap { max-width:820px; margin:auto; }
  h1 { margin:0 0 8px; font-size:2rem; }
  header p { margin:0; line-height:1.6; }
  main { max-width:860px; margin:-64px auto 40px; padding:0 20px; }
  .card { background:#fff; border-radius:16px; padding:28px; border-top:6px solid var(--gold);
          box-shadow:0 12px 32px rgba(16,42,67,.14); }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:18px; }
  label { display:block; font-size:.85rem; font-weight:600; margin-bottom:6px; }
  input, select { width:100%; padding:11px 12px; font:inherit; color:var(--ink);
                  background:#fff; border:1px solid #bcccdc; border-radius:8px; }
  input:focus, select:focus, button:focus-visible { outline:3px solid var(--gold); outline-offset:1px; }
  button { width:100%; margin-top:26px; padding:14px; font:inherit; font-weight:700; cursor:pointer;
           color:#fff; background:var(--teal); border:0; border-radius:8px; }
  button:hover { background:var(--ink); }
  .result { margin-bottom:22px; padding:18px; border-radius:10px; font-weight:600; }
  .yes { background:var(--mint); border-left:6px solid var(--teal); }
  .no { background:var(--rose); border-left:6px solid #c53030; }
</style>
</head>
<body>
<header><div class="wrap">
  <h1>Loan eligibility check</h1>
  <p>Enter the applicant's details to see what the model predicts.</p>
</div></header>
<main><div class="card">
  {% if error %}<div class="result no" role="alert">{{ error }}</div>{% endif %}
  {% if result == "Y" %}<div class="result yes" role="status">Prediction: loan likely to be approved.</div>{% endif %}
  {% if result == "N" %}<div class="result no" role="status">Prediction: loan likely to be rejected.</div>{% endif %}
  <form method="post">
    <div class="grid">
      {% for name, (label, options) in choices.items() %}
      <div>
        <label for="{{ name }}">{{ label }}</label>
        <select id="{{ name }}" name="{{ name }}">
          {% for text in options %}
          <option {% if values.get(name) == text %}selected{% endif %}>{{ text }}</option>
          {% endfor %}
        </select>
      </div>
      {% endfor %}
      {% for name, (label, low, example) in numbers.items() %}
      <div>
        <label for="{{ name }}">{{ label }}</label>
        <input id="{{ name }}" name="{{ name }}" type="number" step="any" min="{{ low }}" required
               placeholder="e.g. {{ example }}" value="{{ values.get(name, '') }}">
      </div>
      {% endfor %}
    </div>
    <button type="submit">Check eligibility</button>
  </form>
</div></main>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():
    result = error = None
    if request.method == "POST":
        try:
            row = {name: options[request.form[name]] for name, (_, options) in CHOICES.items()}
            for name, (label, low, _) in NUMBERS.items():
                value = float(request.form[name])
                if not low <= value < float("inf"):
                    raise ValueError
                row[name] = value
            data = pd.DataFrame([row], columns=model.feature_names_in_)
            result = model.predict(data)[0]
        except (KeyError, ValueError):
            error = "Fill in every field with a valid number (no negative values), then try again."
    return render_template_string(PAGE, choices=CHOICES, numbers=NUMBERS,
                                  values=request.form, result=result, error=error)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))