import gradio as gr
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import lightgbm as lgb
import os

DATA_FILE = "loan_data.csv"
MODEL_FILE = "loan_model.txt"

CATEGORICAL_COLS = [
    "Gender", "Married", "Dependents", "Education",
    "Self_Employed", "Property_Area"
]

# ---------- Ensure dataset ----------
def ensure_dataset():
    if not os.path.exists(DATA_FILE):
        gr.Warning("No dataset found, generating one...")
        # Generate synthetic dataset like generating_dataset.py
        np.random.seed(42)
        num_samples = 1000
        names = [f"Name{i}" for i in range(1, num_samples+1)]
        genders = np.random.choice(['Male','Female'], num_samples)
        married = np.random.choice(['Yes','No'], num_samples)
        dependents = np.random.choice(['0','1','2','3+'], num_samples)
        education = np.random.choice(['Graduate','Not Graduate'], num_samples)
        self_emp = np.random.choice(['Yes','No'], num_samples)
        applicant_income = np.random.randint(1500,25000,num_samples)
        co_income = np.random.randint(0,15000,num_samples)
        loan_amount = np.random.randint(50,700,num_samples)
        loan_term = np.random.choice([360,180,120,84,60], num_samples)
        credit_history = np.random.choice([1,0], num_samples, p=[0.8,0.2])
        property_area = np.random.choice(['Urban','Rural','Semiurban'], num_samples)
        loan_status = np.random.choice(['Y','N'], num_samples, p=[0.7,0.3])

        df = pd.DataFrame({
            "Name": names, "Gender": genders, "Married": married,
            "Dependents": dependents, "Education": education,
            "Self_Employed": self_emp, "ApplicantIncome": applicant_income,
            "CoapplicantIncome": co_income, "LoanAmount": loan_amount,
            "Loan_Amount_Term": loan_term, "Credit_History": credit_history,
            "Property_Area": property_area, "Loan_Status": loan_status
        })
        df.to_csv(DATA_FILE, index=False)

ensure_dataset()

# ---------- Load & train model ----------
def train_model():
    data = pd.read_csv(DATA_FILE)
    # Encode categoricals
    encoders = {}
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        data[col] = le.fit_transform(data[col].astype(str))
        encoders[col] = le
    data["Loan_Status"] = data["Loan_Status"].map({"N":0,"Y":1}).astype(int)

    features = ['Gender','Married','Dependents','Education','Self_Employed',
                'ApplicantIncome','CoapplicantIncome','LoanAmount',
                'Loan_Amount_Term','Credit_History','Property_Area']
    X = data[features]
    y = data["Loan_Status"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    model = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.1, random_state=42)
    model.fit(X_train, y_train)
    model.booster_.save_model(MODEL_FILE)
    return model, encoders

model, encoders = train_model()

# ---------- Functions for Gradio ----------
def add_new_person(name, gender, married, dependents, education,
                   self_employed, applicant_income, co_income,
                   loan_amount, loan_term, credit_history,
                   property_area):
    if not name:
        return "⚠️ Name is required."
    # Predict using model
    row = {
        "Gender": encoders["Gender"].transform([gender])[0],
        "Married": encoders["Married"].transform([married])[0],
        "Dependents": encoders["Dependents"].transform([dependents])[0],
        "Education": encoders["Education"].transform([education])[0],
        "Self_Employed": encoders["Self_Employed"].transform([self_employed])[0],
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": co_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_term,
        "Credit_History": credit_history,
        "Property_Area": encoders["Property_Area"].transform([property_area])[0]
    }
    X = pd.DataFrame([row])
    pred = model.predict(X)[0]
    status = "Y" if pred == 1 else "N"

    # Append to dataset
    df = pd.DataFrame([{
        "Name": name, "Gender": gender, "Married": married,
        "Dependents": dependents, "Education": education,
        "Self_Employed": self_employed, "ApplicantIncome": applicant_income,
        "CoapplicantIncome": co_income, "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_term, "Credit_History": credit_history,
        "Property_Area": property_area, "Loan_Status": status
    }])
    df.to_csv(DATA_FILE, mode='a', header=False, index=False)
    return f"✅ Applicant '{name}' added successfully. Loan Prediction: **{'APPROVED' if status=='Y' else 'REJECTED'}**"

def check_status(name):
    data = pd.read_csv(DATA_FILE)
    person = data[data["Name"].str.lower() == name.lower()]
    if person.empty:
        return f"⚠️ No record found for '{name}'."
    last = person.iloc[-1]
    return f"📋 Loan status for **{name}**: **{'APPROVED ✅' if last['Loan_Status']=='Y' else 'REJECTED ❌'}**"

# ---------- Gradio UI ----------
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🏦 Loan Application System\nAdd Applicants • Predict Loan • Check Status")

    with gr.Tab("➕ Add Applicant"):
        name = gr.Textbox(label="Name", placeholder="Applicant name")
        gender = gr.Radio(["Male","Female"], label="Gender")
        married = gr.Radio(["Yes","No"], label="Married")
        dependents = gr.Radio(["0","1","2","3+"], label="Dependents")
        education = gr.Radio(["Graduate","Not Graduate"], label="Education")
        self_emp = gr.Radio(["Yes","No"], label="Self Employed")
        applicant_income = gr.Number(label="Applicant Income")
        co_income = gr.Number(label="Coapplicant Income")
        loan_amount = gr.Number(label="Loan Amount")
        loan_term = gr.Number(label="Loan Amount Term", value=360)
        credit_history = gr.Radio([1,0], label="Credit History")
        property_area = gr.Radio(["Urban","Semiurban","Rural"], label="Property Area")

        submit_btn = gr.Button("Add + Predict ✅")
        result_add = gr.Markdown()
        submit_btn.click(add_new_person,
                         inputs=[name, gender, married, dependents, education,
                                 self_emp, applicant_income, co_income,
                                 loan_amount, loan_term, credit_history, property_area],
                         outputs=result_add)

    with gr.Tab("🔍 Check Loan Status"):
        check_name = gr.Textbox(label="Applicant Name")
        check_btn = gr.Button("Check Status")
        check_output = gr.Markdown()
        check_btn.click(check_status, inputs=check_name, outputs=check_output)

if __name__ == "__main__":
    demo.launch(server_port=7860)
