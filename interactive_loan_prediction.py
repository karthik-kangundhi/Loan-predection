import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import lightgbm as lgb

CATEGORICAL_COLS = [
    "Gender", "Married", "Dependents", "Education",
    "Self_Employed", "Property_Area"
]

def load_and_preprocess_data(file_path):
    data = pd.read_csv(file_path)
    # Drop Name and Loan_ID from features
    for col in ["Loan_ID", "Name"]:
        if col in data.columns:
            data = data.drop(columns=[col])
    # Fill missing values
    for col in data.select_dtypes(include=['float', 'int']).columns:
        data[col].fillna(data[col].median(), inplace=True)
    for col in data.select_dtypes(include=['object']).columns:
        data[col].fillna(data[col].mode().iloc[0], inplace=True)
    # Encode Loan_Status
    if "Loan_Status" in data.columns:
        data["Loan_Status"] = data["Loan_Status"].map({"N": 0, "Y": 1}).astype(int)
    # Encode categoricals
    encoders = {}
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        data[col] = le.fit_transform(data[col].astype(str))
        encoders[col] = le
    return data, encoders

def safe_float_input(prompt):
    while True:
        v = input(prompt)
        try: return float(v)
        except: print("Enter a number!")

def safe_int_input(prompt):
    while True:
        v = input(prompt)
        try: return int(v)
        except: print("Enter an integer!")

def get_user_input(encoders):
    user = {}
    user['Name'] = input("Applicant Name: ").strip()
    for col, le in encoders.items():
        opt = list(le.classes_)
        while True:
            val = input(f"{col} {opt}: ").strip()
            if val in opt:
                user[col] = le.transform([val])[0]
                break
            print(f"Choose from {opt}")
    user['ApplicantIncome'] = safe_float_input("ApplicantIncome: ")
    user['CoapplicantIncome'] = safe_float_input("CoapplicantIncome: ")
    user['LoanAmount'] = safe_float_input("LoanAmount: ")
    user['Loan_Amount_Term'] = safe_int_input("Loan_Amount_Term (ex: 360): ")
    user['Credit_History'] = safe_int_input("Credit_History (1=Good, 0=Bad): ")
    return pd.DataFrame([user])

def main():
    csv_file = 'loan_data.csv'
    data, encoders = load_and_preprocess_data(csv_file)
    features = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed',
                'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount',
                'Loan_Amount_Term', 'Credit_History', 'Property_Area']
    X = data[features]
    y = data['Loan_Status']

    # Debug: show #unique for every column just before training
    print("nunique for model features:", X.nunique())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    model = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.1, random_state=42)
    model.fit(X_train, y_train)

    print("\n--- ENTER LOAN APPLICATION DETAILS ---")
    # Only model features (skip Name for ML)
    user = get_user_input(encoders)
    user_X = user[features]
    pred = model.predict(user_X)[0]
    print("--- RESULT:", "APPROVE LOAN" if pred == 1 else "REJECT LOAN", "---")

    # Save to CSV (append as new row, with applicant Name and result)
    user['Loan_Status'] = "Y" if pred == 1 else "N"
    user.to_csv(csv_file, mode='a', header=False, index=False)
    print("Saved application to CSV.\n")

if __name__ == "__main__":
    main()
