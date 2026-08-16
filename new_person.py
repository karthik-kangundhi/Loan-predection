import pandas as pd

def add_new_person(data_file_path):
    # Collect details from user
    new_person = {}
    new_person['Name'] = input("Enter Name: ").strip()
    new_person['Gender'] = input("Gender (Male/Female): ").strip()
    new_person['Married'] = input("Married (Yes/No): ").strip()
    new_person['Dependents'] = input("Dependents (0, 1, 2, 3+): ").strip()
    new_person['Education'] = input("Education (Graduate/Not Graduate): ").strip()
    new_person['Self_Employed'] = input("Self Employed (Yes/No): ").strip()
    new_person['ApplicantIncome'] = input("Applicant Income: ").strip()
    new_person['CoapplicantIncome'] = input("Coapplicant Income: ").strip()
    new_person['LoanAmount'] = input("Loan Amount: ").strip()
    new_person['Loan_Amount_Term'] = input("Loan Amount Term: ").strip()
    new_person['Credit_History'] = input("Credit History (1 or 0): ").strip()
    new_person['Property_Area'] = input("Property Area (Urban/Semiurban/Rural): ").strip()
    new_person['Loan_Status'] = input("Loan Status (Y/N): ").strip()

    # Convert to DataFrame
    new_row_df = pd.DataFrame([new_person])

    # Append to CSV without header row
    new_row_df.to_csv(data_file_path, mode='a', header=False, index=False)
    print("New person added successfully!")

# Example usage
add_new_person('loan_data.csv')
