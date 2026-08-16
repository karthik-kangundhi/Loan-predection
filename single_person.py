import pandas as pd

def check_loan_status(name, file_path='loan_data.csv'):
    data = pd.read_csv(file_path)
    person = data[data['Name'].str.lower() == name.lower()]
    if person.empty:
        print(f"No record found for applicant named '{name}'.")
    else:
        status = person.iloc[0]['Loan_Status']
        print(f"Loan status for {name}: {'APPROVED' if status == 'Y' else 'REJECTED'}")

# Example usage:
applicant_name = input("Enter applicant name to check loan approval: ")
check_loan_status(applicant_name)
