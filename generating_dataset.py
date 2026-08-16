import pandas as pd
import numpy as np

# Set seed for reproducibility
np.random.seed(42)

# Number of samples
num_samples = 10000

# Generate sample data
names = [f"Name{i}" for i in range(1, num_samples+1)]
genders = np.random.choice(['Male', 'Female'], num_samples)
married = np.random.choice(['Yes', 'No'], num_samples)
dependents = np.random.choice(['0', '1', '2', '3+'], num_samples, p=[0.6, 0.2, 0.15, 0.05])
education = np.random.choice(['Graduate', 'Not Graduate'], num_samples, p=[0.7, 0.3])
self_employed = np.random.choice(['Yes', 'No'], num_samples, p=[0.12, 0.88])
applicant_income = np.random.randint(1500, 25000, num_samples)
coapplicant_income = np.random.randint(0, 15000, num_samples)
loan_amount = np.random.randint(50, 700, num_samples)  # thousands
loan_amount_term = np.random.choice([360, 180, 120, 84, 60], num_samples, p=[0.7, 0.15, 0.1, 0.03, 0.02])
credit_history = np.random.choice([1.0, 0.0], num_samples, p=[0.8, 0.2])
property_area = np.random.choice(['Urban', 'Rural', 'Semiurban'], num_samples, p=[0.3, 0.3, 0.4])
loan_status = np.random.choice(['Y', 'N'], num_samples, p=[0.7, 0.3])

# Create DataFrame
loan_df = pd.DataFrame({
    'Name': names,
    'Gender': genders,
    'Married': married,
    'Dependents': dependents,
    'Education': education,
    'Self_Employed': self_employed,
    'ApplicantIncome': applicant_income,
    'CoapplicantIncome': coapplicant_income,
    'LoanAmount': loan_amount,
    'Loan_Amount_Term': loan_amount_term,
    'Credit_History': credit_history,
    'Property_Area': property_area,
    'Loan_Status': loan_status
})

# Save as a comma-separated .txt file
loan_df.to_csv('large_loan_dataset.txt', index=False)
