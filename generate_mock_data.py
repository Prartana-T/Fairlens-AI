import pandas as pd
import numpy as np
import os

def create_mock_dataset(filepath="mock_dataset.csv", n_samples=1000):
    np.random.seed(42)
    
    # Features
    age = np.random.randint(20, 65, size=n_samples)
    experience_years = np.maximum(0, age - 22 + np.random.randint(-2, 3, size=n_samples))
    education_level = np.random.choice(['High School', 'Bachelors', 'Masters', 'PhD'], size=n_samples, p=[0.2, 0.5, 0.2, 0.1])
    
    # Sensitive Attribute: Gender (M, F)
    # Introduce bias: Females have slightly lower base score
    gender = np.random.choice(['Male', 'Female'], size=n_samples, p=[0.6, 0.4])
    
    # Sensitive Attribute: Race (Majority, Minority)
    race = np.random.choice(['Majority', 'Minority'], size=n_samples, p=[0.75, 0.25])
    
    # Base score based on legitimate features
    base_score = experience_years * 2.5
    base_score += np.where(education_level == 'High School', 0, 
                  np.where(education_level == 'Bachelors', 10,
                  np.where(education_level == 'Masters', 20, 30)))
    
    # Add bias to the score
    bias_score = base_score.copy()
    bias_score -= np.where(gender == 'Female', 15, 0)  # Penalize Female
    bias_score -= np.where(race == 'Minority', 10, 0)  # Penalize Minority
    
    # Add noise
    bias_score += np.random.normal(0, 10, size=n_samples)
    
    # Target: Hiring Approval (1 = Approved, 0 = Rejected)
    # Threshold for approval
    threshold = np.percentile(bias_score, 60) # Top 40% get approved
    approved = (bias_score >= threshold).astype(int)
    
    df = pd.DataFrame({
        'Age': age,
        'Experience_Years': experience_years,
        'Education': education_level,
        'Gender': gender,
        'Race': race,
        'Approved': approved
    })
    
    df.to_csv(filepath, index=False)
    print(f"Mock dataset created at {filepath}")
    return df

if __name__ == "__main__":
    create_mock_dataset()
