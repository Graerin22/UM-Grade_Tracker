import math
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

np.random.seed(42)
n_students = 50000

# Generate synthetic data for student performance
base_ability = np.random.normal(loc=70, scale=30, size=n_students)
exam_1 = np.clip(base_ability + np.random.normal(0, 5, n_students), 0, 100)
exam_2 = np.clip(base_ability + np.random.normal(0, 5, n_students), 0, 100)
exam_3 = np.clip(base_ability + np.random.normal(0, 5, n_students), 0, 100)
quiz_assignments = np.clip(base_ability + np.random.normal(0, 5, n_students), 0, 100)
activities = np.clip(base_ability + np.random.normal(0, 5, n_students), 0, 100)

missing_tasks = np.clip(np.round((95-base_ability) / 10 + np.random.normal(0, 1, n_students)), 0, 10).astype(int)
exam_trend = exam_3 - exam_1

exam_4 = np.clip(0.65 * ((exam_1 + exam_2 + exam_3) / 3)
                 + 0.35 * activities
                 + 0.20 * exam_trend
                 - 1.8 * missing_tasks
                 + np.random.normal(0, 6, n_students),
                 0, 100
                 )

total_raw_grade = (0.10 * exam_1
               + 0.10 * exam_2
               + 0.10 * exam_3
               + 0.40 * exam_4
               + 0.10 * quiz_assignments
               + 0.20 * activities
               )
base15_final = np.floor(((total_raw_grade * 0.85) + 15) + 0.5)

# Assign final status based on final grade
def assign_status(grade):
    if grade < 75:
        return 'At-Risk'
    elif grade < 80:
        return 'Need Support'
    elif grade < 90:
        return 'On-Track'
    else:
        return 'Excelling'

# Create a DataFrame with the generated data
df = pd.DataFrame({'exam_1': exam_1,
                   'exam_2': exam_2,
                   'exam_3': exam_3,
                   'quiz_assignments': quiz_assignments,
                   'activities': activities,
                   'exam_trend': exam_trend,
                   'missing_tasks': missing_tasks,
                   'final_status': [assign_status(grade) for grade in base15_final]
                   })

features = ['exam_1', 
            'exam_2', 
            'exam_3', 
            'quiz_assignments', 
            'activities', 'exam_trend', 
            'missing_tasks'
            ]

# Split the data into training and testing sets
X = df[features]
y = df['final_status']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Train a Random Forest Classifier
model = RandomForestClassifier(n_estimators=100, 
                                    min_samples_split=10, 
                                    min_samples_leaf=2, 
                                    max_features='log2', 
                                    max_depth=None, 
                                    random_state=42)
model.fit(X_train, y_train)

X_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, X_pred)
print(f'Accuracy of the best model: {accuracy:.4f}')

joblib.dump(model, 'grade_model.pkl')
print("Model saved as 'grade_model.pkl'")