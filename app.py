import math
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title='UM Student Grade Tracker', layout='centered')

@st.cache_resource
def load_model():
    return joblib.load('grade_model.pkl')

def to_base15(pct):
    return int(math.floor(((pct * 0.85) + 15) + 0.5))

def from_base15(pct):
    return int(math.floor(((pct - 15) / 0.85) + 0.5))

def pct_to_grade_point(pct):
    if pct < 75:
        return '1.0 (Failure)'
    elif pct < 80:
        return '2.0 (Passing)'
    elif pct < 85:
        return '2.5 (Good)'
    elif pct < 90:
        return '3.0 (Very Good)'
    elif pct < 96:
        return '3.5 (Distinction)'
    else:
        return '4.0 (High Distinction)'

def format_needed_score(score):
    if score <= 0:
        return 'Already secured'
    elif score > 100:
        return 'Above 100% (Not possible)'
    else:
        return f'{score:.2f}%'

model = load_model()

st.title('UM Student Course Grade & Performance Tracker')
st.write('Enter your pre-final scores (60% of total grade) to check your standing and predicted final track before the final exam (40% of total grade).')

st.sidebar.header('Your Current Scores (%)')
exam_1 = st.sidebar.slider('Exam 1 (10%)', 0, 100, 80)
exam_2 = st.sidebar.slider('Exam 2 (10%)', 0, 100, 80)
exam_3 = st.sidebar.slider('Exam 3 (10%)', 0, 100, 80)
quiz_assignments = st.sidebar.slider('Quiz & Assignments (10%)', 0, 100, 80)
activities = st.sidebar.slider('Activities (10%)', 0, 100, 80)
missing_tasks = st.sidebar.slider('Missing Tasks (0-10)', 0, 10, 0)

earned_points = (0.10 * exam_1
                + 0.10 * exam_2
                + 0.10 * exam_3
                + 0.10 * quiz_assignments
                + 0.20 * activities)

current_standing = to_base15(earned_points / 0.60)
need_to_pass = (from_base15(75) - earned_points) / 0.40
need_good = (from_base15(80) - earned_points) / 0.40
need_very_good = (from_base15(85) - earned_points) / 0.40
need_distinction = (from_base15(90) - earned_points) / 0.40
need_high_distinction = (from_base15(96) - earned_points) / 0.40

exam_trend = exam_3 - exam_1
input_df = pd.DataFrame([{'exam_1':exam_1,
                         'exam_2':exam_2,
                         'exam_3':exam_3,
                         'quiz_assignments':quiz_assignments,
                         'activities':activities,
                         'exam_trend':exam_trend,
                         'missing_tasks':missing_tasks}])

predicted_track = model.predict(input_df)[0]
probabilities = model.predict_proba(input_df)[0]
prob_map = dict(zip(model.classes_, probabilities * 100))

if predicted_track == 'Excelling':
    st.success(f'Predicted Status: **{predicted_track}** ({prob_map['Excelling']:.0f}% confidence)')
elif predicted_track == 'On-Track':
    st.success(f'Predicted Status: **{predicted_track}** ({prob_map['On-Track']:.0f}% confidence)')
elif predicted_track == 'Need Support':
    st.success(f'Predicted Status: **{predicted_track}** ({prob_map['Need Support']:.0f}% confidence)')
else:
    st.error(f'Predicted Status: **{predicted_track}** ({prob_map['At-Risk']:.0f}% confidence)')

r1_col1, r1_col2, r1_col3, = st.columns(3)
r1_col1.metric('Current Standing', f'{current_standing:.2f}%', pct_to_grade_point(current_standing))
r1_col2.metric('Need on 4th Exam to Pass (75%)', format_needed_score(need_to_pass))
r1_col3.metric('Need for Good (80)', format_needed_score(need_good))

r2_col1, r2_col2, r2_col3 = st.columns(3)
r2_col1.metric('Need for Very Good (85)', format_needed_score(need_very_good))
r2_col2.metric('Need for Distinction (90)', format_needed_score(need_distinction))
r2_col3.metric('Need for High Distinction (96)', format_needed_score(need_high_distinction))

st.subheader('Track Likelihood Breakdown (%)')
chart_df = pd.DataFrame({'Track':['At-Risk', 'Nedd Support', 'On-Track', 'Excelling'],
                         'Probability (%)':[prob_map['At-Risk'],
                                            prob_map['Need Support'],
                                            prob_map['On-Track'],
                                            prob_map['Excelling']],
                        }).set_index('Track')
st.bar_chart(chart_df)

st.divider()
st.subheader('What-If 4th Exam Simulator')
sim_exam_4 = st.slider('Test 4th exam score (%)', 0, 100, 80)
sim_final_grade = to_base15(earned_points + 0.40 * sim_exam_4)
st.write(f"Projected Final Grade: **{sim_final_grade:.1f}%** — **{pct_to_grade_point(sim_final_grade)}**")