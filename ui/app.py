import streamlit as st
import os
import joblib
import pandas as pd
import numpy as np
import tensorflow as tf

st.set_page_config(
    page_title="Personality Analysis",
    layout="wide"
)


@st.cache_resource
def load_assets():
    current_dir = os.path.dirname(__file__)
    model_path = os.path.join(current_dir, '..', 'model', 'model.keras')
    scaler_path = os.path.join(current_dir, '..', 'model', 'scaler.pkl')
    model_columns_path = os.path.join(current_dir, '..', 'model', 'model_columns.pkl')
    if not os.path.exists(model_path):
        st.error(f"Model file not found at {model_path}")
        st.stop()
    if not os.path.exists(scaler_path):
        st.error(f"Scaler file not found at {scaler_path}")
        st.stop()
    if not os.path.exists(model_columns_path):
        st.error(f"Model columns file not found at {model_columns_path}")
        st.stop()
    model = tf.keras.models.load_model(model_path)
    scaler = joblib.load(scaler_path)
    model_columns = joblib.load(model_columns_path)
    return model, scaler, model_columns


model, scaler, model_columns = load_assets()

st.title(
    "Personality Analysis",
    text_alignment="center"
)

st.subheader(
    "Machine Learning Web Application for Predicting Personality",
    text_alignment="center"
)

left_space, central_container, right_space = st.columns([1, 2, 1])
with central_container:
    with st.container(border=True):
        left_div, space, right_div = st.columns([2, 1, 2])
        with left_div:
            time_spent_alone = st.number_input(
                "Time Spent Alone (Hours)",
                min_value=0,
                max_value=11,
                step=1,
                value=2
            )
            social_event_attendance = st.number_input(
                "Social Event Attendance Frequency",
                min_value=0,
                max_value=10,
                step=1,
                value=2
            )
            drained_after_socializing = st.radio(
                "Feeling Drained after Socializing",
                options=['Yes', 'No'],
                horizontal=True
            )
            post_frequency = st.number_input(
                "Social Media Post Frequency",
                min_value=0,
                max_value=10,
                step=1,
                value=2
            )
        with right_div:
            stage_fear = st.radio(
                "Stage Fear",
                options=["Yes", "No"],
                horizontal=True
            )
            going_outside = st.number_input(
                "Frequency of going outside",
                min_value=0,
                max_value=7,
                step=1,
                value=2
            )
            friends_circle_size = st.number_input(
                "Friends Circle Size",
                min_value=0,
                max_value=15,
                step=1,
                value=5
            )
        button_left, button_container, button_right = st.columns([1, 2, 1])
        with button_container:
            if st.button("Predict Personality", type="secondary", width="stretch", shortcut="Enter"):
                input_data = pd.DataFrame(
                    {
                        'Time_spent_Alone': [time_spent_alone],
                        'Stage_fear': [stage_fear],
                        'Social_event_attendance': [social_event_attendance],
                        'Going_outside': [going_outside],
                        'Drained_after_socializing': [drained_after_socializing],
                        'Friends_circle_size': [friends_circle_size],
                        'Post_frequency': [post_frequency]
                    }
                )
                input_data = input_data.reindex(columns=model_columns, fill_value=0)
                input_data['Time_spent_Alone'] = np.sqrt(input_data['Time_spent_Alone'])
                stage_fear_map = {'Yes': 1, 'No': 0}
                input_data['Stage_fear'] = input_data['Stage_fear'].map(stage_fear_map)
                drained_after_socializing_map = {'Yes': 1, 'No': 0}
                input_data['Drained_after_socializing'] = input_data['Drained_after_socializing'].map(
                    drained_after_socializing_map)
                input_scaled = scaler.transform(input_data)
                y_pred = model.predict(input_scaled)
                personality = "Extrovert"
                confidence = 0
                if y_pred[0][0] > 0.5:
                    personality = "Introvert"
                    confidence = y_pred[0][0]
                else:
                    confidence = 1 - y_pred[0][0]
                st.success(f"Personality: {personality} with confidence of {confidence:.2%}")
    st.warning(
        "**Disclaimer** Personality Analysis is powered by machine learning and can make mistakes when predicting personality."
    )
