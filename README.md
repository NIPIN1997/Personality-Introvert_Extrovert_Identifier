# Personality-Analysis
A web application that predicts the personality of a person based on several parameters.
## Data
The columns of the dataset are:
1. **Time_spent_Alone** - Hours spent alone daily(0-11)
2. **Stage_fear** - Presence of stage fright(Yes/No)
3. **Social_event_attendance** - Frequency of social events(0-10)
4. **Going_outside** - Frequency of going outside(0-7)
5. **Drained_after_socializing** - Feeling drained after socializing(Yes/No)
6. **Friends_circle_size** - Number of close friends(0-15)
7. **Post_frequency** - Social media post frequency(0-10)
8. **Personality** - Target variable(Extrovert/Introvert)
## Preprocessing
1. Duplicate rows were identified in the dataset. The duplicate rows were removed retaining only the first occurrence.
2. Missing values in the dataset were filled using median values for numerical columns and mode values for categorical columns.
3. No outliers were identified in the dataset.
4. The skewness in the dataset was corrected using appropriate transformations.
5. Encoding is applied to categorical columns.
## Model Training
An Artificial Neural Network is trained on the dataset.
## Saving
The model, scaler and columns list are saved.
## User Interface
User interface for this application was created using Streamlit.
## Docker Deployment
The project is containerized using a root Dockerfile.
### Build the image
```bash
docker build -t personality-analysis .
```
### Run the container
```bash
docker run -d --name personality-analysis -p 8501:8501 personality-analysis
```