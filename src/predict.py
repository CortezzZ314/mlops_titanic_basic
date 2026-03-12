from train import train_model
import pandas as pd

def predict_survival(new_data):
    model = train_model()
    df = pd.DataFrame(new_data)
    # Convert 'Sex' to numeric
    df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
    # Fill missing Age if needed
    if 'Age' in df.columns:
        df['Age'] = df['Age'].fillna(df['Age'].median())
    preds = model.predict(df)
    return preds

if __name__ == "__main__":
    # Example new passengers
    new_passengers = [
        {'Pclass': 3, 'Sex': 'male', 'Age': 22, 'SibSp': 1, 'Parch': 0, 'Fare': 7.25},
        {'Pclass': 1, 'Sex': 'female', 'Age': 38, 'SibSp': 1, 'Parch': 0, 'Fare': 71.28}
    ]
    predictions = predict_survival(new_passengers)
    print("Predictions:", predictions)