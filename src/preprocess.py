import pandas as pd
from sklearn.model_selection import train_test_split

def load_and_split(csv_path='data/titanic.csv'):
    df = pd.read_csv(csv_path)
    
    # Select useful features
    X = df[['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare']]
    y = df['Survived']
    
    # Convert categorical 'Sex' to numeric
    X['Sex'] = X['Sex'].map({'male': 0, 'female': 1})
    
    # Fill missing values
    X['Age'] = X['Age'].fillna(X['Age'].median())
    
    # Split into train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_split()
    print("Data loaded and split!")