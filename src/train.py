from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from preprocess import load_and_split

def train_model():
    X_train, X_test, y_train, y_test = load_and_split()
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Model trained! Accuracy: {acc:.4f}")
    
    return model

if __name__ == "__main__":
    train_model()