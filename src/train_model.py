from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


def train_model(messages, categories):

    print("Splitting dataset...")

    X_train, X_test, y_train, y_test = train_test_split(
        messages,
        categories,
        test_size=0.2,
        random_state=42
    )

    print("Vectorizing text with TF-IDF...")

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=5000
    )

    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    print("Training Logistic Regression...")

    lr_model = LogisticRegression(max_iter=1000)
    lr_model.fit(X_train_vec, y_train)

    lr_pred = lr_model.predict(X_test_vec)

    lr_acc = accuracy_score(y_test, lr_pred)

    print("Logistic Regression Accuracy:", round(lr_acc, 3))

    print("Training Random Forest...")

    rf_model = RandomForestClassifier()
    rf_model.fit(X_train_vec, y_train)

    rf_pred = rf_model.predict(X_test_vec)

    rf_acc = accuracy_score(y_test, rf_pred)

    print("Random Forest Accuracy:", round(rf_acc, 3))

    if lr_acc >= rf_acc:
        print("Logistic Regression selected")
        return lr_model, vectorizer
    else:
        print("Random Forest selected")
        return rf_model, vectorizer