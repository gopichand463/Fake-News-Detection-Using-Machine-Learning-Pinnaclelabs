import joblib

model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

news = input("Enter News: ")

news = vectorizer.transform([news])

prediction = model.predict(news)

if prediction[0] == 0:
    print("Fake News")
else:
    print("Real News")