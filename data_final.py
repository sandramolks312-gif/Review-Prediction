#----------------------------LOGISTIC REGRESSION---------------------------------

#import libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# load the dataset
df = pd.read_csv(r"C:\DATASCIENCE\ML PROJECTS\ml data final\finalReviews.csv")
df.head()

# extract the predict and target variables
X = df['review']        # text column
y = df['label']     # label column

# performing traning and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# perform text vectorization
vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words='english')

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)
print("train vector:",X_train_vec)
print("test vector:",X_test_vec)

# load model
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)
y_pred = model.predict(X_test_vec)

# checking prediction
new_review = ["This film is an emotional rollercoaster with some of the coolest superhero plot lines ever drawn up. It's straight up the most epic Marvel film that will probably ever be created. I don't see how Marvel could ever top"]
new_review_vec = vectorizer.transform(new_review)
prediction = model.predict(new_review_vec)
print("The prediction is:",prediction)


# evaluating model
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:", classification_report(y_test, y_pred))
print("Confusion Matrix:", confusion_matrix(y_test, y_pred))

