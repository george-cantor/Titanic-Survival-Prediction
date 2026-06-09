import pandas as pd
import matplotlib.pyplot as plt
df = pd.read_csv("train.csv")
print(df.head())
print("shape of dataset ::")
print(df.shape)
print("\n Columns name::")
print(df.columns)
print("\n Daset info::")
print(df.info())
print(df["Survived"].value_counts())
df["Survived"].value_counts().plot(kind= "bar")
plt.title("Survival Counts")
plt.xlabel("Survives")
plt.ylabel("Numbers of Passangers")
plt.xticks([0,1],["Died", "Survived"])
plt.show()
#Hypothesis 1(Women and Children First)
survival_by_gender = df.groupby("Sex")["Survived"].mean()
print(survival_by_gender)
survival_by_gender.plot(kind="bar")
plt.title("Survival rate by Gender")
plt.ylabel("Survival Probablity")
plt.show()
survival_by_class = df.groupby("Pclass")["Survived"].mean()
print(survival_by_class)
survival_by_class.plot(kind="bar")
plt.title("Survival rate by passenger Class")
plt.ylabel("Survival probablity")
plt.xlabel("Passenger Class")
plt.show()
print(df.isnull().sum())#counts number of missing values in each columns
#Cracking Missing Values
'''IMPUTATION : Filling missing values using sensible rules(mean imputation, median imputation, most frequent value)'''
print(df["Age"].describe())#discribe() gives summary statistics
df["Age"] = df["Age"].fillna(28)
print(df["Age"].isnull().sum())
#ENCODING : Convering Ctegorical/Text data into numerical one
df["Sex"] = df["Sex"].map({
    "male":0,
    "female":1
})#ML does not know words, it needs numbers
print(df["Sex"].head())
df["FamilySize"] =(
    df["SibSp"]
    +
    df["Parch"]
    +
    1
)
print(df[["SibSp","Parch","FamilySize"]].head())
features =[
    "Pclass" , "Sex" , "Age" , "Fare" , "FamilySize"
]
x = df[features]
y = df["Survived"]
print("X:", x.head())
print("\n")
print("Y:" , y.head())
#80-20 rule, Use 80% of data for training model and 20% for testing the model
from sklearn.model_selection import train_test_split as ts
x_train , x_test , y_train , y_test = ts(
    x,
    y,
    test_size= 0.2,
    random_state= 42
)
print("Training example", len(x_train))
print("Testing example", len(x_test))
#making 1st model
from sklearn.linear_model import LogisticRegression
model = LogisticRegression(
    max_iter=1000
)
model.fit(x_train , y_train)
print("Model Trained Successfully")
#predicting 
predictios = model.predict(x_test)
print("Predictions")
print(predictios[:10])
print("\n Actual")
print(y_test.iloc[:10].values)
#computing accuracy
from sklearn.metrics import accuracy_score
accuracy = accuracy_score(
    y_test,
    predictios
)
print("Accuracy::", accuracy)
#getting model weights
print(model.coef_)
#calculating probalities of surviaval
probablities = model.predict_proba(x_test)
print(probablities[:10])
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(
    y_test,
    predictios
)
print(cm)
#calculating precison, recall, f1 score, support
from sklearn.metrics import classification_report
print(
    classification_report(
        y_test,
        predictios
    )
)
#Visulising Confusion matrix
plt.imshow(cm)
plt.colorbar()
plt.title("Confudion matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
#New model: RANDOM FOREST DECISION
from sklearn.ensemble import RandomForestClassifier
rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
rf.fit(x_train,y_train)
rf_predictions = rf.predict(x_test)
#calculating accuracy of random forest decision
rf_accuracy = accuracy_score(
    y_test,
    rf_predictions
)
print("Random forest Accuracy::", rf_accuracy)
#check accuracy of both
print("Logistic train::",
      model.score(x_train , y_train))
print("Logistic test::", 
      model.score(x_test , y_test))
print("RF train::",
      rf.score(x_train , y_train))
print("RF test::" ,
      rf.score(x_test, y_test))
#feature important according to random forest
importance = pd.DataFrame({
    "Feature": x.columns,
    "Importance": rf.feature_importances_
})
print(
    importance.sort_values(
        "Importance",
        ascending=False
    )
)
importance.sort_values(
        "Importance",
        ascending=True
).plot(
    x="Feature",
    y="Importance",
    kind="barh"
)
plt.title("Random Forest Feature Importance")
plt.show()