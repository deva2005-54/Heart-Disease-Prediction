import pandas as pd
import pickle
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

data = pd.read_csv("Heart_disease_cleveland_new.csv")
X = data.drop("target", axis=1)
y = data["target"]

model = pickle.load(open("heart_model.pkl", "rb"))
y_pred = model.predict(X)

print("Accuracy:", accuracy_score(y, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y, y_pred))

sns.heatmap(confusion_matrix(y, y_pred), annot=True)
plt.show()
