from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

iris = load_iris()
# Keep the species proportions equal in both sets.
x_train, x_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, stratify=iris.target, random_state=42
)
model = DecisionTreeClassifier(max_depth=3, random_state=42)
model.fit(x_train, y_train)
predictions = model.predict(x_test)
print("Species:", iris.target_names)
print("Test accuracy:", accuracy_score(y_test, predictions))
print("Confusion matrix:")
print(confusion_matrix(y_test, predictions))
