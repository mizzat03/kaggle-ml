from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

def get_accuracy(max_leaf_nodes, train_X, val_X, train_y, val_y):
    model = DecisionTreeClassifier(max_leaf_nodes=max_leaf_nodes, random_state=1)
    model.fit(train_X, train_y)
    preds_val = model.predict(val_X)
    score = accuracy_score(val_y, preds_val)
    return score
