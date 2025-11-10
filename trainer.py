import pickle
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report


with open('training_data_train.pkl', 'rb') as f:
    X_train, y_train = pickle.load(f)

with open('training_data_test.pkl', 'rb') as f:
    X_test, y_test = pickle.load(f)

# scaler = StandardScaler()

# X_train_scaled = scaler.fit_transform(X_train)
# X_test_scaled = scaler.transform(X_test)

le = LabelEncoder()
y_train_encoded = le.fit_transform(y_train)
y_test_encoded = le.transform(y_test)

hidden_layer_sizes = (72,10, 6) 
# hidden_layer_sizes = (128, 64, 32)

mlp = MLPClassifier(
    hidden_layer_sizes=hidden_layer_sizes,
    max_iter=1000,
    verbose=True, 
    random_state=42
)

mlp.fit(X_train, y_train_encoded)

train_score = mlp.score(X_train, y_train_encoded)
test_score = mlp.score(X_test, y_test_encoded)

print(f"training accuracy: {train_score:.2%}")
print(f"test accuracy: {test_score:.2%}")

y_pred = mlp.predict(X_test)

y_pred_proba = mlp.predict_proba(X_test)

stats = {}
for key in le.classes_:
    stats[key] = {'Top-1': 0, 'Top-2': 0, 'Top-3': 0, 'Others': 0}

for i in range(len(X_test)):
    proba = y_pred_proba[i]
    true_label = y_test[i]

    # print(y_test[:5]) 
    # print(y_train[:5]) 
    # print(f"Sample {i}: true_label={true_label}, y_test_encoded={y_test_encoded[i]}")

    top3_indices = np.argsort(-proba)[:3]
    
    if top3_indices[0] == y_test_encoded[i]:
        stats[true_label]['Top-1'] += 1
    elif top3_indices[1] == y_test_encoded[i]:
        stats[true_label]['Top-2'] += 1
    elif top3_indices[2] == y_test_encoded[i]:
        stats[true_label]['Top-3'] += 1
    else:
        stats[true_label]['Others'] += 1

for key in sorted(le.classes_):
    top1 = stats[key]['Top-1']
    top2 = stats[key]['Top-2']
    top3 = stats[key]['Top-3']
    print(f"{key:13} | {top1},{top2},{top3}")

total_top1 = sum(s['Top-1'] for s in stats.values())
total_top2 = sum(s['Top-2'] for s in stats.values())
total_top3 = sum(s['Top-3'] for s in stats.values())
total = len(X_test)

print(f"Total Top-1 Accuracy: {total_top1}/{total} = {total_top1/total:.2%}")
print(f"Total Top-2 Accuracy: {total_top2}/{total} = {total_top2/total:.2%}")
print(f"Total Top-3 Accuracy: {total_top3}/{total} = {total_top3/total:.2%}")


# save the model
with open('keystroke_model.pkl', 'wb') as f:
    pickle.dump((mlp, le), f)

 