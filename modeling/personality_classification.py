import pickle
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent

df = pd.read_csv(HERE / '16P.csv', encoding='latin1')
df = df.drop('Response Id', axis=1).drop_duplicates().reset_index(drop=True)

y = df.pop("Personality")
questions = list(df.columns)

le = LabelEncoder()
y = le.fit_transform(y)

x_train, x_test, y_train, y_test = train_test_split(
    df, y, test_size=0.2, random_state=42, stratify=y
)

sv = SVC(C=1, gamma=0.01, kernel='rbf')

sv.fit(x_train,y_train)


print("Train accuracy:", sv.score(x_train, y_train))
print("Test accuracy:", sv.score(x_test, y_test))

for name, obj in [("svc_model", sv), ("label_encoder", le), ("questions", questions)]:
    with open(HERE / f"{name}.pkl", "wb") as f:
        pickle.dump(obj, f)
print("Saved pickle files in", HERE)
