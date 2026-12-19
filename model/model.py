import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import pickle

df = pd.read_csv("../data/insurance.csv")

df = pd.get_dummies(df, drop_first=True)

x = df.drop("charges", axis=1)
y = df["charges"]

x_train , x_test , y_train , y_test = train_test_split(x,y , test_size=0.2 , random_state=42)

model = LinearRegression()
model.fit(x_train, y_train)

r2 = r2_score(y_test, model.predict(x_test))
print("R2 score: " , r2)

pickle.dump(model, open("../model/insurance.pkl", "wb"))

