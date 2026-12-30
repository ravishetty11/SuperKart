import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("superkart_project/data/SuperKart.csv")
df.drop(columns=["Product_Id"], inplace=True)

# Target column for SuperKart continuous sales forecast
target = "Product_Store_Sales_Total"
X = df.drop(columns=[target])
y = df[target]

# Since this is a regression task, we do not stratify the split
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42
)

Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)

print("Data prepared: train/test splits written for SuperKart.")
