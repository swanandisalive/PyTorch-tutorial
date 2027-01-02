import pandas as pd
import numpy as np 
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# loading breast cancer dataset
df = pd.read_csv('https://raw.githubusercontent.com/gscdit/Breast-Cancer-Detection/refs/heads/master/data.csv')

#print(df.head())
df.drop(columns=['id', 'Unnamed: 32'], inplace=True)
print(df.head())

# Splitting dataset in training and testing data
X_train, X_test, Y_train, Y_test = train_test_split(df.iloc[:, 1:], df.iloc[:, 0], test_size=0.2)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
print(X_train)
print(X_test)
print(Y_train)

# Label encoding of Y_train
encoder = LabelEncoder()
Y_train = encoder.fit_transform(Y_train)
Y_test = encoder.transform(Y_test)
print(Y_train)

# Converting numpy arrays to tensors
X_train_tensor = torch.from_numpy(X_train).float()
X_test_tensor = torch.from_numpy(X_test).float()
y_train_tensor = torch.from_numpy(Y_train).float().reshape(-1, 1)
y_test_tensor = torch.from_numpy(Y_test).float().reshape(-1, 1)

print(X_train_tensor.shape)

# Defining the model
learning_rate = 0.1
epochs = 25

class MySimpleNN(nn.Module):

  def __init__(self, num_features):
    super().__init__()
    self.linear = nn.Linear(num_features, 1)
    self.sigmoid = nn.Sigmoid()

  def forward(self, features):
    out = self.linear(features)
    out = self.sigmoid(out)
    return out
    # Calculate loss
    loss = -(y * torch.log(y_pred) + (1 - y) * torch.log(1 - y_pred)).mean()
    return loss

model = MySimpleNN(X_train_tensor.shape[1])
# defining built-in loss function (Binary Cross Entropy Loss)
loss_function = nn.BCELoss()
# defining built-in optimizer (Stochastic Gradient Descent)
optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

for epoch in range(epochs):
    # forward pass
    y_pred = model(X_train_tensor)

    # loss calculation using built in loss function
    loss = loss_function(y_pred, y_train_tensor.view(-1,1))

    # setting gradients back to zero
    optimizer.zero_grad()

    # backward pass
    loss.backward()

    # parameters updation using built in optimizer
    optimizer.step()
  
    # print loss in each epoch
    print(f'Epoch: {epoch + 1}, Loss: {loss.item()}')

with torch.no_grad():
  y_pred = model.forward(X_test_tensor)
  y_pred = (y_pred > 0.5).float()
  accuracy = (y_pred == y_test_tensor).float().mean()
  print(f'Accuracy: {accuracy.item()}')