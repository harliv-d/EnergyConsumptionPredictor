import torch
import os
import glob
import numpy as np
import pandas as pd
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

data_folder_path = './uk_electricity_2009_2024.csv/'
print(f"Scanning for annual files in: {data_folder_path}...")

all_csv_files = glob.glob(os.path.join(data_folder_path)+'*.csv')

if not all_csv_files:
    raise FileNotFoundError("Could not find any annual CSV files inside the 'electricity_data' folder")

print(f"Found {len(all_csv_files)} files.")

#Stitching the data together
list_of_dataframes = []
for file in all_csv_files:
    temp_df = pd.read_csv(file)
    list_of_dataframes.append(temp_df)

# Combine everything chronologically
df = pd.concat(list_of_dataframes, ignore_index=True)
df.rename(columns={'SETTLEMET_DATA': 'SETTLEMENT_DATE'}, inplace=True)
df['SETTLEMENT_DATE'] = pd.to_datetime(df['SETTLEMENT_DATE'], format='mixed')
df.sort_values(by=['SETTLEMENT_DATE'], inplace=True)
df.set_index('SETTLEMENT_DATE', inplace=True)
df.dropna(subset=['ND'], inplace=True)
rawDemand = df[['ND']].values
print(f"Stitching complete. Total Data Records: {len(rawDemand)}")

demandScaler = MinMaxScaler(feature_range=(0,1))
scaledDemand = demandScaler.fit_transform(rawDemand)
windowSize = 48 
xData = []
yData = []
length = len(scaledDemand)

for i in range(length - windowSize):
    xData.append(scaledDemand[i:i + windowSize])
    yData.append(scaledDemand[i + windowSize])

xData = np.array(xData)
yData = np.array(yData)


x = torch.tensor(xData, dtype=torch.float32)
y = torch.tensor(yData, dtype=torch.float32)

# 80/20 train/test split
trainSize = int(len(x) * 0.8)
xTrain = x[:trainSize]
yTrain = y[:trainSize]
xTest = x[trainSize:]
yTest = y[trainSize:]

#Progressively shrinking dimensions to prevent dramatic feature loss
class DemandPredictor(nn.Module):
    def __init__(self, dynInput):
        super(DemandPredictor, self).__init__()
        self.layer1 = nn.Linear(dynInput, 64)
        self.layer2 = nn.Linear(64, 32)
        self.layer3 = nn.Linear(32, 16)
        self.layer4 = nn.Linear(16, 8)
        self.layer5 = nn.Linear(8, 1)
        self.relu = nn.ReLU()

    def forward(self, dataStore):
        #flattening the array into one vector
        dataStore = dataStore.view(dataStore.size(0), -1)
        
        dataStore = self.relu(self.layer1(dataStore))
        dataStore = self.relu(self.layer2(dataStore))
        dataStore = self.relu(self.layer3(dataStore))
        dataStore = self.relu(self.layer4(dataStore))
        output = self.layer5(dataStore)
        return output

model = DemandPredictor(windowSize)
calcLoss = nn.MSELoss()
optimiser = torch.optim.Adam(model.parameters(), lr = 0.001)

# Training Loop
#NOTE- This neural network produces results based on stochastic correlation.
#In reality, relying on unverified data increases hallucination risks
#This requires a secondary verfication layer to be truly reliable
epochs = 150
for epoch in range(epochs):
    model.train()
    predictions = model(xTrain)
    loss = calcLoss(predictions, yTrain)
    optimiser.zero_grad()
    loss.backward()
    optimiser.step()
    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch + 1}/{epochs} Processing complete. Current MSE Loss: {loss.item():.6f}")

# Hidden Test Pool Validation
model.eval()
with torch.no_grad():
    testPredictions = model(xTest)
    testLoss = calcLoss(testPredictions, yTest)
    print("Training Complete.")
    print(f"Final Validation Loss on Hidden Test Pool: {testLoss.item():.6f}")

model.eval()
with torch.no_grad():
    latestFiveIntervals = xTest[-1].unsqueeze(0)
    rawFuturePrediction = model(latestFiveIntervals)
    scaledPredictionValue = rawFuturePrediction.numpy()
    actualForecast = demandScaler.inverse_transform(scaledPredictionValue)
    print(f"\nForecast complete. Model output prediction for next grid demand: {actualForecast[0][0]:.2f} MW")
