📈 Forecasting Benzene (C₆H₆) Concentration Using Machine Learning
This project builds models to predict the concentration of Benzene (C₆H₆) in the air based on environmental sensor data. Benzene is a harmful VOC compound that directly affects human health, so predicting its concentration helps in early warning and supports air quality management.

🎯 Project Goals
Preprocess environmental sensor data

Analyze correlations between variables

Build and compare 3 prediction models:

Linear Regression

Random Forest Regressor

LSTM Neural Network

Evaluate models using MAE, RMSE, R²

Visualize prediction results and compare models

📂 Folder & file structure

├── AirQuality.csv # Original data
├── benzene_prediction.py # Linear Regression & Random Forest model code
├── benzene_prediction1.py # LSTM model code
├── check_data.py # Data checking and description
├── comparison_plots.png # Comparison plots of predictions between models
├── metrics_comparison.png # Comparison plots of MAE, RMSE, R²
└── README.md # Project description document

🧠 Models used
1. Linear Regression
Basic linear model

Used as a baseline to compare with more complex models

2. Random Forest Regressor
A powerful ensemble model

Good at handling non-linear data

Typically provides stable and accurate results

3. LSTM Neural Network
Recurrent Neural Network (RNN) specialized in processing time series

Learns temporal dependencies

Suitable for predicting gas concentration over time

📊 Results & Visualization
The project produces two important charts:

comparison_plots.png
→ Compares each model's predicted line with the actual values

metrics_comparison.png
→ Compares MAE, RMSE, R² among Linear Regression, Random Forest, and LSTM


🚀 How to run the project
1. Clone the repo

git clone https://github.com/gieminhh/forecasting-benzene-C6H6-concentration-using-machine-learning.git
cd forecasting-benzene-C6H6-concentration-using-machine-learning
2. Install libraries

pip install pandas numpy matplotlib
pip install scikit-learn
pip install tensorflow

There is two different in our file,


python benzene_prediction.py -> LSTM boost for optimized 
python benzene_prediction1.py -> default LSTM
📘 Data source
The data is taken from the Air Quality Dataset (UCI Machine Learning Repository).
