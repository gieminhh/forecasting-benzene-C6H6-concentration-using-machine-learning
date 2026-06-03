import pandas as pd

df = pd.read_csv('AirQuality.csv', sep=';', decimal=',')

print("=" * 80)
print("10 ROWS OF RAW DATA FROM AirQuality.csv")
print("=" * 80)
print(df.head(10).to_string())
print("\n" + "=" * 80)
print("DATA INFO")
print("=" * 80)
print(f"Number of rows: {df.shape[0]}")
print(f"Number of columns: {df.shape[1]}")
print("\nColumn names:")
for i, col in enumerate(df.columns):
    print(f"  {i+1}. {col}")
