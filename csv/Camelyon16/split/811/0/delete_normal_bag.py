import pandas as pd

csv_path = "case_heatmap.csv"

df = pd.read_csv(csv_path)
df = df[df["type"] != 0]
df.to_csv(csv_path, index=False, encoding="utf-8-sig")

print("处理完成，已覆盖原文件")