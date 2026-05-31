import pandas as pd
import numpy as np
from pathlib import Path

excel_path = Path(r'd:\bài tập KHDL và AI\excel\kiểm soát rủi do và phát hiện gian lận\financial.excel.xlsx')
df = pd.read_excel(excel_path)
df['Amount'] = pd.to_numeric(df['Amount'], errors='coerce')
df['Timestamp'] = pd.to_datetime(df['Timestamp'], format='%d-%m-%Y %H:%M', errors='coerce')
df = df.dropna(subset=['Amount', 'Timestamp'])

def get_risk_level(amount):
    if amount >= 2000:
        return 'High Risk'
    elif amount >= 800:
        return 'Medium Risk'
    else:
        return 'Low Risk'

df['RiskLevel'] = df['Amount'].apply(get_risk_level)

print('=' * 80)
print('PHÂN TÍCH CHI TIẾT GIAO DỊCH CÓ MỨC ĐỘ RỦI RO CAO')
print('=' * 80)

print(f'\nTổng số giao dịch: {len(df):,}')
risk_dist = df['RiskLevel'].value_counts()
for risk, count in risk_dist.items():
    pct = (count / len(df)) * 100
    print(f'{risk}: {count:,} ({pct:.2f}%)')

high_risk_df = df[df['RiskLevel'] == 'High Risk'].copy()
print(f'\n{"=" * 80}')
print(f'GIAO DỊCH RỦI RO CAO: {len(high_risk_df):,}')
print(f'{"=" * 80}')

print(f'\n📊 THỐNG KÊ TIỀN TỆ:')
print(f'  Trung bình: ${high_risk_df["Amount"].mean():,.2f}')
print(f'  Trung vị: ${high_risk_df["Amount"].median():,.2f}')
print(f'  Min: ${high_risk_df["Amount"].min():,.2f}')
print(f'  Max: ${high_risk_df["Amount"].max():,.2f}')
print(f'  Std Dev: ${high_risk_df["Amount"].std():,.2f}')
print(f'  Tổng: ${high_risk_df["Amount"].sum():,.2f}')

print(f'\n🏪 TOP 10 MERCHANT:')
merchant_risk = high_risk_df['Merchant'].value_counts().head(10)
for idx, (merchant, count) in enumerate(merchant_risk.items(), 1):
    avg_amt = high_risk_df[high_risk_df['Merchant'] == merchant]['Amount'].mean()
    pct = (count / len(high_risk_df)) * 100
    print(f'  {idx:2d}. {merchant:25s}: {count:6,d} ({pct:5.1f}%), Avg: ${avg_amt:10,.2f}')

print(f'\n📍 TOP 10 LOCATION:')
location_risk = high_risk_df['Location'].value_counts().head(10)
for idx, (location, count) in enumerate(location_risk.items(), 1):
    avg_amt = high_risk_df[high_risk_df['Location'] == location]['Amount'].mean()
    pct = (count / len(high_risk_df)) * 100
    print(f'  {idx:2d}. {location:20s}: {count:6,d} ({pct:5.1f}%), Avg: ${avg_amt:10,.2f}')

print(f'\n💳 LOẠI GIAO DỊCH (HIGH RISK):')
txn_type_risk = high_risk_df['TransactionType'].value_counts()
for txn_type, count in txn_type_risk.items():
    avg_amt = high_risk_df[high_risk_df['TransactionType'] == txn_type]['Amount'].mean()
    pct = (count / len(high_risk_df)) * 100
    print(f'  {txn_type:15s}: {count:6,d} ({pct:5.1f}%), Avg: ${avg_amt:10,.2f}')

print(f'\n👤 THỐNG KÊ TÀI KHOẢN:')
unique_accounts = high_risk_df['AccountID'].nunique()
print(f'  Tài khoản duy nhất: {unique_accounts:,}')
top_accounts = high_risk_df['AccountID'].value_counts().head(10)
for idx, (account, count) in enumerate(top_accounts.items(), 1):
    avg_amt = high_risk_df[high_risk_df['AccountID'] == account]['Amount'].mean()
    print(f'  {idx}. {account}: {count:,} giao dịch (Avg: ${avg_amt:,.2f})')

print(f'\n📈 PHÂN PHỐI THEO THỜI GIAN:')
high_risk_df['Date'] = high_risk_df['Timestamp'].dt.date
daily_risk = high_risk_df.groupby('Date').agg({
    'Amount': ['count', 'sum', 'mean']
}).reset_index()
daily_risk.columns = ['Date', 'Count', 'Total', 'Average']
print(f'  Ngày cao điểm: {daily_risk.loc[daily_risk["Count"].idxmax(), "Date"]} ({daily_risk["Count"].max():,} giao dịch)')
print(f'  Ngày ít giao dịch: {daily_risk.loc[daily_risk["Count"].idxmin(), "Date"]} ({daily_risk["Count"].min():,} giao dịch)')
print(f'  Số ngày có giao dịch RỦI RO: {len(daily_risk):,}')

print(f'\n🔴 MERCHANT x LOCATION (TOP 10):')
high_risk_by_location_merchant = high_risk_df.groupby(['Location', 'Merchant']).size().reset_index(name='Count').sort_values('Count', ascending=False).head(10)
for idx, row in high_risk_by_location_merchant.iterrows():
    avg_amt = high_risk_df[(high_risk_df['Location'] == row['Location']) & (high_risk_df['Merchant'] == row['Merchant'])]['Amount'].mean()
    print(f'  {row["Location"]:20s} x {row["Merchant"]:25s}: {row["Count"]:6,d} (Avg: ${avg_amt:10,.2f})')

print(f'\n🎯 CÁC GIAO DỊCH HIGH RISK VỨI SỐ TIỀN LỚN NHẤT:')
top_amount = high_risk_df.nlargest(10, 'Amount')[['Timestamp', 'TransactionType', 'Location', 'Merchant', 'Amount', 'AccountID']]
for idx, row in top_amount.iterrows():
    print(f'  ${row["Amount"]:12,.2f} | {str(row["Timestamp"])[:19]:19s} | {row["TransactionType"]:12s} | {row["Location"]:20s} | {row["Merchant"]}')

print('\n' + '=' * 80)
