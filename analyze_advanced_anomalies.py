import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ===== Load Data =====
excel_path = r"d:\bài tập KHDL và AI\excel\kiểm soát rủi do và phát hiện gian lận\financial.excel.xlsx"
csv_path = "financial_anomaly_data.csv"

try:
    df = pd.read_excel(excel_path)
    print(f"✓ Loaded {len(df):,} transactions from Excel file")
except:
    df = pd.read_csv(csv_path)
    print(f"✓ Loaded {len(df):,} transactions from CSV file")

# Data preparation
df['Timestamp'] = pd.to_datetime(df['Timestamp'], format='%d-%m-%Y %H:%M')
df['Amount'] = pd.to_numeric(df['Amount'], errors='coerce')
df = df.dropna(subset=['Amount'])

# Risk classification
def get_risk_level(amount):
    if amount >= 2000:
        return 'High'
    elif amount >= 800:
        return 'Medium'
    else:
        return 'Low'

df['RiskLevel'] = df['Amount'].apply(get_risk_level)

print("\n" + "="*80)
print("PHÂN TÍCH CHI TIẾT CÁC GIAO DỊCH BẤT THƯỜNG")
print("="*80)

# 1. TEMPORAL ANOMALIES
print("\n1️⃣  PHÂN TÍCH TEMPORAL (Thời gian bất thường)")
print("-" * 80)

df['Hour'] = df['Timestamp'].dt.hour
df['DayOfWeek'] = df['Timestamp'].dt.day_name()
df['Date'] = df['Timestamp'].dt.date

# Transactions at unusual hours (night time: 22-5, early morning)
unusual_hours = df[df['Hour'].isin([0, 1, 2, 3, 4, 5, 22, 23])]
print(f"\n📌 Giao dịch trong giờ đặc biệt (22:00-05:59):")
print(f"   - Số giao dịch: {len(unusual_hours):,} ({len(unusual_hours)/len(df)*100:.2f}%)")
print(f"   - Trung bình tiền: ${unusual_hours['Amount'].mean():,.2f}")
print(f"   - % High Risk: {(unusual_hours['RiskLevel']=='High').sum()/len(unusual_hours)*100:.2f}%")

unusual_times = unusual_hours.groupby('Hour').agg({
    'Amount': ['count', 'mean', 'max'],
    'RiskLevel': lambda x: (x=='High').sum()
}).round(2)
print("\n   Chi tiết theo giờ:")
print(unusual_times)

# Night transactions with high amount
night_high_risk = unusual_hours[(unusual_hours['RiskLevel']=='High') & (unusual_hours['Amount'] > 100000)]
print(f"\n📌 Giao dịch High Risk (>$100K) vào ban đêm: {len(night_high_risk):,} giao dịch")

# 2. GEOGRAPHIC ANOMALIES
print("\n\n2️⃣  PHÂN TÍCH ĐỊADIỂM (Bất thường về địa bàn)")
print("-" * 80)

# Transactions crossing unusual location pairs
location_pairs = df.groupby(['Merchant', 'Location']).agg({
    'Amount': ['count', 'mean', 'sum'],
    'RiskLevel': lambda x: (x=='High').sum()
}).round(2)
location_pairs.columns = ['Count', 'AvgAmount', 'TotalAmount', 'HighRiskCount']
location_pairs = location_pairs.sort_values('Count', ascending=False)

print(f"\n📌 Top 15 cặp Merchant-Location:")
print(location_pairs.head(15))

# Unusual location sequences for same account
print(f"\n📌 Phân tích chuyển động địa địa lý nhanh chóng:")
account_locations = df.groupby('AccountID')['Location'].nunique()
multi_location_accounts = account_locations[account_locations > 3].sort_values(ascending=False)
print(f"   - Số tài khoản giao dịch ở 4+ địa điểm: {len(multi_location_accounts)}")
print(f"   - Top 10 tài khoản hoạt động ở nhiều vị trí:")
for account, locations in multi_location_accounts.head(10).items():
    acct_df = df[df['AccountID'] == account]
    print(f"     {account}: {locations} vị trí, {len(acct_df)} giao dịch")

# 3. MERCHANT ANOMALIES
print("\n\n3️⃣  PHÂN TÍCH NHÀ CUNG CẤP (Merchant bất thường)")
print("-" * 80)

merchant_analysis = df.groupby('Merchant').agg({
    'Amount': ['count', 'mean', 'std', 'min', 'max'],
    'RiskLevel': lambda x: (x=='High').sum()
}).round(2)
merchant_analysis.columns = ['Count', 'AvgAmount', 'StdDev', 'MinAmount', 'MaxAmount', 'HighRiskCount']
merchant_analysis['HighRiskPct'] = (merchant_analysis['HighRiskCount'] / merchant_analysis['Count'] * 100).round(2)
merchant_analysis = merchant_analysis.sort_values('HighRiskPct', ascending=False)

print(f"\n📌 Merchant có % giao dịch High Risk cao nhất:")
print(merchant_analysis[['Count', 'AvgAmount', 'MaxAmount', 'HighRiskPct']].head(10))

# Merchants with high variability
print(f"\n📌 Merchant có độ biến động tiền tệ cao:")
high_std_merchants = merchant_analysis[merchant_analysis['StdDev'] > merchant_analysis['AvgAmount']]
print(high_std_merchants[['Count', 'AvgAmount', 'StdDev', 'MinAmount', 'MaxAmount']].head(10))

# 4. ACCOUNT ANOMALIES
print("\n\n4️⃣  PHÂN TÍCH TÀI KHOẢN (Tài khoản bất thường)")
print("-" * 80)

account_analysis = df.groupby('AccountID').agg({
    'Amount': ['count', 'mean', 'std', 'sum', 'max'],
    'RiskLevel': lambda x: (x=='High').sum(),
    'TransactionType': 'nunique',
    'Location': 'nunique'
}).round(2)
account_analysis.columns = ['TxnCount', 'AvgAmount', 'StdDev', 'TotalAmount', 'MaxAmount', 'HighRiskCount', 'TxnTypes', 'Locations']
account_analysis['HighRiskPct'] = (account_analysis['HighRiskCount'] / account_analysis['TxnCount'] * 100).round(2)
account_analysis = account_analysis.sort_values('TotalAmount', ascending=False)

print(f"\n📌 Top 10 tài khoản theo tổng tiền giao dịch:")
print(account_analysis[['TxnCount', 'AvgAmount', 'TotalAmount', 'HighRiskPct']].head(10))

# Accounts with unusual patterns
print(f"\n📌 Tài khoản có mức độ biến động cao (Std > Avg):")
high_volatility_accounts = account_analysis[account_analysis['StdDev'] > account_analysis['AvgAmount']]
print(high_volatility_accounts[['TxnCount', 'AvgAmount', 'StdDev', 'MaxAmount']].head(10))

# Accounts with mostly high-risk transactions
high_risk_accounts = account_analysis[account_analysis['HighRiskPct'] > 98]
print(f"\n📌 Tài khoản có >98% giao dịch High Risk: {len(high_risk_accounts)}")
if len(high_risk_accounts) > 0:
    print(high_risk_accounts[['TxnCount', 'AvgAmount', 'HighRiskPct']].head(10))

# 5. TRANSACTION VELOCITY ANALYSIS
print("\n\n5️⃣  PHÂN TÍCH VẬN TỐC (Giao dịch nhanh chóng)")
print("-" * 80)

df_sorted = df.sort_values(['AccountID', 'Timestamp']).reset_index(drop=True)
df_sorted['TimeDiff'] = df_sorted.groupby('AccountID')['Timestamp'].diff().dt.total_seconds() / 60  # minutes

rapid_txns = df_sorted[df_sorted['TimeDiff'] < 5]  # Less than 5 minutes
print(f"\n📌 Giao dịch liên tiếp < 5 phút: {len(rapid_txns):,} ({len(rapid_txns)/len(df)*100:.2f}%)")
print(f"   - Trung bình tiền: ${rapid_txns['Amount'].mean():,.2f}")
print(f"   - % High Risk: {(rapid_txns['RiskLevel']=='High').sum()/len(rapid_txns)*100:.2f}%")

# Accounts with high transaction frequency
daily_txn_count = df.groupby(['AccountID', 'Date'])['Amount'].count()
high_freq_accounts = daily_txn_count[daily_txn_count > 50].reset_index()
print(f"\n📌 Tài khoản với >50 giao dịch/ngày: {high_freq_accounts['AccountID'].nunique()}")
if len(high_freq_accounts) > 0:
    print("   Top 10 ngày hoạt động cao:")
    top_days = high_freq_accounts.sort_values('Amount', ascending=False).head(10)
    for idx, row in top_days.iterrows():
        print(f"     {row['AccountID']}: {int(row['Amount'])} txn on {row['Date']}")

# 6. AMOUNT OUTLIERS
print("\n\n6️⃣  PHÂN TÍCH TIỀN TỆ (Giao dịch bất thường)")
print("-" * 80)

Q3_amount = df['Amount'].quantile(0.75)
Q1_amount = df['Amount'].quantile(0.25)
IQR = Q3_amount - Q1_amount
upper_bound = Q3_amount + 1.5 * IQR

outlier_txns = df[df['Amount'] > upper_bound]
print(f"\n📌 Giao dịch vượt ngưỡng IQR (>Q3+1.5*IQR): {len(outlier_txns):,} ({len(outlier_txns)/len(df)*100:.2f}%)")
print(f"   - Ngưỡng: ${upper_bound:,.2f}")
print(f"   - Trung bình: ${outlier_txns['Amount'].mean():,.2f}")
print(f"   - Max: ${outlier_txns['Amount'].max():,.2f}")
print(f"   - % High Risk: {(outlier_txns['RiskLevel']=='High').sum()/len(outlier_txns)*100:.2f}%")

# Extremely large transactions
extreme_txns = df[df['Amount'] > 500000]
print(f"\n📌 Giao dịch siêu lớn (>$500K): {len(extreme_txns):,} giao dịch")
print(extreme_txns[['Timestamp', 'AccountID', 'Merchant', 'Location', 'Amount', 'TransactionType']].sort_values('Amount', ascending=False).head(10))

# Zero or very small amounts (potential fraud)
zero_txns = df[df['Amount'] < 1]
print(f"\n📌 Giao dịch rất nhỏ (<$1): {len(zero_txns):,}")

# 7. TRANSACTION TYPE ANOMALIES
print("\n\n7️⃣  PHÂN TÍCH LOẠI GIAO DỊCH (Loại bất thường)")
print("-" * 80)

txn_type_analysis = df.groupby('TransactionType').agg({
    'Amount': ['count', 'mean', 'sum', 'max'],
    'RiskLevel': lambda x: (x=='High').sum()
}).round(2)
txn_type_analysis.columns = ['Count', 'AvgAmount', 'TotalAmount', 'MaxAmount', 'HighRiskCount']
txn_type_analysis['HighRiskPct'] = (txn_type_analysis['HighRiskCount'] / txn_type_analysis['Count'] * 100).round(2)

print(f"\n📌 Phân bố theo loại giao dịch:")
print(txn_type_analysis)

# Unusual patterns by type
print(f"\n📌 Giao dịch Withdrawal bất thường (>$100K):")
large_withdrawals = df[(df['TransactionType']=='Withdrawal') & (df['Amount']>100000)]
print(f"   - Số lượng: {len(large_withdrawals):,}")
print(f"   - Trung bình: ${large_withdrawals['Amount'].mean():,.2f}")

# 8. CONCENTRATION ANALYSIS
print("\n\n8️⃣  PHÂN TÍCH TẬP TRUNG (Giao dịch tập trung)")
print("-" * 80)

# Merchant concentration
merchant_concentration = (df.groupby('Merchant').size() / len(df) * 100).sort_values(ascending=False)
top_3_concentration = merchant_concentration.head(3).sum()
print(f"\n📌 Tập trung Merchant:")
print(f"   - Top 3 merchant chiếm: {top_3_concentration:.2f}% giao dịch")
print(f"   - Độ tập trung Herfindahl: {(merchant_concentration**2).sum():.2f}%")

# Location concentration
location_concentration = (df.groupby('Location').size() / len(df) * 100).sort_values(ascending=False)
top_3_location = location_concentration.head(3).sum()
print(f"\n📌 Tập trung địa điểm:")
print(f"   - Top 3 vị trí chiếm: {top_3_location:.2f}% giao dịch")

# Account concentration
account_concentration = (df.groupby('AccountID').size() / len(df) * 100).sort_values(ascending=False)
print(f"\n📌 Tập trung tài khoản:")
print(f"   - Top account chiếm: {account_concentration.iloc[0]:.2f}% giao dịch")
print(f"   - Top 5 account chiếm: {account_concentration.head(5).sum():.2f}% giao dịch")

# 9. SUMMARY OF HIGH-RISK PATTERNS
print("\n\n9️⃣  TÓM TẮT CÁC DẠNG GIAO DỊCH NGUY HIỂM")
print("-" * 80)

dangerous_patterns = {
    'Night Transactions (>$100K)': len(night_high_risk),
    'Rapid Consecutive Txns (<5min)': len(rapid_txns),
    'Amount Outliers (>IQR upper)': len(outlier_txns),
    'Extremely Large Txns (>$500K)': len(extreme_txns),
    'Multi-location Accounts (4+ places)': len(multi_location_accounts),
    'High-volatility Accounts': len(high_volatility_accounts),
    'Nearly All High-Risk Accounts': len(high_risk_accounts)
}

print("\n📌 Số giao dịch/tài khoản theo dạng bất thường:")
for pattern, count in sorted(dangerous_patterns.items(), key=lambda x: x[1], reverse=True):
    print(f"   - {pattern}: {count:,}")

print("\n" + "="*80)
print("✅ Phân tích hoàn tất")
print("="*80)
