import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

# Cấu hình giao diện Streamlit
st.set_page_config(
    page_title="Hệ thống Phát hiện Gian lận Tài chính",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("📊 ỨNG DỤNG DỰ ĐOÁN GIAN LẬN TÀI CHÍNH")
st.markdown(
    "Ứng dụng này sử dụng đại số ma trận (PCA) và học máy không giám sát (Isolation Forest) "
    "để phân tích cấu trúc dữ liệu và phát hiện các giao dịch bất thường."
)

st.sidebar.header("📁 Chọn dữ liệu & cấu hình")
uploaded_file = st.sidebar.file_uploader(
    "Tải lên file dữ liệu giao dịch (CSV/Excel)", type=["csv", "xlsx", "xls"]
)

default_paths = [
    Path(r"d:\bài tập KHDL và AI\excel\kiểm soát rủi do và phát hiện gian lận\financial.excel.xlsx"),
    Path("financial.excel.xlsx"),
    Path("financial_anomaly_data.csv"),
    Path.home() / "Downloads" / "financial_anomaly_data.csv",
]

contamination = st.sidebar.slider(
    "Tỷ lệ bất thường dự kiến (contamination)",
    min_value=0.001,
    max_value=0.05,
    value=0.01,
    step=0.001,
)
test_size = st.sidebar.slider(
    "Tỷ lệ dữ liệu Test",
    min_value=0.1,
    max_value=0.5,
    value=0.2,
    step=0.05,
)
use_all_data = st.sidebar.checkbox(
    "Sử dụng toàn bộ dữ liệu (nếu có)",
    value=True,
)
max_samples = st.sidebar.number_input(
    "Số dòng tối đa để lấy mẫu nếu không dùng toàn bộ dữ liệu",
    min_value=1000,
    max_value=1000000,
    value=220000,
    step=5000,
)

@st.cache_data
def load_and_preprocess(source, use_all, max_rows):
    if isinstance(source, (str, Path)):
        file_name = str(source).lower()
    else:
        file_name = source.name.lower()
        
    if file_name.endswith('.csv'):
        df = pd.read_csv(source, sep=None, engine="python")
    elif file_name.endswith(('.xls', '.xlsx')):
        df = pd.read_excel(source)
    else:
        raise ValueError("Định dạng file không được hỗ trợ. Vui lòng dùng CSV hoặc Excel.")
        
    original_rows = len(df)
    if not use_all and original_rows > max_rows:
        df = df.sample(max_rows, random_state=42).reset_index(drop=True)

    required_cols = ['Timestamp', 'Amount', 'TransactionType', 'Location', 'Merchant']
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Thiếu cột dữ liệu: {missing_cols}")

    df['Timestamp'] = pd.to_datetime(df['Timestamp'], format='%d-%m-%Y %H:%M', errors='coerce')
    df['Amount'] = pd.to_numeric(df['Amount'], errors='coerce')

    df = df.dropna(subset=required_cols)
    df['Hour'] = df['Timestamp'].dt.hour
    df['DayOfWeek'] = df['Timestamp'].dt.dayofweek
    df[['TransactionType', 'Location', 'Merchant']] = df[
        ['TransactionType', 'Location', 'Merchant']
    ].fillna('Unknown')
    df = df.reset_index(drop=True)
    return df, original_rows

source = None
if uploaded_file is not None:
    source = uploaded_file
else:
    for default_path in default_paths:
        if default_path.exists():
            source = default_path
            break

if source is None:
    st.error(
        "Không tìm thấy file dữ liệu. Vui lòng tải lên file CSV/Excel hoặc đảm bảo file nằm đúng đường dẫn mặc định."
    )
    st.stop()

try:
    with st.spinner("⏳ Đang đọc và tiền xử lý dữ liệu..."):
        df_clean, original_rows = load_and_preprocess(source, use_all_data, max_samples)

    st.header("📈 1. Tổng quan Dữ liệu Giao dịch")
    if use_all_data or original_rows <= max_samples:
        st.success(f"Đang phân tích toàn bộ dữ liệu: {original_rows:,} dòng")
    else:
        st.info(
            f"Dữ liệu gốc: {original_rows:,} dòng. Đang lấy mẫu {len(df_clean):,} dòng để phân tích."
        )

    col1, col2, col3 = st.columns(3)
    col1.metric("Tổng số giao dịch", f"{len(df_clean):,}")
    col2.metric("Giao dịch lớn nhất", f"${df_clean['Amount'].max():,.2f}")
    col3.metric("Số tài khoản duy nhất", df_clean['AccountID'].nunique())

    st.markdown("*Dữ liệu đầu vào*")
    st.dataframe(df_clean.head(), width='stretch')

    cat_cols = ['TransactionType', 'Location', 'Merchant']
    num_cols = ['Amount', 'Hour', 'DayOfWeek']

    df_encoded = pd.get_dummies(df_clean[cat_cols], drop_first=True, dtype=float)
    scaler = StandardScaler()
    X_num_scaled = scaler.fit_transform(df_clean[num_cols])
    X = np.hstack((X_num_scaled, df_encoded.values))
    if np.isnan(X).any():
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    X_train, X_test, idx_train, idx_test = train_test_split(
        X, np.arange(len(df_clean)), test_size=test_size, random_state=42
    )

    st.header("✂️ 2. Chia dữ liệu Train / Test")
    st.info(
        f"Train: {X_train.shape[0]} dòng | Test: {X_test.shape[0]} dòng"
    )

    pca = PCA(n_components=2)
    pca.fit(X_train)
    X_test_pca = pca.transform(X_test)

    model = IsolationForest(contamination=contamination, random_state=42)
    model.fit(X_train)
    test_preds = model.predict(X_test)

    df_test_results = df_clean.iloc[idx_test].copy()
    df_test_results['PCA1'] = X_test_pca[:, 0]
    df_test_results['PCA2'] = X_test_pca[:, 1]
    df_test_results['Dự đoán'] = np.where(
        test_preds == -1,
        'Gian lận (Bất thường)',
        'Bình thường',
    )

    num_anomalies = int((test_preds == -1).sum())
    st.warning(
        f"🚨 Phát hiện {num_anomalies} giao dịch nghi vấn gian lận trên tập Test."
    )

    st.header("📊 3. Báo cáo Phân tích Gian lận")
    
    num_normal = int((test_preds == 1).sum())
    fraud_rate = (num_anomalies / len(test_preds)) * 100
    
    col_r1, col_r2, col_r3, col_r4 = st.columns(4)
    col_r1.metric("Giao dịch Bình thường", f"{num_normal:,}")
    col_r2.metric("Giao dịch Gian lận", f"{num_anomalies:,}")
    col_r3.metric("Tỷ lệ Gian lận (%)", f"{fraud_rate:.2f}%")
    col_r4.metric("Tổng giao dịch kiểm thử", f"{len(test_preds):,}")
    
    df_anomaly_all = df_test_results[df_test_results['Dự đoán'] == 'Gian lận (Bất thường)']
    df_normal_all = df_test_results[df_test_results['Dự đoán'] == 'Bình thường']
    
    st.markdown("---")
    st.subheader("💰 Phân tích Giá trị Giao dịch")
    col_stat1, col_stat2 = st.columns(2)
    
    with col_stat1:
        st.markdown("*Giao dịch Bình thường:*")
        st.write(f"- Giá trị trung bình: ${df_normal_all['Amount'].mean():,.2f}")
        st.write(f"- Giá trị Min: ${df_normal_all['Amount'].min():,.2f}")
        st.write(f"- Giá trị Max: ${df_normal_all['Amount'].max():,.2f}")
        st.write(f"- Độ lệch chuẩn: ${df_normal_all['Amount'].std():,.2f}")
    
    with col_stat2:
        st.markdown("*Giao dịch Gian lận:*")
        if not df_anomaly_all.empty:
            st.write(f"- Giá trị trung bình: ${df_anomaly_all['Amount'].mean():,.2f}")
            st.write(f"- Giá trị Min: ${df_anomaly_all['Amount'].min():,.2f}")
            st.write(f"- Giá trị Max: ${df_anomaly_all['Amount'].max():,.2f}")
            st.write(f"- Độ lệch chuẩn: ${df_anomaly_all['Amount'].std():,.2f}")
        else:
            st.write("Không có dữ liệu gian lận")
    
    st.markdown("---")
    st.subheader("🏪 Phân tích theo Merchant")
    
    col_mrch1, col_mrch2 = st.columns(2)
    with col_mrch1:
        st.markdown("*Top Merchant có gian lận:*")
        if not df_anomaly_all.empty:
            merchant_fraud = df_anomaly_all['Merchant'].value_counts().head(10).reset_index()
            merchant_fraud.columns = ['Merchant', 'Số ca gian lận']
            merchant_fraud = merchant_fraud.sort_values('Số ca gian lận')
            fig_merchant = px.bar(
                merchant_fraud,
                y='Merchant',
                x='Số ca gian lận',
                title='Top 10 Merchant có gian lận',
                color='Số ca gian lận',
                color_continuous_scale='Reds',
                orientation='h',
            )
            st.plotly_chart(fig_merchant, width='stretch')
    
    with col_mrch2:
        st.markdown("*Tỷ lệ gian lận theo Merchant:*")
        merchant_stats = df_test_results.groupby('Merchant').agg({
            'Dự đoán': lambda x: (x == 'Gian lận (Bất thường)').sum(),
            'TransactionID': 'count',
        }).reset_index()
        merchant_stats.columns = ['Merchant', 'Gian lận', 'Tổng giao dịch']
        merchant_stats['Tỷ lệ (%)'] = (merchant_stats['Gian lận'] / merchant_stats['Tổng giao dịch'] * 100).round(2)
        merchant_stats = merchant_stats.sort_values('Tỷ lệ (%)', ascending=False).head(10)
        st.dataframe(merchant_stats, width='stretch')
    
    st.markdown("---")
    st.subheader("📍 Phân tích theo Vị trí (Location)")
    
    col_loc1, col_loc2 = st.columns(2)
    with col_loc1:
        location_fraud = df_test_results.groupby('Location').agg({
            'Dự đoán': lambda x: (x == 'Gian lận (Bất thường)').sum(),
        }).reset_index().sort_values('Dự đoán', ascending=False)
        location_fraud.columns = ['Location', 'Số ca gian lận']
        fig_loc = px.sunburst(
            location_fraud,
            names='Location',
            values='Số ca gian lận',
            title='Phân bố gian lận theo Vị trí (Sunburst)',
            color='Số ca gian lận',
            color_continuous_scale='Oranges',
        )
        st.plotly_chart(fig_loc, width='stretch')
    
    with col_loc2:
        location_stats = df_test_results.groupby('Location').agg({
            'Dự đoán': lambda x: (x == 'Gian lận (Bất thường)').sum(),
            'TransactionID': 'count',
        }).reset_index()
        location_stats.columns = ['Location', 'Gian lận', 'Tổng giao dịch']
        location_stats['Tỷ lệ (%)'] = (location_stats['Gian lận'] / location_stats['Tổng giao dịch'] * 100).round(2)
        location_stats = location_stats.sort_values('Tỷ lệ (%)', ascending=False)
        
        fig_loc_pie = px.pie(
            location_stats,
            names='Location',
            values='Tổng giao dịch',
            title='Tỷ lệ giao dịch theo Vị trí',
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        st.plotly_chart(fig_loc_pie, width="stretch")
    
    st.markdown("---")
    st.subheader("💳 Phân tích theo Loại giao dịch (Transaction Type)")
    
    txn_type_stats = df_test_results.groupby('TransactionType').agg({
        'Dự đoán': lambda x: (x == 'Gian lận (Bất thường)').sum(),
        'TransactionID': 'count',
        'Amount': ['mean', 'sum'],
    }).reset_index()
    txn_type_stats.columns = ['TransactionType', 'Gian lận', 'Tổng', 'Trung bình Amount', 'Tổng Amount']
    txn_type_stats['Tỷ lệ (%)'] = (txn_type_stats['Gian lận'] / txn_type_stats['Tổng'] * 100).round(2)
    
    col_txn1, col_txn2 = st.columns(2)
    with col_txn1:
        fig_txn_pie = px.pie(
            txn_type_stats,
            names='TransactionType',
            values='Gian lận',
            title='Tỷ lệ gian lận theo Loại giao dịch (Pie Chart)',
            color_discrete_sequence=px.colors.qualitative.Pastel,
        )
        st.plotly_chart(fig_txn_pie, width='stretch')
    
    with col_txn2:
        fig_txn_bar = px.bar(
            txn_type_stats.sort_values('Tỷ lệ (%)', ascending=True),
            x='Tỷ lệ (%)',
            y='TransactionType',
            title='Tỷ lệ gian lận theo Loại giao dịch (%)',
            color='Tỷ lệ (%)',
            color_continuous_scale='Viridis',
        )
        st.plotly_chart(fig_txn_bar, width='stretch')
    
    st.markdown("---")
    st.subheader("📊 Phân tích Phân phối Amount (Histogram & Violin Plot)")
    
    col_hist1, col_hist2 = st.columns(2)
    with col_hist1:
        fig_hist = px.histogram(
            df_test_results,
            x='Amount',
            color='Dự đoán',
            title='Phân phối giá trị Amount',
            nbins=50,
            color_discrete_map={
                'Bình thường': '#3B82F6',
                'Gian lận (Bất thường)': '#EF4444',
            },
            opacity=0.7,
        )
        st.plotly_chart(fig_hist, width='stretch')
    
    with col_hist2:
        fig_violin = px.violin(
            df_test_results,
            x='Dự đoán',
            y='Amount',
            color='Dự đoán',
            title='Phân phối Amount (Violin Plot)',
            color_discrete_map={
                'Bình thường': '#3B82F6',
                'Gian lận (Bất thường)': '#EF4444',
            },
            box=True,
            points=False,
        )
        st.plotly_chart(fig_violin, width='stretch')

    st.subheader("🔮 4. Trực quan hóa PCA & Phát hiện Gian lận")
    
    col_pca1, col_pca2 = st.columns(2)
    with col_pca1:
        fig_pca = px.scatter(
            df_test_results,
            x='PCA1',
            y='PCA2',
            color='Dự đoán',
            size='Amount',
            color_discrete_map={
                'Bình thường': '#3B82F6',
                'Gian lận (Bất thường)': '#EF4444',
            },
            hover_data=['AccountID', 'Amount', 'Location', 'TransactionType'],
            opacity=0.6,
            title='PCA 2D - Phát hiện Gian lận (Sized by Amount)',
        )
        st.plotly_chart(fig_pca, width='stretch')
    
    with col_pca2:
        fig_pca_density = px.density_contour(
            df_test_results,
            x='PCA1',
            y='PCA2',
            color='Dự đoán',
            title='PCA 2D - Mật độ Phân phối',
            color_discrete_map={
                'Bình thường': '#3B82F6',
                'Gian lận (Bất thường)': '#EF4444',
            },
        )
        st.plotly_chart(fig_pca_density, width='stretch')

    st.markdown("---")
    col_a, col_b = st.columns(2)
    with col_a:
        fig_box = px.box(
            df_test_results,
            x='Dự đoán',
            y='Amount',
            color='TransactionType',
            title='Phân phối Amount theo Dự đoán & Transaction Type',
            color_discrete_sequence=px.colors.qualitative.Bold,
        )
        st.plotly_chart(fig_box, width='stretch')
    
    with col_b:
        df_test_by_location = df_test_results.sort_values('Location')
        fig_box_loc = px.box(
            df_test_by_location,
            x='Location',
            y='Amount',
            color='Dự đoán',
            title='Amount theo Location & Dự đoán',
            color_discrete_map={
                'Bình thường': '#60A5FA',
                'Gian lận (Bất thường)': '#F87171',
            },
        )
        st.plotly_chart(fig_box_loc, width='stretch')

    with col_b:
        df_anomaly = df_test_results[df_test_results['Dự đoán'] == 'Gian lận (Bất thường)']
        if df_anomaly.empty:
            st.info('Không phát hiện ca bất thường nào trên tập Test.')
        else:
            location_counts = (
                df_anomaly['Location'].value_counts().reset_index()
            )
            location_counts.columns = ['Location', 'Số ca gian lận']
            fig_bar = px.bar(
                location_counts,
                x='Location',
                y='Số ca gian lận',
                title='Số ca gian lận theo vị trí',
                color_discrete_sequence=['#DC2626'],
            )
            st.plotly_chart(fig_bar, width='stretch')

    st.subheader('📋 4. Chi tiết giao dịch nghi ngờ')
    if not df_anomaly.empty:
        st.dataframe(
            df_anomaly[['Timestamp', 'TransactionID', 'AccountID', 'Amount', 'Merchant', 'TransactionType', 'Location']].head(100),
            width='stretch',
        )

except Exception as e:
    st.error(f"💥 Lỗi khi xử lý dữ liệu: {e}")