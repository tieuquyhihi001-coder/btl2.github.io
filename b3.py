import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path


def get_risk_level(amount: float) -> str:
    if amount >= 2000:
        return 'High Risk'
    if amount >= 800:
        return 'Medium Risk'
    return 'Low Risk'


@st.cache_data
def load_data(source):
    if isinstance(source, (str, Path)):
        source = Path(source)
        if source.suffix.lower() == '.xlsx':
            df = pd.read_excel(source)
        else:
            df = pd.read_csv(source)
    else:
        filename = getattr(source, 'name', '')
        if filename.lower().endswith('.xlsx'):
            df = pd.read_excel(source)
        else:
            df = pd.read_csv(source)

    required_cols = [
        'Timestamp',
        'Amount',
        'TransactionType',
        'Location',
        'Merchant',
        'AccountID',
        'TransactionID',
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Thiếu cột dữ liệu: {missing}")

    df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
    df['Amount'] = pd.to_numeric(df['Amount'], errors='coerce')
    df = df.dropna(subset=['Timestamp', 'Amount'])
    df['RiskLevel'] = df['Amount'].apply(get_risk_level)
    df['Date'] = df['Timestamp'].dt.strftime('%Y-%m-%d')
    return df


def build_summary(df: pd.DataFrame):
    risk_counts = df['RiskLevel'].value_counts().reindex(
        ['High Risk', 'Medium Risk', 'Low Risk'], fill_value=0
    )
    high_risk_timeseries = (
        df[df['RiskLevel'] == 'High Risk']
        .groupby('Date')
        .size()
        .reset_index(name='count')
        .sort_values('Date')
    )
    location_counts = (
        df[df['RiskLevel'] == 'High Risk']
        .groupby('Location')
        .size()
        .reset_index(name='count')
        .sort_values('count', ascending=False)
        .head(10)
    )
    recent_anomalies = (
        df[df['RiskLevel'] != 'Low Risk']
        .sort_values('Timestamp', ascending=False)
        .head(10)
    )
    return risk_counts, high_risk_timeseries, location_counts, recent_anomalies


def main():
    st.set_page_config(
        page_title='Phát hiện Gian lận - Dashboard',
        page_icon='🛡️',
        layout='wide',
    )

    st.title('📊 Dashboard Phát hiện Gian lận tài chính')
    st.markdown(
        'Ứng dụng Python trực quan hóa các mức rủi ro giao dịch, xu hướng cao điểm và các địa điểm bất thường.'
    )

    with st.sidebar:
        st.header('Cấu hình dữ liệu')
        uploaded_file = st.file_uploader('Tải file dữ liệu', type=['csv', 'xlsx'])
        use_default = st.checkbox('Sử dụng file dữ liệu mặc định nếu có', value=True)
        if not use_default:
            st.warning('Vui lòng tải lên file CSV hoặc Excel chứa dữ liệu giao dịch.')

    source = uploaded_file
    if source is None and use_default:
        default_paths = [
            Path('financial_anomaly_data.csv'),
            Path(r'd:\bài tập KHDL và AI\excel\kiểm soát rủi do và phát hiện gian lận\financial.excel.xlsx'),
        ]
        for default_path in default_paths:
            if default_path.exists():
                source = default_path
                break

    if source is None:
        st.error(
            'Không tìm thấy dữ liệu. Vui lòng tải lên file CSV/Excel hoặc đặt file mặc định vào thư mục hiện tại.'
        )
        return

    try:
        df = load_data(source)
    except Exception as exc:
        st.error(f'Lỗi khi tải dữ liệu: {exc}')
        return

    risk_counts, high_risk_timeseries, location_counts, recent_anomalies = build_summary(df)

    st.subheader('Tổng quan dữ liệu')
    col1, col2, col3 = st.columns(3)
    col1.metric('Tổng giao dịch', f'{len(df):,}')
    col2.metric('Giao dịch High Risk', f'{int(risk_counts.get("High Risk", 0)):,}')
    col3.metric('Giao dịch Medium Risk', f'{int(risk_counts.get("Medium Risk", 0)):,}')

    st.markdown('---')
    left, right = st.columns((1, 1))

    with left:
        fig_pie = px.pie(
            names=risk_counts.index,
            values=risk_counts.values,
            hole=0.55,
            color=risk_counts.index,
            color_discrete_map={
                'High Risk': '#ef4444',
                'Medium Risk': '#f59e0b',
                'Low Risk': '#3b82f6',
            },
            title='Phân bổ mức độ rủi ro',
        )
        fig_pie.update_traces(textposition='inside', textinfo='percent+label')
        fig_pie.update_layout(margin=dict(t=40, b=0, l=0, r=0), legend_title_text='')
        st.plotly_chart(fig_pie, width='stretch')

    with right:
        if high_risk_timeseries.empty:
            st.info('Không có giao dịch High Risk để hiển thị xu hướng.')
        else:
            fig_line = px.line(
                high_risk_timeseries,
                x='Date',
                y='count',
                title='Xu hướng giao dịch High Risk theo ngày',
                labels={'count': 'Số giao dịch High Risk', 'Date': 'Ngày'},
            )
            fig_line.update_traces(mode='lines+markers', line=dict(color='#ef4444'))
            fig_line.update_layout(xaxis_tickangle=-45, margin=dict(t=40, b=40, l=0, r=0))
            st.plotly_chart(fig_line, width='stretch')

    st.markdown('---')
    st.subheader('Top địa điểm High Risk')
    if location_counts.empty:
        st.info('Không có địa điểm High Risk để hiển thị.')
    else:
        fig_bar = px.bar(
            location_counts,
            y='Location',
            x='count',
            orientation='h',
            title='Top 10 địa điểm High Risk',
            labels={'count': 'Số giao dịch High Risk', 'Location': 'Địa điểm'},
            color='count',
            color_continuous_scale='Blues',
        )
        fig_bar.update_layout(margin=dict(t=40, b=40, l=0, r=0), yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig_bar, width='stretch')

    st.markdown('---')
    st.subheader('Giao dịch bất thường gần đây')
    if recent_anomalies.empty:
        st.info('Không tìm thấy giao dịch bất thường gần đây.')
    else:
        st.dataframe(
            recent_anomalies[
                ['Timestamp', 'TransactionType', 'Location', 'Merchant', 'Amount', 'RiskLevel']
            ].rename(columns={
                'Timestamp': 'Thời gian',
                'TransactionType': 'Loại giao dịch',
                'Location': 'Địa điểm',
                'Merchant': 'Merchant',
                'Amount': 'Số tiền',
                'RiskLevel': 'Mức độ rủi ro',
            }),
            width='stretch',
        )

    st.markdown('---')
    st.subheader('Sample dữ liệu thô')
    st.dataframe(df.head(10), width='stretch')


if __name__ == '__main__':
    main()
