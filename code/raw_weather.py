"""Raw DKA -> weather-expected daily energy sums; inherited geometry and PVWatts formulas."""
import json
import numpy as np
import pandas as pd
import pvlib
from paths import DATA
def calculate_poa_irradiance(
    df: pd.DataFrame,
    lat: float = -23.762,
    lon: float = 133.874,
    tz: str = 'Australia/Darwin',
    altitude: float = 546.0,
    tilt: float = 20.0,  # Góc nghiêng tấm pin (ví dụ: 24 độ)
    azimuth: float = 0.0 # Góc phương vị (Bắc = 0 độ, đặc trưng ở Nam Bán Cầu)
) -> pd.DataFrame:
    """
    Tính toán và thêm cột 'dni' và 'gpoa' vào DataFrame.
    """
    df = df.copy()
    ghi_col = 'Global_Horizontal_Radiation'
    dhi_col = 'Diffuse_Horizontal_Radiation'

    # 1. Đảm bảo Index của DataFrame có múi giờ chính xác
    if df.index.tz is None:
        df.index = df.index.tz_localize(tz, ambiguous='NaT', nonexistent='NaT')
    else:
        df.index = df.index.tz_convert(tz)

    # 2. Khởi tạo đối tượng vị trí địa lý
    site = pvlib.location.Location(lat, lon, tz, altitude)
    
    # 3. Tính toán vị trí Mặt Trời
    solar_position = site.get_solarposition(df.index)
    zenith = solar_position['apparent_zenith']
    solar_azimuth = solar_position['azimuth']
    
    # 4. Tính toán DNI (Xử lý an toàn lỗi chia cho 0 lúc bình minh/hoàng hôn)
    dni = pvlib.irradiance.dni(
        ghi=df[ghi_col],
        dhi=df[dhi_col],
        zenith=zenith,
        dni_clear=None,
        clearsky_tolerance=1.1, # Dung sai để lọc nhiễu viền mây
        zenith_threshold_for_zero_dni=88.0, 
        zenith_threshold_for_clearsky_limit=80.0
    )
    
    # Thêm cột DNI vào DF (loại bỏ các giá trị âm không hợp lý do lỗi cảm biến GHI/DHI)
    df['dni'] = dni.fillna(0).clip(lower=0)
    
    dni_extra = pvlib.irradiance.get_extra_radiation(df.index)

    # 5. Tính toán GPOA bằng mô hình Perez
    # Perez là mô hình quang học (transposition model) chính xác nhất hiện nay
    poa = pvlib.irradiance.get_total_irradiance(
        surface_tilt=tilt,
        surface_azimuth=azimuth,
        solar_zenith=zenith,
        solar_azimuth=solar_azimuth,
        dni=df['dni'],
        ghi=df[ghi_col],
        dhi=df[dhi_col],
        model='perez', 
        dni_extra=dni_extra
    )
    
    aoi = pvlib.irradiance.aoi(tilt, azimuth, zenith, solar_azimuth)
    aoi = aoi.clip(0, 90)  # Góc tới không thể > 90°
    #iam = pvlib.iam.physical(aoi, n=1.526, K=4e-3, L=0.002)
    iam_beam = pvlib.iam.martin_ruiz(aoi, a_r=0.16)
    
    # 7. Áp dụng IAM thủ công CHO TỪNG THÀNH PHẦN
    # ✅ Cách đúng: Áp dụng IAM riêng cho từng thành phần
    iam_diffuse = pvlib.iam.martin_ruiz(60, a_r=0.16)  # Góc tới trung bình cho diffuse
    iam_ground = pvlib.iam.martin_ruiz(0, a_r=0.16)    # Góc tới cho reflected

    # Thêm cột GPOA vào DF
    df['poa_global'] = (
        poa['poa_direct'] * iam_beam +      # Beam có IAM theo góc tới
        poa['poa_diffuse'] * iam_diffuse +  # Diffuse dùng IAM trung bình
        poa['poa_ground_diffuse'] * iam_ground      # Ground dùng IAM cố định
    ).fillna(0).clip(lower=0)
    
    return df
def calculate_tcell_pvwatts_full(
    df: pd.DataFrame, 
    gpoa_col: str = 'poa_global', 
    tamb_col: str = 'Weather_Temperature_Celsius',
    noct: float = 45.0,          # NOCT từ datasheet tấm pin
    eta_stc: float = 0.15,       # Hiệu suất danh định ở STC (ví dụ 15% = 0.15)
    gamma: float = -0.004,       # Hệ số nhiệt độ công suất (ví dụ -0.4%/C = -0.004)
    mounting_delta: float = 4.0  # 0.0 cho khung hở (DKA), 4.0 cho áp mái
) -> pd.Series:
    """
    Tính nhiệt độ cell chính xác theo mô hình PVWatts đầy đủ (NREL) 
    khi KHÔNG CÓ dữ liệu tốc độ gió.
    """
    # 1. Tính INOCT dựa trên kiểu lắp đặt
    inoct = noct + mounting_delta
    
    # 2. Định nghĩa các hằng số vật lý của NREL
    tau_alpha = 0.9
    
    # Hệ số đặc trưng cho khả năng truyền nhiệt của module
    C = (inoct - 20.0) / 800.0
    
    # 3. Trích xuất chuỗi dữ liệu
    G = df[gpoa_col]
    T_amb = df[tamb_col]
    
    # 4. Giải phương trình tường minh để phá vỡ vòng lặp toán học:
    # Công thức gốc sau khi thế eta_m vào và cô lập T_cell sẽ có dạng:
    # T_cell = T_amb + G * C * (1 - (eta_stc * (1 + gamma*(T_cell - 25))) / tau_alpha)
    
    # Đặt các hằng số trung gian để tính toán cho nhanh và sạch code
    num = T_amb + G * C * (1.0 - (eta_stc / tau_alpha) + (eta_stc * gamma * 25.0 / tau_alpha))
    den = 1.0 + G * C * (eta_stc * gamma / tau_alpha)
    
    T_cell = num / den
    
    # 5. Xử lý an toàn: Vào ban đêm (G = 0), T_cell bắt buộc phải bằng T_amb
    T_cell = np.where(G > 1.0, T_cell, T_amb)
    
    return pd.Series(T_cell, index=df.index, name='t_cell_pvwatts')
def select_clear_sky_points(df, min_csi=0.80, max_csi=1.15):
    """Causal clear-sky selector: no rolling window and no future samples."""
    site = pvlib.location.Location(-23.76021113136282, 133.8783168652528,
                                   tz='Australia/Darwin', altitude=546.0)
    cs = site.get_clearsky(df.index)
    csi = df['Global_Horizontal_Radiation'] / cs['ghi'].replace(0, np.nan)
    dhi_ok = (
        df['Diffuse_Horizontal_Radiation'].ge(0)
        & df['Diffuse_Horizontal_Radiation'].le(df['Global_Horizontal_Radiation'] * 1.10 + 20)
    )
    mask = cs['ghi'].ge(50) & csi.between(min_csi, max_csi) & dhi_ok
    return df.loc[mask.fillna(False)].copy()
def daily_from_raw(site):
    cfg=json.loads((DATA/'metadata/sites.json').read_text(encoding='utf8'))[site]
    raw=pd.read_csv(DATA/'raw'/cfg['file'],parse_dates=['timestamp'],index_col='timestamp')
    raw=raw.loc[~raw.index.duplicated(keep='first')].sort_index()
    raw.index=raw.index.tz_localize('Australia/Darwin',ambiguous='NaT',nonexistent='NaT') if raw.index.tz is None else raw.index.tz_convert('Australia/Darwin')
    raw=raw.loc[~raw.index.isna()].copy()
    for c in ['Active_Power','Global_Horizontal_Radiation','Diffuse_Horizontal_Radiation','Weather_Temperature_Celsius']:raw[c]=pd.to_numeric(raw[c],errors='coerce')
    physical=raw.Global_Horizontal_Radiation.between(0,1400)&raw.Diffuse_Horizontal_Radiation.between(0,1400)&raw.Weather_Temperature_Celsius.between(-20,60)&raw.Active_Power.between(0,1.10*cfg['inverter_kw'])
    env=calculate_poa_irradiance(raw.loc[physical],lat=-23.76021113136282,lon=133.8783168652528,tilt=20.,azimuth=0.)
    env['t_cell']=calculate_tcell_pvwatts_full(env,noct=cfg['noct_c'],eta_stc=cfg['eta_stc'],gamma=cfg['gamma_pdc'],mounting_delta=cfg['mounting_delta_c'])
    perf=select_clear_sky_points(env.replace([np.inf,-np.inf],np.nan),.80,1.15)
    perf=perf.loc[perf.poa_global.ge(50)&perf.Active_Power.ge(.01*cfg['array_rating_kw'])].copy()
    perf['p_dc_weather']=cfg['array_rating_kw']*(perf.poa_global/1000)*(1+cfg['gamma_pdc']*(perf.t_cell-44.01))
    return perf[['Active_Power','p_dc_weather']].resample('D').sum(min_count=1)
