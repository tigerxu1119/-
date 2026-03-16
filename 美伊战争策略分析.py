import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from WindPy import w

# ==========================================
# 1. 初始化与历史事件定义
# ==========================================
w.start()

# 定义历史冲突事件库
CONFLICT_EVENTS = {
    "Gulf_War_1990": ("1990-07-01", "1991-04-01"),
    "Iraq_War_2003": ("2003-01-01", "2003-12-31"),
    "Iran_Crisis_2019": ("2019-12-15", "2020-03-15"),
    "Russia_Ukraine_2022": ("2022-01-01", "2022-07-01"),
    "Middle_East_2023": ("2023-10-01", "2026-03-16") 
}

def get_event_data(start_date, end_date):
    """
    更新代码：黄金(GC.CMX), 美指(USDX.FX), VIX(VIX.GI), 原油(CL.NYM)
    """
    codes = "GC.CMX, USDX.FX, VIX.GI, CL.NYM"
    error, df = w.wsd(codes, "close", start_date, end_date, usedf=True)
    
    if error != 0 or df is None or df.empty:
        return None
    
    # 强制重命名列，防止 Wind 返回带后缀的列名导致 KeyError
    df.columns = ['Gold', 'USD', 'VIX', 'Oil']
    
    # 计算基础收益率
    df['r_gold'] = df['Gold'].pct_change()
    df['r_usd'] = df['USD'].pct_change()
    
    # 计算20日滚动相关性
    df['corr'] = df['r_gold'].rolling(20).corr(df['r_usd'])
    
    # 计算原油的5日变动（周涨幅）
    df['oil_move'] = df['Oil'].pct_change(5).fillna(0)
    
    return df.dropna(subset=['Gold', 'USD', 'VIX', 'Oil'])

# ==========================================
# 2. 多事件回测引擎
# ==========================================
def multi_event_backtest(all_data_dict, vix_q, corr_t, oil_z):
    event_returns = []
    
    for name, data in all_data_dict.items():
        temp = data.copy()
        vix_limit = temp['VIX'].quantile(vix_q)
        oil_std = temp['oil_move'].std()
        
        temp['regime'] = 'Neutral'
        # R1: 避险
        m1 = (temp['corr'] > corr_t) & (temp['VIX'] > vix_limit)
        # R2: 美国控场
        m2 = (temp['corr'] < 0) & (temp['oil_move'] <= 0)
        # R3: 信用/通胀危机 (相关性正 + 原油异常暴涨)
        m3 = (temp['corr'] > (corr_t - 0.1)) & (temp['oil_move'] > (oil_std * oil_z))
        
        temp.loc[m1, 'regime'] = 'R1'
        temp.loc[m2, 'regime'] = 'R2'
        temp.loc[m3, 'regime'] = 'R3'
        
        pos = temp['regime'].shift(1)
        temp['w_u'], temp['w_g'] = 0.0, 0.0
        
        temp.loc[pos == 'R1', ['w_u', 'w_g']] = [1.0, 1.0]   
        temp.loc[pos == 'R2', ['w_u', 'w_g']] = [1.0, -1.0]  
        temp.loc[pos == 'R3', ['w_u', 'w_g']] = [-1.0, 1.0]  
        
        ret = (temp['w_u']*temp['r_usd'] + temp['w_g']*temp['r_gold']).fillna(0)
        event_returns.append((1 + ret).prod() - 1)
        
    return np.mean(event_returns) if event_returns else 0

# ==========================================
# 3. 运行三维寻优
# ==========================================
all_event_data = {}
for name, period in CONFLICT_EVENTS.items():
    print(f"正在读取 {name} 数据...")
    data = get_event_data(period[0], period[1])
    if data is not None:
        all_event_data[name] = data
        print(f"✅ {name} 成功载入，样本数: {len(data)}")
    else:
        print(f"⚠️ {name} 数据获取为空，请检查权限。")

if not all_event_data:
    print("❌ 所有事件数据均为空，请检查 Wind 接口！")
    w.stop()
    exit()

# 定义网格
vix_qs = [0.75, 0.85, 0.95]
corr_ts = [0.3, 0.4, 0.5, 0.6]
oil_zs = [1.0, 1.5, 2.0, 2.5] 

results = []
print("\n开始进行参数空间寻优...")
for v in vix_qs:
    for c in corr_ts:
        for z in oil_zs:
            avg_ret = multi_event_backtest(all_event_data, v, c, z)
            results.append([v, c, z, avg_ret])

res_df = pd.DataFrame(results, columns=['VIX_Q', 'Corr_T', 'Oil_Z', 'Avg_Return'])

# ==========================================
# 4. 可视化
# ==========================================
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')
sc = ax.scatter(res_df['VIX_Q'], res_df['Corr_T'], res_df['Oil_Z'], 
                c=res_df['Avg_Return'], cmap='RdYlGn', s=200, edgecolors='k')

ax.set_xlabel('VIX Quantile')
ax.set_ylabel('Corr Threshold')
ax.set_zlabel('Oil Sensitivity (Sigma)')
plt.title('3D Strategy Optimization (Oil-Driven)')
fig.colorbar(sc, label='Avg Return')
plt.show()

best_idx = res_df['Avg_Return'].idxmax()
print("\n" + "="*40)
print(f"最优参数组合：\n{res_df.iloc[best_idx]}")
print("="*40)

w.stop()