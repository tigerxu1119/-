from WindPy import w
w.start()
# 分开测试每一个代码，看看哪一个返回 error 或空
for c in ["GC.CMX", "USDX.FX", "VIX.GI", "CL.NYM"]:
    res = w.wsd(c, "close", "2024-01-01", "2024-01-10")
    if res.ErrorCode != 0:
        print(f"❌ 代码 {c} 接口报错: {res.ErrorCode}")
    elif res.Data[0][0] is None:
        print(f"⚠️ 代码 {c} 权限缺失（终端能看但API取不到）")
    else:
        print(f"✅ 代码 {c} 正常取数: {res.Data[0][0]}")
w.stop()