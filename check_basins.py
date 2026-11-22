import glob, pandas as pd
D = "camels_data_link/CAMELS-DE-1h/CAMELS-DE-1h/timeseries"
for b in ["DE110250","DE111100","DE112090","DE112510","DE112550","DE110000"]:
    f = glob.glob(f"{D}/*{b}*")
    if not f:
        print(b, "-> no time-series file"); continue
    df = pd.read_csv(f[0], index_col=0, parse_dates=True)
    cols = [c for c in df.columns if "discharge" in c or "precipitation" in c][:4]
    print(b, f"{df.index.min():%Y-%m-%d} to {df.index.max():%Y-%m-%d}")
    for c in cols:
        s = df[c]
        print(f"   {c}: {s.notna().mean()*100:.0f}% present, train 2004-19 {s['2004':'2019'].notna().mean()*100:.0f}%, test 2020-24 {s['2020':'2024'].notna().mean()*100:.0f}%")
