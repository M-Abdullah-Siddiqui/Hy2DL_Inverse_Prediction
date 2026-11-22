import glob, pandas as pd
D = "camels_data_link/CAMELS-DE-1h/CAMELS-DE-1h/timeseries"
groups = {"no NSE in all discharge runs": ["DE110220","DE110230","DE111250","DE112000"],
          "no NSE only in MF runs": ["DE110010","DE110390","DE110400","DE111770","DE112130"]}
for g, bs in groups.items():
    print("==", g)
    for b in bs:
        df = pd.read_csv(glob.glob(f"{D}/*{b}*")[0], index_col=0, parse_dates=True)
        q = df["discharge_spec_obs"]
        print(f"{b}: Q train {q['2004':'2019'].notna().mean()*100:.0f}%, 2019 {q['2019'].notna().mean()*100:.0f}%, test {q['2020':'2024'].notna().mean()*100:.0f}%, longest test gap {q['2020':'2024'].isna().astype(int).groupby(q['2020':'2024'].notna().cumsum()).sum().max()} h")
