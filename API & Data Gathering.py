import platform
my_system = platform.uname()
print(f'My PC node: {my_system.node.lower()}')
import pandas_datareader as web
import nasdaqdatalink
import wrds as wrds
import pandas as pd
import numpy as np
import datetime
from pathlib import Path
import joblib
import time 
from statsmodels.regression.rolling import RollingOLS
from joblib import Parallel, delayed
from multiprocessing import Pool, cpu_count
import statsmodels.api as sm
from scipy.stats.mstats import winsorize
import matplotlib.pyplot as plt
from pathlib import Path

if cpu_count() > 30:
    CPUUsed = 15
else:
    CPUUsed = cpu_count() - 2

DATA_FROM_LIMIT = datetime.datetime(2014,1,1)
# we can specify some options depending on your computer
class Options:
    if my_system.node.lower()=='mac': # GREGS MACHINE - do not change please
        path = Path(r"C:\Users\imans\OneDrive\Desktop\Frankfurt\Quantitative Trading & Analysis with Python\Assignment 1")
        wrds_name = 'imansoukhakian1'
        nasdaqlink_key ="BVXBSJ_6Z7Vn3Gk3S2Hv"
    elif (my_system.node.lower() == "desktop-239s5ua"):
        path = Path(r"C:\Users\imans\OneDrive\Desktop\Frankfurt\Quantitative Trading & Analysis with Python\Assignment 1")
        wrds_name = 'imansoukhakian1'
        nasdaqlink_key ="BVXBSJ_6Z7Vn3Gk3S2Hv"
        pass
#print('Data Path: ',Options.path)
class FileNames:
    fn_csv_factors   = Options.path / 'ff_fact.csv'
    fn_excel_factors = Options.path / 'ff_fact.xls'

    fn_crsp     = Options.path / 'crsp.parquet'
    fn_stock_features_labels = Options.path / 'stock_features.parquet'
    fn_option_features = Options.path / 'option_features.parquet'
    fn_ff_factors    = Options.path / 'ff_factors.parquet'
    fn_sp500comp     = Options.path / 'SP500_Index_Constitutes2024.csv'
    fn_id_link = Options.path / 'crsp_secid_link.csv'
    fn_universe = Options.path / 'permno_selection.csv'
FileNames.fn_sp500comp
sp500_comp =pd.read_csv(FileNames.fn_sp500comp)
sp500_comp
dp = wrds.Connection(wrds_username=Options.wrds_name)
sets = web.famafrench.get_available_datasets()
startdt = datetime.datetime(2010,1,1)
d1 = web.DataReader('F-F_Research_Data_Factors_daily','famafrench',start=startdt)
d2 = web.DataReader('F-F_Momentum_Factor_daily','famafrench',start=startdt)
d3 = web.DataReader('F-F_Research_Data_5_Factors_2x3_daily','famafrench',start=startdt)
ff = d1[0]/100
ff = ff.join(d2[0]/100, how = 'left')
ff5 = d3[0]/100
ff = ff.join(ff5.loc[:,['RMW','CMA']], how = 'left')
ff.columns = [z.lower().strip() for z in ff.columns]
ff.rename(columns = {'mkt-rf':'mktrf'}, inplace = True)
ff = ff.loc[:,['mktrf', 'smb', 'hml', 'mom', 'rmw', 'cma','rf']]
ff.head()
ff.to_parquet(FileNames.fn_ff_factors)
ff = pd.read_parquet(FileNames.fn_ff_factors)
ff.head()

#Descriptive Analysis
mn = ff.mean(axis=0)*252*100
vol= ff.std()*np.sqrt(252)*100
sr = mn/vol
sr

mn = ff.rolling(window = 252).mean()*252
vol = ff.rolling(window = 252).std()*np.sqrt(252)
sr = mn/vol
sr[['mktrf','smb','hml']].plot()
sr[['mktrf','smb','hml']].corr()
# save the NASDAQ Link API Key:
nasdaqdatalink.ApiConfig.api_key = Options.nasdaqlink_key
nasdaqdatalink.save_key(nasdaqdatalink.ApiConfig.api_key)
nasdaqdatalink.read_key()
#print(nasdaqdatalink.ApiConfig.api_key)
nasdaqdatalink.get_table('QDL/BCHAIN', date='2016-07-17', code='TVTVR')

comp = pd.read_csv(FileNames.fn_sp500comp)
comp['start']  = pd.to_datetime(comp['start'],errors="coerce")
comp['ending'] = pd.to_datetime(comp['ending'],errors="coerce")
comp
comp = comp.loc[comp.ending>DATA_FROM_LIMIT,:] 

#print(comp.head(),'\n')
np.unique(comp.permno).shape
universe = list(pd.read_csv(FileNames.fn_universe).permno)

#print(universe,'\n')

crsp_secid_link = pd.read_csv(FileNames.fn_id_link)
crsp_secid_link.columns = [z.lower().strip() for z in crsp_secid_link.columns]
crsp_secid_link['sdate'] = pd.to_datetime(crsp_secid_link['sdate'],errors="coerce")
crsp_secid_link['edate'] = pd.to_datetime(crsp_secid_link['edate'],errors="coerce")
crsp_secid_link = crsp_secid_link[crsp_secid_link['edate']>DATA_FROM_LIMIT]
#print(crsp_secid_link)
len(tuple(universe))
db = wrds.Connection(wrds_username=Options.wrds_name)
sql_wrds = """select distinct date, permno, cusip, ret, abs(prc) as prc, shrout/1000 as shrout, abs(prc)*shrout/1000 as mktcap from crsp.dsf where permno in %(PERMNO)s and EXTRACT(YEAR FROM date) >= %(YR)s"""
prm = {'PERMNO':tuple(universe), 'YR':2014}
data = db.raw_sql(sql_wrds, params = prm)

data['date'] = pd.to_datetime(data['date'],errors="coerce")
data.head()
cols2use = ['permno','date','prc','ret','mktcap']
data0 = data[cols2use].copy()
data[['ret', 'prc', 'shrout', 'mktcap']].describe()
cols2use = ['permno','date','ret','mktcap']
data0 = data[cols2use].copy()
data0.sort_values(by = ['permno','date'], inplace = True)

# let us compute 1-day return by groups
data0['fret1d'] = data0.groupby(by=['permno'])['ret'].shift(-1)

# let us compute 5-day forward return
fn_5dret = lambda x: np.exp(x.rolling(window=5, min_periods=3).sum())-1
data0['lret'] = np.log(1+data0['ret'])
data0['fret5d'] = data0.\
                    groupby(by=['permno'], group_keys=False)['lret'].\
                    apply(fn_5dret).shift(-5)


fn_mom12m = lambda x: np.exp(x.rolling(window=252, min_periods=63).sum())-1
fn_mom6m = lambda x: np.exp(x.rolling(window=126, min_periods=31).sum())-1
fn_rev = lambda x: np.exp(x.rolling(window=21, min_periods=15).sum())-1

data0['mom12m'] = data0.\
                    groupby(by=['permno'], group_keys=False)['lret'].\
                    apply(fn_mom12m).shift(22) 

data0['mom6m'] = data0.\
                    groupby(by=['permno'], group_keys=False)['lret'].\
                    apply(fn_mom6m).shift(22) 

data0['rev'] = data0.\
                    groupby(by=['permno'], group_keys=False)['lret'].\
                    apply(fn_rev) 

cols2use = ['permno','date','ret']
data1 = data0[cols2use].copy().set_index(['date','permno']).sort_index()

df_ret = data1['ret'].unstack()

#print(df_ret)
##load factors and merge them with the data file: 
ff = pd.read_parquet(FileNames.fn_ff_factors)
df_ret = df_ret.loc[df_ret.index.intersection(ff.index)]

df_ret = df_ret.subtract(ff.loc[df_ret.index, 'rf'], axis=0)
df_ret = df_ret.reset_index()  
df_ret = df_ret.rename(columns={df_ret.columns[0]: 'date'})

# merge to include factors 
ff = ff[['rf','mktrf','smb','hml','mom','rmw','cma']].reset_index()
ff = ff.rename(columns={ff.columns[0]: 'date'})  # in case it's not named 'date'

# Merge
df_ret = df_ret.merge(ff[['date','mktrf','smb','hml','mom','rmw','cma']], on='date', how='left')

# Regression
factors = ['mktrf','smb','hml','mom']
permno = universe[0]
temp = df_ret[['date', permno] + factors].copy()
temp = temp.rename(columns = {permno:'ret'})
for c in ['ret'] + factors:
    temp[c] = pd.to_numeric(temp[c], errors='coerce')
temp = temp.dropna(subset=['ret'] + factors).set_index('date')
formula = 'ret~1+mktrf+smb+hml+mom'
window = 252
min_n = 126
Y = temp['ret']
X = temp[factors]
X = sm.add_constant(X)
rres = RollingOLS(endog=Y, exog=X, window=window, min_nobs=min_n, missing='drop').fit()

#print(rres.params.iloc[:,1:])
#print((rres.mse_resid*252)**0.5)

# let us write the function that accepts some parameters for flexible factor models 
def get_beta_bypermno(df, permno=None, window=252, min_n=int(252/2), factor_model='ff4'):

    if (permno is not None) and (permno in df.columns): 
        df = df.rename(columns={permno: 'ret'})
    else:
        print(f'permno {permno} not in the data')
    if factor_model == 'capm':
        formula = f'ret ~ 1 +  mktrf'
    elif factor_model == 'ff3':
        formula = f'ret ~ 1 +  mktrf + smb + hml'
    elif factor_model == 'ff4':
        formula = f'ret ~ 1 +  mktrf + smb + hml + mom'
    elif factor_model == 'ff5':
        formula = f'ret ~ 1 +  mktrf + smb + hml + rmw + cma'
    else:
        formula = f'ret ~ 1'
        pass

    try:
        rres = RollingOLS.from_formula(formula, 
                                       data=df, 
                                       window=window, 
                                       min_nobs=min_n,
                                       missing='drop').fit(params_only=False)
        temp_beta = rres.params.iloc[:,1:]
        temp_beta.columns = [f'beta_{z}' for z in temp_beta.columns]
        temp_beta = rres.params.iloc[:,1:]
        temp_beta.columns = [f'beta_{z}' for z in temp_beta.columns]
        temp_beta = temp_beta.join((rres.mse_resid.to_frame(f'idvar_{factor_model}')*252))
        temp_beta['permno'] = permno
        temp_beta = temp_beta.dropna(axis=1, how ='all')
        return temp_beta.reset_index()
    except:
        pass
permno = universe[0]
# run for one permno 
res0 = get_beta_bypermno(df_ret[[permno,*factors]], permno = permno)
#print(res0)

# run for a number of stocks 
res = [get_beta_bypermno(df_ret[[p] + factors], permno=p) for p in universe]
res = [x for x in res if x is not None]
temp = pd.concat(res, ignore_index=True)
#print(data0)
#print(df_ret.tail())
#print(rres.params.iloc[:,1:])
#print((rres.mse_resid*252)**0.5)
#print(temp)

## Option Part
'''DEFINE FUNCTIONS TO LOAD THE DATA'''   
def load_ff_crsp():
    crsp = pd.read_parquet(FileNames.fn_crsp)
    ff = pd.read_parquet(FileNames.fn_ff_factors)
    return crsp, ff   
def load_features():
    features_crsp = pd.read_parquet(FileNames.fn_stock_features_labels)
    return features_crsp 
crsp, ff = load_ff_crsp()
features_crsp = load_features()
features_crsp.head()
db = wrds.Connection(wrds_username=Options.wrds_name)
comp = pd.read_csv(FileNames.fn_sp500comp)
comp['start']  = pd.to_datetime(comp['start'])
comp['ending'] = pd.to_datetime(comp['ending'])
comp = comp.loc[comp.ending>DATA_FROM_LIMIT,:] 
print(comp.head(),'\n')
np.unique(comp.permno).shape

universe = list(pd.read_csv(FileNames.fn_universe)['permno'])

print(universe,'\n')

crsp_secid_link = pd.read_csv(FileNames.fn_id_link)
crsp_secid_link.columns = [z.lower().strip() for z in crsp_secid_link.columns]
crsp_secid_link['sdate'] = pd.to_datetime(crsp_secid_link['sdate'])
crsp_secid_link['edate'] = pd.to_datetime(crsp_secid_link['edate'])
crsp_secid_link = crsp_secid_link.loc[crsp_secid_link['edate']>DATA_FROM_LIMIT,:]
print(crsp_secid_link)
goods = crsp_secid_link['permno'].isin(universe)
secids = crsp_secid_link.loc[goods,'secid'].unique()
def merge_comp_with_secid(comp_df, link_df):
    """
    Merge SPX composition with secid link based on overlapping date ranges.
    
    Parameters
    ----------
    comp_df : DataFrame
        SPX composition with columns: permno, start, ending
    link_df : DataFrame
        Link table with columns: permno, secid, sdate, edate, score

    Returns
    -------
    comp_with_secid : DataFrame
        Columns:
        - permno, start, ending             (from comp_df)
        - secid                             (chosen best link)
        - sdate, edate                      (link validity from link_df)
        - overlap_start, overlap_end        (intersection of [start, ending] and [sdate, edate])
    """
    merged_rows = []

    for _, comp_row in comp_df.iterrows():
        permno = comp_row['permno']
        comp_start = comp_row['start']
        comp_end = comp_row['ending']

        # candidate links with overlapping validity window
        link_matches = link_df[
            (link_df['permno'] == permno) &
            (link_df['sdate'] <= comp_end) &
            (link_df['edate'] >= comp_start)
        ].copy()

        if len(link_matches) > 0:
            # compute overlap interval with SPX membership
            link_matches['overlap_start'] = link_matches['sdate'].apply(
                lambda x: max(comp_start, x)
            )
            link_matches['overlap_end'] = link_matches['edate'].apply(
                lambda x: min(comp_end, x)
            )
            link_matches['overlap_days'] = (
                link_matches['overlap_end'] - link_matches['overlap_start']
            ).dt.days

            # choose best: lowest score, then longest overlap
            link_matches = link_matches.sort_values(
                ['score', 'overlap_days'],
                ascending=[True, False]
            )
            best_match = link_matches.iloc[0]

            merged_row = comp_row.copy()
            merged_row['secid'] = best_match['secid']
            merged_row['sdate'] = best_match['sdate']
            merged_row['edate'] = best_match['edate']
            merged_row['overlap_start'] = best_match['overlap_start']
            merged_row['overlap_end'] = best_match['overlap_end']
            merged_rows.append(merged_row)
        else:
            merged_row = comp_row.copy()
            merged_row['secid'] = np.nan
            merged_row['sdate'] = pd.NaT
            merged_row['edate'] = pd.NaT
            merged_row['overlap_start'] = pd.NaT
            merged_row['overlap_end'] = pd.NaT
            merged_rows.append(merged_row)

    comp_with_secid = pd.DataFrame(merged_rows)
    return comp_with_secid
comp_with_secid = merge_comp_with_secid(comp, crsp_secid_link)

# Display results
print("SPX composition with secid:")
print(comp_with_secid.head(20))
print(f"\nTotal rows: {len(comp_with_secid)}")
print(f"Rows with secid: {comp_with_secid['secid'].notna().sum()}")
print(f"Rows without secid: {comp_with_secid['secid'].isna().sum()}")
sel = comp_with_secid['permno'].isin(universe)
print(comp_with_secid[sel].sort_values(by = 'permno'))
secids = tuple(comp_with_secid.loc[sel,'secid'].drop_duplicates().astype(str))
print('secids:',len(secids))
print('permnos:',len(universe))
db = wrds.Connection(wrds_username=Options.wrds_name)
sql = '''
select date, secid, AVG(impl_volatility) as iv 
from optionm.vsurfd%(year)s
where secid in %(secids)s and days = 30 and abs(delta)<=50 
group by date, secid
'''

params = {}
params['year']   = 2015
params['secids'] = tuple(secids[:])
data = db.raw_sql(sql,params = params)

# convert the date to the date format --
data.loc[:,'date'] = pd.to_datetime(data.loc[:,'date'])
UNIVERSE_SECID = f'AND secid in {secids[:]}'
YR = 2020
# a more complex example that we use to compute ATM IV and some skewness proxies
sql_wrds = f'''
            select a.date, a.secid,
            a.iv_atm as iv_atm,
            b.iv_otmput-a.iv_atm as put_skew,
            (b.iv_otmput-a.iv_atm)/a.iv_atm as put_skew_rel,
            c.iv_otmcall-a.iv_atm as call_skew,
            c.iv_otmcall-b.iv_otmput as skew from

            (select date, secid, AVG(impl_volatility) as iv_atm
            from optionm.vsurfd{YR}
            where days = 30 and abs(delta)=50
            {UNIVERSE_SECID}
            group by date, secid) as a,

            (select date, secid, AVG(impl_volatility) as iv_otmput
            from optionm.vsurfd{YR}
            where days = 30 and delta >=-20 and delta<=-10 
            {UNIVERSE_SECID}
            group by date, secid) as b,
            
            (select date, secid, AVG(impl_volatility) as iv_otmcall
            from optionm.vsurfd{YR}
            where days = 30 and delta >=10 and delta <=20
            {UNIVERSE_SECID}
            group by date, secid) as c

            where a.date= b.date and a.secid = b.secid
            and a.date = c.date and a.secid = c.secid
            '''
data_om = db.raw_sql(sql_wrds)
data_om.set_index(['secid','date'], inplace=True)
data_om.sort_index(inplace=True)
data_om.corr()
comp = pd.read_csv(FileNames.fn_sp500comp)
comp['start']  = pd.to_datetime(comp['start'])
comp['ending'] = pd.to_datetime(comp['ending'])
comp = comp.loc[comp.ending>DATA_FROM_LIMIT,:] 

universe_permno = tuple(pd.read_csv(FileNames.fn_universe)['permno'])

crsp_secid_link = pd.read_csv(FileNames.fn_id_link)
crsp_secid_link.columns = [z.lower().strip() for z in crsp_secid_link.columns]
crsp_secid_link['sdate'] = pd.to_datetime(crsp_secid_link['sdate'])
crsp_secid_link['edate'] = pd.to_datetime(crsp_secid_link['edate'])
crsp_secid_link = crsp_secid_link.loc[crsp_secid_link['edate']>DATA_FROM_LIMIT,:]

comp_with_secid = merge_comp_with_secid(comp, crsp_secid_link)

goods = comp_with_secid.permno.isin(universe_permno)
universe_secid = tuple(comp_with_secid.loc[goods,'secid'].dropna().drop_duplicates())

UNIVERSE_PERMNO = f'AND a.permno in {universe_permno}'
UNIVERSE_SECID = f'AND secid in {universe_secid}'
db = wrds.Connection(wrds_username=Options.wrds_name)
UNIVERSE_SECID = f'AND secid in {universe_secid[:]}'
YR = 2020
# a more complex example that we use to compute ATM IV and some skewness proxies
sql_wrds = f'''
            select a.date, a.secid,
            a.iv_atm as iv_atm,
            b.iv_otmput-a.iv_atm as put_skew,
            c.iv_otmcall-a.iv_atm as call_skew,
            c.iv_otmcall-b.iv_otmput as skew from

            (select date, secid, AVG(impl_volatility) as iv_atm
            from optionm.vsurfd{YR}
            where days = 30 and abs(delta)=50
            {UNIVERSE_SECID}
            group by date, secid) as a,

            (select date, secid, AVG(impl_volatility) as iv_otmput
            from optionm.vsurfd{YR}
            where days = 30 and delta >=-20 and delta<=-10 
            {UNIVERSE_SECID}
            group by date, secid) as b,
            
            (select date, secid, AVG(impl_volatility) as iv_otmcall
            from optionm.vsurfd{YR}
            where days = 30 and delta >=10 and delta <=20
            {UNIVERSE_SECID}
            group by date, secid) as c

            where a.date= b.date and a.secid = b.secid
            and a.date = c.date and a.secid = c.secid
            '''
data_om = db.raw_sql(sql_wrds)
data_om = data_om.merge(
    comp_with_secid[['permno', 'secid', 'overlap_start', 'overlap_end']],
    how='left',
    on='secid')
data_om['date'] = pd.to_datetime(data_om['date'], errors='coerce')
data_om['overlap_start'] = pd.to_datetime(data_om['overlap_start'], errors='coerce')
data_om['overlap_end'] = pd.to_datetime(data_om['overlap_end'], errors='coerce')

# keep only rows where the option data date lies within the valid link interval
data_om = data_om[(data_om['date'] >= data_om['overlap_start'])&(data_om['date'] <= data_om['overlap_end'])].copy()

def prepare_save_om(load_om_data = True, 
                    om_from = 2014, 
                    om_to = 2024,
                    restrict_universe = True): # the universe is restricted to the SPX composition    

    UNIVERSE_PERMNO = ''
    UNIVERSE_SECID = ''
    comp = pd.read_csv(FileNames.fn_sp500comp)
    comp['start']  = pd.to_datetime(comp['start'])
    comp['ending'] = pd.to_datetime(comp['ending'])
    comp = comp.loc[comp.ending>DATA_FROM_LIMIT,:] 
    crsp_secid_link = pd.read_csv(FileNames.fn_id_link)
    crsp_secid_link.columns = [z.lower().strip() for z in crsp_secid_link.columns]
    crsp_secid_link['sdate'] = pd.to_datetime(crsp_secid_link['sdate'])
    crsp_secid_link['edate'] = pd.to_datetime(crsp_secid_link['edate'])
    crsp_secid_link = crsp_secid_link.loc[crsp_secid_link['edate']>DATA_FROM_LIMIT,:]
    if restrict_universe:
        comp_with_secid = merge_comp_with_secid(comp, crsp_secid_link)
        universe_secid = tuple(comp_with_secid.loc[:,'secid'].dropna().drop_duplicates())
        UNIVERSE_PERMNO = f'AND a.permno in {universe_permno}'
        UNIVERSE_SECID = f'AND secid in {universe_secid}'
    else:
        UNIVERSE_PERMNO = f''
        UNIVERSE_SECID = f''
    if load_om_data:
        
        db = wrds.Connection(wrds_username=Options.wrds_name)
        
        start = time.time()
        
        data_om = pd.DataFrame()
        for YR in range(om_from, om_to+1):
        
            sql_wrds = f'''
            select a.date, a.secid,
            a.iv_atm as iv_atm,
            b.iv_otmput - a.iv_atm as put_skew,
            c.iv_otmcall - a.iv_atm as call_skew,
            (b.iv_otmput - a.iv_atm)/a.iv_atm as put_skew_rel,
            (c.iv_otmcall - a.iv_atm)/a.iv_atm as call_skew_rel,
            (b.iv_otmput + c.iv_otmcall)/2 as aiv
    from
            (select date, secid, AVG(impl_volatility) as iv_atm
            from optionm.vsurfd{YR}
            where days = 30 and abs(delta)=50
            {UNIVERSE_SECID}
            group by date, secid) as a,

            (select date, secid, AVG(impl_volatility) as iv_otmput
            from optionm.vsurfd{YR}
            where days = 30 and delta >=-20 and delta<=-10 
            {UNIVERSE_SECID}
            group by date, secid) as b,
            
            (select date, secid, AVG(impl_volatility) as iv_otmcall
            from optionm.vsurfd{YR}
            where days = 30 and delta >=10 and delta <=20
            {UNIVERSE_SECID}
            group by date, secid) as c

            where a.date= b.date and a.secid = b.secid
            and a.date = c.date and a.secid = c.secid
            '''
            try:
                data_om = pd.concat([data_om, db.raw_sql(sql_wrds)], axis = 0)
                print(f'finished downloading OM {YR} in {(time.time()-start)/60:.2f} minutes')
                pass
            except: 
                pass
            
        db.close()
        data_om['date'] = pd.to_datetime(data_om['date'])
        
        # merge with PERMNO using secid AND enforce link validity via overlap_start/overlap_end
        data_om = data_om.merge(
            comp_with_secid[['permno', 'secid', 'overlap_start', 'overlap_end']],
            how='left',
            on='secid')

        # keep only observations where the option date lies within the valid link interval
        # data_om = data_om[
        #     (data_om['date'] >= data_om['overlap_start']) &
        #     (data_om['date'] <= data_om['overlap_end'])
        # ].copy()

        # drop helper columns if not needed in final features
        data_om = data_om.drop(columns=['overlap_start', 'overlap_end'])

        # keep only rows with a valid permno and set index
        data_om = data_om.dropna(subset=['permno'])
        data_om = data_om.set_index(['permno', 'date']).sort_index()
        data_om = data_om[~data_om.index.duplicated()]
        data_om.to_parquet(FileNames.fn_option_features)
        print(f'Saved OM data')

    return 0
prepare_save_om(load_om_data = True, 
                    om_from = 2014, 
                    om_to = 2024,
                    restrict_universe = True)
def load_features(crsp = True,
                 om = True, 
                  merge = True, 
                  cols_to_drop = ['overlap_start','overlap_end', 'secid']):
    features_crsp, features_om = pd.DataFrame(), pd.DataFrame()
    if crsp: 
        features_crsp = pd.read_parquet(FileNames.fn_stock_features_labels)
        features_crsp = features_crsp.sort_index()
        pass
    if om:
        features_om = pd.read_parquet(FileNames.fn_option_features)
        features_om = features_om.sort_index()
    if merge:
        res = pd.concat([features_crsp, features_om], axis = 1).sort_index()
        cols_to_drop = [z for z in cols_to_drop if z in res.columns]
        res = res.drop(columns = cols_to_drop)
    else:
        res = (features_crsp, features_om)
    return res
    feat = load_features(merge=True)
feat = load_features(merge=True)
feat = feat.dropna(subset = ['ret'])
feat_raw=feat.copy()
feat_raw.to_parquet(Options.path / "feat_unwinsorized_snapshot.parquet")
# by observing some weird characteristic values you might want to winsorize them
vars2wins = ['iv']
for z in vars2wins:
    goods = data[z].notna()
    data.loc[goods, z] = winsorize(data.loc[goods, z].to_numpy(dtype="float64"),limits=0.01).data
data.describe()
def winsorize_all(data, threshhold):
    '''
    Function winsorizing all columns in a data frame
    '''
    vars2wins = data.columns
    for z in vars2wins:
        goods = data[z].notna()
        if goods.sum() != 0:
            data.loc[goods, z] = winsorize(
                data.loc[goods, z].to_numpy(dtype="float64"),limits=threshhold).data
    return data
cols_winso = list(feat.columns)
tmp = (feat.groupby(pd.Grouper(level='date', freq='Y'))[cols_winso].apply(winsorize_all, threshhold=0.01))
tmp = tmp.reset_index(level=0, drop=True)
feat[cols_winso] = tmp
print(feat)

feat.describe(percentiles=[0.01,0.99]).round(3)

print(feat.describe())

# SAVE TO EXCEL

num = feat.select_dtypes(include=[np.number]).copy()

drop_cols = [c for c in ['permno', 'secid', 'cusip'] if c in num.columns]
num = num.drop(columns=drop_cols, errors='ignore')

desc_overall = num.describe(percentiles=[0.25, 0.50, 0.75]).T

desc_overall = desc_overall.rename(columns={
    'count': 'n',
    'mean': 'mean',
    'std': 'std',
    'min': 'min',
    '25%': 'p25',
    '50%': 'p50',
    '75%': 'p75',
    'max': 'max'})

out_path = Options.path / "descriptive_stats.xlsx"
with pd.ExcelWriter(out_path, engine="openpyxl") as writer: desc_overall.to_excel(writer, sheet_name="overall")

print("Saved:", out_path)

# ==============================
# EW/VW daily means + plots
# ==============================

# 1) Choose weight column (must exist in feat). Usually 'mktcap' from CRSP.
WEIGHT_COL = 'mktcap'   # change if your column name is different

# sanity
if WEIGHT_COL not in feat.columns:
    raise ValueError(f"'{WEIGHT_COL}' not found in feat columns. Available: {feat.columns.tolist()}")

# 2) Identify columns to plot
beta_cols = [c for c in feat.columns if c.startswith('beta_')]
opt_cols  = [c for c in ['put_skew', 'call_skew', 'aiv'] if c in feat.columns]

plot_cols = opt_cols + beta_cols
if len(plot_cols) == 0:
    raise ValueError("No plot columns found (need put_skew/call_skew/aiv and/or beta_* columns).")

print("Will plot columns:", plot_cols)

# 3) Helper: value-weighted mean ignoring missing values
def vw_mean(x: pd.DataFrame, w: pd.Series) -> pd.Series:
    """
    x: DataFrame of columns to aggregate for one date
    w: weights Series aligned to x.index (permnos for that date)
    returns Series of VW means for each column in x
    """
    # only keep rows where weight is valid
    w = w.astype(float)
    w_valid = w.notna() & (w > 0)
    if w_valid.sum() == 0:
        return pd.Series({col: np.nan for col in x.columns})

    out = {}
    for col in x.columns:
        xi = x[col]
        valid = w_valid & xi.notna()
        if valid.sum() == 0:
            out[col] = np.nan
        else:
            out[col] = np.average(xi[valid].astype(float), weights=w[valid])
    return pd.Series(out)

# 4) Compute daily EW and VW
# Ensure date level exists
if not isinstance(feat.index, pd.MultiIndex) or 'date' not in feat.index.names:
    raise ValueError("feat must be MultiIndex with level name 'date' (e.g., index=['permno','date']).")

# Equal-weighted mean by date
ew = feat[plot_cols].groupby(level='date').mean()

# Value-weighted mean by date
vw_list = []
for dt, g in feat[[WEIGHT_COL] + plot_cols].groupby(level='date'):
    x = g[plot_cols]
    w = g[WEIGHT_COL]
    s = vw_mean(x, w)
    s.name = dt
    vw_list.append(s)

vw = pd.DataFrame(vw_list)
vw.index = pd.to_datetime(vw.index)
vw = vw.sort_index()

# align
ew.index = pd.to_datetime(ew.index)
ew = ew.sort_index()
common_dates = ew.index.intersection(vw.index)
ew = ew.loc[common_dates]
vw = vw.loc[common_dates]

# 5) Plot each column as separate chart (EW vs VW)
for col in plot_cols:
    dfp = pd.DataFrame({
        'EW': ew[col],
        'VW': vw[col]
    }).dropna(how='all')

    plt.figure(figsize=(12, 4))
    plt.plot(dfp.index, dfp['EW'], label='Equal-weighted')
    plt.plot(dfp.index, dfp['VW'], label='Value-weighted')
    plt.title(f"Daily {col}: EW vs VW")
    plt.xlabel("Date")
    plt.ylabel(col)
    plt.legend()
    plt.tight_layout()
    plt.show()
