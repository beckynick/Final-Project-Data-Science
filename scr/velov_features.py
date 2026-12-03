"""Temporal count aggregation and feature engineering.

The methods and alternative hourly bins follow the supplied EDA notebook.
Every source table is generated from the preparation exports.
"""
from pathlib import Path
import json
import calendar
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
from .velov_data import file_sha256

def prepare_feature_inputs(prepared_dir, feature_dir, force=False):
    """Produce feature engineering compact count tables from the unchanged preparation exports.

    This is count aggregation, not a second cleaning step. preparation's original
    outputs are read only. The raw trip files are not needed for this part.
    """

    prepared_dir = Path(prepared_dir)
    feature_dir = Path(feature_dir)
    names = [f"{base}_{year}.csv" for year in [2019, 2020] for base in [
        "station_summary", "station_hourly_aggregate", "station_weekday_hourly",
        "station_monthly_hourly", "station_exposure", "station_daily"
    ]]
    receipt_path = feature_dir / "compact_inputs_receipt.json"
    preparation_receipt = prepared_dir / "preparation_receipt.json"
    if not preparation_receipt.is_file():
        raise FileNotFoundError("Run the documented preparation entry point before aggregating features.")
    fingerprint = {
        "preparation": file_sha256(preparation_receipt),
        "module": file_sha256(__file__),
    }
    if not force and receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text())
        outputs = receipt.get("outputs", {})
        if receipt.get("fingerprint") == fingerprint and set(outputs) == set(names):
            if all((feature_dir / name).is_file() and
                   file_sha256(feature_dir / name) == outputs[name] for name in names):
                print("Using verified compact count tables.")
                return
    feature_dir.mkdir(parents=True, exist_ok=True)
    for year in (2019, 2020):
        suffix = "" if year == 2019 else "_2020"
        station_summary = pd.read_csv(
            prepared_dir / f"station_summary{suffix}.csv",
            dtype={"station_id": "string"},
        )
        station_summary.to_csv(feature_dir / f"station_summary_{year}.csv", index=False)
        daily = pd.read_csv(
            prepared_dir / f"station_daily_counts{suffix}.csv",
            dtype={"station_id": "string"}, parse_dates=["date"],
        )
        daily.to_csv(feature_dir / f"station_daily_{year}.csv", index=False)
        valid_exposure = (
            daily["within_observed_span"].astype(bool)
            & daily["system_has_departure_records_on_date"].astype(bool)
        )
        exposure = (
            daily.loc[valid_exposure]
            .groupby(["station_id", "is_weekend"], observed=True)
            .size().unstack(fill_value=0)
            .rename(columns={0: "n_weekdays_within_span", 1: "n_weekends_within_span"})
            .reset_index()
        )
        exposure.to_csv(feature_dir / f"station_exposure_{year}.csv", index=False)

        aggregates, monthly, by_weekday_hour = [], [], []
        for chunk in pd.read_csv(
            prepared_dir / f"station_hourly_counts{suffix}.csv",
            usecols=["station_id", "datetime_hour", "departures", "arrivals",
                     "hour", "is_weekend"],
            dtype={"station_id": "string", "departures": "int32",
                   "arrivals": "int32", "hour": "int8", "is_weekend": "int8"},
            chunksize=200_000,
        ):
            # Dates are local clock times as supplied by preparation.
            dates = pd.to_datetime(chunk["datetime_hour"].str[:10], format="%Y-%m-%d")
            chunk["month"] = dates.dt.month.astype("int8")
            chunk["day_of_week"] = dates.dt.dayofweek.astype("int8")
            aggregates.append(chunk.groupby(["station_id", "is_weekend", "hour"], observed=True)[
                ["departures", "arrivals"]].sum())
            monthly.append(chunk.groupby(["station_id", "month", "is_weekend", "hour"], observed=True)[
                ["departures", "arrivals"]].sum())
            by_weekday_hour.append(chunk.groupby(["station_id", "day_of_week", "hour"], observed=True)[
                ["departures", "arrivals"]].sum())

        def combine(parts):
            if not parts:
                raise ValueError(f"preparation hourly table for {year} is empty.")
            return (pd.concat(parts)
                    .groupby(level=list(range(parts[0].index.nlevels)), observed=True)
                    .sum().reset_index())
        station_hourly = combine(aggregates)
        station_monthly = combine(monthly)
        station_weekday = combine(by_weekday_hour)
        station_hourly.to_csv(feature_dir / f"station_hourly_aggregate_{year}.csv", index=False)
        station_monthly.to_csv(feature_dir / f"station_monthly_hourly_{year}.csv", index=False)
        station_weekday.to_csv(feature_dir / f"station_weekday_hourly_{year}.csv", index=False)
        expected = int(station_summary["departures"].sum())
        assert expected == int(station_hourly["departures"].sum()) == int(daily["departures"].sum())
        assert int(station_summary["arrivals"].sum()) == int(station_hourly["arrivals"].sum())
        print(f"{year}: preparation totals reconciled; feature engineering tables prepared.")

    receipt = {"fingerprint": fingerprint, "outputs": {
        name: file_sha256(feature_dir / name) for name in names
    }}
    temporary = receipt_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(receipt, indent=2) + "\n")
    temporary.replace(receipt_path)


def load_feature_inputs(feature_dir):
    feature_dir = Path(feature_dir)
    source = {}
    for year in [2019, 2020]:
        tables = {}
        for key, base in [
            ("summary", "station_summary"), ("hourly", "station_hourly_aggregate"),
            ("by_weekday_hour", "station_weekday_hourly"),
            ("monthly_hour", "station_monthly_hourly"), ("exposure", "station_exposure"),
            ("daily", "station_daily")
        ]:
            kwargs = {"dtype": {"station_id": "string"}}
            if key == "daily":
                kwargs["parse_dates"] = ["date"]
            tables[key] = pd.read_csv(feature_dir / f"{base}_{year}.csv", **kwargs)
        for direction in ["departures", "arrivals"]:
            expected = int(tables["summary"][direction].sum())
            if expected != int(tables["hourly"][direction].sum()) or expected != int(tables["daily"][direction].sum()):
                raise ValueError(f"Annual {direction} counts do not reconcile for {year}.")
        source[year] = tables
    return source

def network_hourly_by_type(source, year):
    a=source[year]['hourly'].groupby(['is_weekend','hour'],as_index=False)[['departures','arrivals']].sum()
    dates=pd.date_range(f'{year}-01-01',f'{year}-12-31')
    days={0:int((dates.dayofweek<5).sum()),1:int((dates.dayofweek>=5).sum())}
    a['n_days']=a.is_weekend.map(days)
    a['mean_dep_per_day']=a.departures/a.n_days
    a['share_of_type']=a.departures/a.groupby('is_weekend').departures.transform('sum')
    return a
def make_full_profiles(year_source):
    s=year_source['summary'].set_index('station_id')
    good=s.index[s.recommended_for_temporal_profiles.astype(bool)]
    p=year_source['hourly'].pivot(index='station_id',columns=['is_weekend','hour'],values='departures')
    p=p.reindex(index=good,columns=pd.MultiIndex.from_product([[0,1],range(24)])).fillna(0)
    counts=p.to_numpy(dtype=float).reshape(-1,2,24)
    totals=counts.sum(axis=2)
    assert (totals>0).all()
    shares=(counts/totals[:,:,None]).reshape(-1,48)
    assert np.isfinite(shares).all()
    return good, shares, totals

def feature_names():
    return [f'{t}_h{h:02d}' for t in ['wd','we'] for h in range(24)]

def review_outlier_profiles(source, network, station_ids, profiles, feature_dir):
    # Review unusual profiles without silently excluding them.
    sm=source[2019]['summary'].set_index('station_id').loc[station_ids[2019]]
    night=profiles[2019][:,24:30].sum(axis=1)
    night_q1,night_q3=np.quantile(night,[.25,.75]);night_thr=night_q3+1.5*(night_q3-night_q1)
    vol=sm.departures.astype(float).to_numpy()
    v_q1,v_q3=np.quantile(vol,[.25,.75]);volume_thr=v_q3+1.5*(v_q3-v_q1)
    network_shares=np.concatenate([network[2019].query('is_weekend == @t').sort_values('hour').share_of_type.to_numpy() for t in (0,1)])
    shape_TV=np.abs(profiles[2019]-network_shares[None,:]).reshape(-1,2,24).sum(axis=2).mean(axis=1)/2
    shape_thr=np.quantile(shape_TV,.95)
    outlier_review=pd.DataFrame({'station_id':station_ids[2019], 'station_name':sm.reference_name.to_numpy(),
                                 'annual_departures':vol.astype(int), 'weekend_night_share':night,
                                 'shape_TV_from_network':shape_TV,
                                 'unusually_high_night_share':night>night_thr,
                                 'unusually_high_volume':vol>volume_thr,
                                 'unusual_profile_shape_top_5_percent':shape_TV>shape_thr,
                                 'low_volume_for_extra_review_under_2000':vol<2000})
    outlier_review.to_csv(feature_dir/'station_outlier_review_2019.csv',index=False)
    print('High weekend-night-share flags:',int((night>night_thr).sum()),'Threshold:',round(night_thr,3))
    print('High-volume flags:',int((vol>volume_thr).sum()))
    print('All flagged records retained for modeling review; The preparation inclusion recommendation defines the station set.')
    return outlier_review

def export_main_features(station_ids, profiles, feature_dir):
    # Save the main matrix: one station per row, ID + 48 numeric features.
    for y in (2019,2020):
        df=pd.DataFrame(profiles[y],columns=feature_names())
        df.insert(0,'station_id',station_ids[y].values)
        output='station_features.csv' if y==2019 else 'station_features_2020_supplement.csv'
        df.to_csv(feature_dir/output,index=False,float_format='%.10f')
        assert not df.isna().any().any()
        assert np.allclose(df.filter(regex='^wd_').sum(axis=1),1)
        assert np.allclose(df.filter(regex='^we_').sum(axis=1),1)
        print(y,'matrix exported:',output,df.shape)


def export_feature_metadata(source, station_ids, profiles, type_totals, feature_dir):
    for y in (2019,2020):
        sm=source[y]['summary'].set_index('station_id')
        ids=station_ids[y]
        ex=source[y]['exposure'].set_index('station_id').reindex(ids)
        out=sm.loc[ids,['reference_name','municipality','longitude','latitude','departures','arrivals','observed_span_days','observed_day_fraction']].copy()
        out['n_weekdays_within_span']=ex.n_weekdays_within_span
        out['n_weekends_within_span']=ex.n_weekends_within_span
        out['weekday_departures']=type_totals[y][:,0].astype(int)
        out['weekend_departures']=type_totals[y][:,1].astype(int)
        out['mean_weekday_departures_per_span_day']=type_totals[y][:,0]/ex.n_weekdays_within_span
        out['mean_weekend_departures_per_span_day']=type_totals[y][:,1]/ex.n_weekends_within_span
        out['net_arrivals']=out.arrivals-out.departures
        out['night_share_weekdays']=profiles[y][:,:6].sum(axis=1)
        out['night_share_weekends']=profiles[y][:,24:30].sum(axis=1)
        out.reset_index().to_csv(feature_dir/f'station_feature_metadata_{y}.csv',index=False)
    print('Intensity, coverage, directional indicators and station coordinates exported separately.')


def compare_normalization(profiles_2019):
    base=profiles_2019
    B=base.reshape(-1,2,24)
    std = B.std(axis=2, keepdims=True)
    z = np.divide(B - B.mean(axis=2, keepdims=True), std, out=np.zeros_like(B), where=std > 0).reshape(-1, 48)
    D_base=pdist(base)
    D_z=pdist(z)
    D0=squareform(D_base); Dz=squareform(D_z)
    np.fill_diagonal(D0,np.inf); np.fill_diagonal(Dz,np.inf)
    nb0=np.argsort(D0,axis=1)[:,:5]
    nbz=np.argsort(Dz,axis=1)[:,:5]
    print('Pairwise-distance Spearman correlation, L1 vs z-score:',round(spearmanr(D_base,D_z).statistic,4))
    print('Top-5 nearest-station overlap:',round(np.mean([len(set(a)&set(b))/5 for a,b in zip(nb0,nbz)]),4))
    print('Z-score values below zero:',round((z<0).mean()*100,1),'%')

SCHEMES={
 '48_full':[[h] for h in range(24)],
 '38_night_00_05':[list(range(6))]+[[h] for h in range(6,24)],
 '28_selected':[list(range(6))]+[[h] for h in range(6,10)]+[[10,11],[12,13],[14,15]]+[[h] for h in range(16,21)]+[[21,22,23]],
 '18_peak_plus_offpeak':[[h] for h in range(6,10)]+[[h] for h in range(16,20)]+[list(range(0,6))+list(range(10,16))+list(range(20,24))],
 '16_peak_only':[[h] for h in range(6,10)]+[[h] for h in range(16,20)]}
def grouped(a,bins):
    return np.column_stack([a[:,24*t+np.array(b)].sum(axis=1) for t in [0,1] for b in bins])

def reduced_names(bins):
    def band(b):
        if len(b)==1:return f'h{b[0]:02d}'
        if b==list(range(min(b),max(b)+1)):return f'h{b[0]:02d}_{b[-1]:02d}'
        return 'offpeak'
    return [t+'_'+band(b) for t in ['wd','we'] for b in bins]

def compare_hour_binning(profiles, station_ids, network, feature_dir):
    main=profiles[2019];n=len(main)
    D_base=pdist(main)
    Dbase=squareform(D_base);np.fill_diagonal(Dbase,np.inf)
    near_base=np.argsort(Dbase,axis=1)[:,:5]
    net=network[2019]
    prior=np.concatenate([net[net.is_weekend==t].sort_values('hour').departures.to_numpy() /
                            net[net.is_weekend==t].departures.sum() for t in [0,1]])
    rows=[]
    for name,bins in SCHEMES.items():
        A=grouped(main,bins)
        k=len(bins)
        if name=='16_peak_only':
            missing=float((1-A.reshape(n,2,k).sum(axis=2)).mean())
            A[:,:k] /= A[:,:k].sum(axis=1,keepdims=True)
            A[:,k:] /= A[:,k:].sum(axis=1,keepdims=True)
        else:missing=0
        dist=pdist(A); dm=squareform(dist);np.fill_diagonal(dm,np.inf)
        near=np.argsort(dm,axis=1)[:,:5]
        overlap=np.mean([len(set(a)&set(b))/5 for a,b in zip(near_base,near)])
        if name=='16_peak_only':mean_tv=p90_tv=np.nan
        else:
            reconstructed=np.zeros_like(main)
            for t in [0,1]:
                for i,b in enumerate(bins):
                    b=np.array(b)
                    weights=prior[t*24+b]/prior[t*24+b].sum()
                    reconstructed[:,t*24+b]=A[:,t*k+i,None]*weights[None,:]
            tv=(abs(main-reconstructed).reshape(-1,2,24).sum(axis=2)/2).mean(axis=1)
            mean_tv,p90_tv=tv.mean(),np.quantile(tv,.9)
        rows.append({'scheme':name,'features':len(bins)*2,'pairwise_spearman_vs_48':spearmanr(D_base,dist).statistic,
            'top5_overlap':overlap,'mean_TV_loss':mean_tv,'p90_TV_loss':p90_tv,'mean_full_day_share_discarded':missing})
        if name!='48_full':
            frame=pd.DataFrame(A,columns=reduced_names(bins),index=station_ids[2019])
            frame.index.name='station_id'
            frame.to_csv(feature_dir/f'station_features_{name}.csv',float_format='%.10f')
    comparison=pd.DataFrame(rows)
    comparison.to_csv(feature_dir/'binning_comparison_2019.csv',index=False,float_format='%.6f')
    return comparison

def validate_feature_exports(feature_dir, expected_stations):
    # Final validation and handoff checks.
    final=pd.read_csv(feature_dir/'station_features.csv',dtype={'station_id':'string'})
    red=pd.read_csv(feature_dir/'station_features_38_night_00_05.csv',dtype={'station_id':'string'})
    assert final.shape==(expected_stations,49) and red.shape==(expected_stations,39)
    assert final.station_id.is_unique and red.station_id.is_unique
    assert final.station_id.equals(red.station_id)
    assert (final.iloc[:,1:].apply(pd.to_numeric)>=0).all().all()
    assert np.isfinite(final.iloc[:,1:].to_numpy(dtype=float)).all()
    assert np.allclose(final.filter(regex='^wd_').sum(axis=1),1)
    assert np.allclose(final.filter(regex='^we_').sum(axis=1),1)
    print(f'PASS: 2019 matrix complete ({expected_stations} stations × 48 features), no missing/non-finite values.')
    print('PASS: 38-feature sensitivity matrix aligned on identical station IDs.')
    print('PASS: weekday and weekend hourly shares each sum to 1.')
    print('IMPORTANT: no K-Means or silhouette score is computed here.')

