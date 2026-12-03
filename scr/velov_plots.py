"""Figures retained from the supplied exploratory notebook."""
from pathlib import Path
import calendar
import gc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from .velov_quality import DATE_FORMAT

NAVY, ORANGE, GREEN = "#173D82", "#E58C36", "#228B70"


def set_plot_style():
    sns.set_theme(style="whitegrid", font_scale=1.05)


def plot_q1_departures(df):
    departure_column = "Date sortie CNIL (sans secondes)"
    df[departure_column] = pd.to_datetime(df[departure_column], format=DATE_FORMAT)
    df["hour_of_day"] = df[departure_column].dt.hour

    plt.figure(figsize=(12, 5))
    sns.countplot(data=df, x="hour_of_day", color="steelblue")
    plt.title("Vélo’v Trip Volume by Hour of Day", fontsize=14, fontweight="bold")
    plt.xlabel("Hour of Day", fontsize=12)
    plt.ylabel("Number of Trips", fontsize=12)
    plt.xticks(range(24))
    plt.tight_layout()
    plt.show()


def plot_q1_duration(df):
    departure_column = "Date sortie CNIL (sans secondes)"
    df[departure_column] = pd.to_datetime(df[departure_column], format=DATE_FORMAT)
    return_column = "Date retour CNIL (sans secondes)"
    df[return_column] = pd.to_datetime(df[return_column], format=DATE_FORMAT)
    df["duration_minutes"] = (
        df[return_column] - df[departure_column]
    ).dt.total_seconds().div(60)

    duration_for_plot = df.loc[df["duration_minutes"].gt(0) & df["duration_minutes"].le(60)]
    plt.figure(figsize=(12, 5))
    sns.histplot(data=duration_for_plot, x="duration_minutes", bins=30,
                 color="mediumseagreen", kde=True)
    plt.title("Trip Duration Distribution (0 < duration ≤ 60 minutes)",
              fontsize=14, fontweight="bold")
    plt.xlabel("Recorded Duration (minutes)", fontsize=12)
    plt.ylabel("Frequency", fontsize=12)
    plt.tight_layout()
    plt.show()
    del duration_for_plot


def plot_q1_busiest_stations(df):
    station_order = df["Borne sortie"].value_counts().head(10).index
    plt.figure(figsize=(12, 6))
    sns.countplot(data=df, y="Borne sortie",
                  order=station_order,
                  hue="Borne sortie", hue_order=station_order, palette="viridis", legend=False)
    plt.title("Top 10 Stations by Number of Departures", fontsize=14, fontweight="bold")
    plt.xlabel("Number of Departures", fontsize=12)
    plt.ylabel("Departure Station", fontsize=12)
    plt.tight_layout()
    plt.show()


def plot_network_hourly_mean(network, fig_dir):
    fig,ax=plt.subplots(figsize=(11,4.6))
    for t,c,l in [(0,NAVY,'Weekdays (Mon–Fri)'),(1,ORANGE,'Weekends (Sat–Sun)')]:
        d=network[2019].query('is_weekend == @t').sort_values('hour')
        ax.plot(d.hour,d.mean_dep_per_day,marker='o',ms=4,color=c,linewidth=2,label=l)
    ax.set(title='Average departures by hour | Vélo’v, 2019',xlabel='Hour of day',ylabel='Mean departures per calendar day',xticks=range(24))
    ax.legend();plt.tight_layout();plt.savefig(fig_dir/'01_network_weekday_weekend_2019.png',dpi=180);plt.show()

    print('Peak per day type:')
    for t in (0,1):
        d=network[2019].query('is_weekend == @t')
        p=d.loc[d.mean_dep_per_day.idxmax()]
        print(('Weekday' if t==0 else 'Weekend'),': hour',int(p.hour),', avg departures/day',round(p.mean_dep_per_day))


def plot_network_hourly_share(network, fig_dir):
    fig,ax=plt.subplots(figsize=(11,4.6))
    for t,c,l in [(0,NAVY,'Weekdays'),(1,ORANGE,'Weekends')]:
        d=network[2019].query('is_weekend == @t').sort_values('hour')
        ax.plot(d.hour,100*d.share_of_type,marker='o',ms=4,color=c,linewidth=2,label=l)
    ax.set(title='Distribution of departures over 24 hours | 2019',xlabel='Hour of day',ylabel='Share of day-type departures (%)',xticks=range(24))
    ax.legend();plt.tight_layout();plt.savefig(fig_dir/'02_network_hourly_share_2019.png',dpi=180);plt.show()


def plot_weekday_and_seasonality(source, fig_dir):
    # Network-wide weekly comparison (per calendar day).
    weekly=source[2019]['daily'].copy()
    weekly['day_of_week']=weekly.date.dt.dayofweek
    weekday_totals=weekly.groupby('day_of_week').departures.sum()
    all_dates=pd.date_range('2019-01-01','2019-12-31')
    means=[weekday_totals.loc[k]/(all_dates.dayofweek==k).sum() for k in range(7)]
    fig,ax=plt.subplots(figsize=(9,4))
    ax.bar(['Mon','Tue','Wed','Thu','Fri','Sat','Sun'],means,color=[NAVY]*5+[ORANGE]*2)
    ax.set(title='Average departures by weekday | 2019',ylabel='Mean departures per calendar day')
    plt.tight_layout();plt.savefig(fig_dir/'04_day_of_week_2019.png',dpi=180);plt.show()

    fig,ax=plt.subplots(figsize=(10.5,4.3))
    for y,c in [(2019,NAVY),(2020,ORANGE)]:
        daily=source[y]['daily']; monthly=daily.groupby(daily.date.dt.month).departures.sum()
        avg=monthly/np.array([calendar.monthrange(y,m)[1] for m in range(1,13)])
        ax.plot(range(1,13),avg.values,label=str(y),marker='o',color=c,lw=2)
    ax.set(title='Monthly mean departures | 2019 and 2020',xlabel='Month',ylabel='Mean departures per calendar day')
    ax.set_xticks(range(1,13),[calendar.month_abbr[m] for m in range(1,13)])
    ax.legend();plt.tight_layout();plt.savefig(fig_dir/'05_monthly_2019_2020.png',dpi=180);plt.show()


def plot_station_profiles(source, station_ids, profiles, fig_dir, selected_stations=('3011','6002','10002')):
    selected = list(selected_stations)
    s2019=source[2019]['summary'].set_index('station_id')
    fig,axs=plt.subplots(1,2,figsize=(13,4.2),sharey=True)
    for i,t in enumerate([0,1]):
        for id_,c in zip(selected,[NAVY,ORANGE,GREEN]):
            if id_ not in station_ids[2019]: continue
            j=station_ids[2019].get_loc(id_)
            axs[i].plot(range(24),100*profiles[2019][j,24*t:24*(t+1)],label=s2019.loc[id_,'reference_name'],lw=2,color=c)
        axs[i].set(title='Weekday profile' if t==0 else 'Weekend profile',xlabel='Hour',xticks=range(0,24,2))
    axs[0].set_ylabel('Share of day-type departures (%)');axs[1].legend(fontsize=9)
    plt.tight_layout();plt.savefig(fig_dir/'06_07_station_profile_contrasts_2019.png',dpi=180);plt.show()

    for id_ in selected:
        ref=s2019.loc[id_]
        print(id_,ref.reference_name,':',int(ref.departures),'departures / year')
    return selected

def plot_station_heatmaps(source, selected, fig_dir):
    s2019 = source[2019]['summary'].set_index('station_id')
    # Weekday x hour heatmaps, percentages within each named weekday.
    fig,axs=plt.subplots(1,3,figsize=(15,4.1),sharey=True)
    for ax,code_ in zip(axs,selected):
        h=source[2019]['by_weekday_hour']; h=h[h.station_id==code_]
        mat=h.pivot(index='day_of_week',columns='hour',values='departures').reindex(index=range(7),columns=range(24)).fillna(0)
        heat=mat.div(mat.sum(axis=1).replace(0,np.nan),axis=0)*100
        sns.heatmap(heat,ax=ax,cmap='YlOrBr',cbar=False)
        ax.set(title=s2019.loc[code_,'reference_name'],xlabel='Hour')
        ax.set_yticklabels(['Mon','Tue','Wed','Thu','Fri','Sat','Sun'],rotation=0)
    axs[0].set_ylabel('Day of week')
    fig.suptitle('When are departures concentrated? | 2019',y=1.04)
    plt.tight_layout();plt.savefig(fig_dir/'08_station_heatmaps_2019.png',dpi=180,bbox_inches='tight');plt.show()


def plot_directional_imbalance(source, selected, fig_dir):
    s2019 = source[2019]['summary'].set_index('station_id')
    # Directional demand: returns minus departures by clock hour on weekdays.
    fig,axs=plt.subplots(1,3,figsize=(15,4.2),sharey=True)
    exp2019=source[2019]['exposure'].set_index('station_id')
    for ax,id_ in zip(axs,selected):
        h=source[2019]['hourly']
        h=h[(h.station_id==id_)&(h.is_weekend==0)].sort_values('hour')
        n=int(exp2019.loc[id_,'n_weekdays_within_span'])
        flow=(h.arrivals.to_numpy()-h.departures.to_numpy())/n
        ax.bar(h.hour.to_numpy(),flow,color=[GREEN if v>=0 else ORANGE for v in flow]);ax.axhline(0,color='black',lw=.8)
        ax.set(title=s2019.loc[id_,'reference_name'],xlabel='Hour',xticks=range(0,24,4))
    axs[0].set_ylabel('Arrivals − departures per weekday')
    fig.suptitle('Directional imbalance by station | 2019',y=1.04)
    plt.tight_layout();plt.savefig(fig_dir/'13_station_directional_imbalance_weekday_2019.png',dpi=180,bbox_inches='tight');plt.show()


def plot_binning_preservation(network, comparison, fig_dir):
    # Observe the hours actually being lost with a peak-only analysis.
    for t,label in [(0,'Weekdays'),(1,'Weekends')]:
        a=network[2019].query('is_weekend == @t')
        night=a[a.hour.isin(range(6))].departures.sum()/a.departures.sum()
        peak=a[a.hour.isin(list(range(6,10))+list(range(16,20)))].departures.sum()/a.departures.sum()
        print(f'{label}: overnight 00–05: {100*night:.1f}%; selected peaks: {100*peak:.1f}%')

    fig,ax=plt.subplots(figsize=(10,4.6))
    r=comparison[comparison.scheme!='48_full']
    ax.bar(['Night grouping / 38','Selective / 28','Peak+offpeak / 18','Peak-only / 16'],
           100*r.top5_overlap,color=[GREEN,NAVY,ORANGE,'#77808C'])
    ax.set(title='Preservation of nearest station profiles after hour grouping',ylabel='Mean top-5 overlap with 48-feature baseline (%)',ylim=(0,100))
    plt.tight_layout();plt.savefig(fig_dir/'11_time_bin_preservation.png',dpi=180);plt.show()

