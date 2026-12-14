"""Descriptive movement and foot-history diagnostics for both years.

No inference of infection time or causal effect. A movement is definite only
when the recorded barn sets on consecutive days are disjoint. Multi-barn
observations are retained and ambiguous transitions are reported separately.
"""
import argparse
from pathlib import Path
import pandas as pd
from run_analysis import read_status


def analyse(raw, out):
    out.mkdir(parents=True, exist_ok=True)
    movement, history, overview = [], [], []
    for year in (2023, 2024):
        d = read_status(raw, year)
        if year == 2024:
            b = pd.read_excel(raw/'infectious data_NLAS2b.xlsx').rename(columns={'ID':'Agent','Barn':'barn'})
        else:
            b = d
        sets = b.groupby(['Agent','date']).barn.agg(lambda v: frozenset(v.dropna()))
        d['barn_set'] = sets.reindex(pd.MultiIndex.from_frame(d[['Agent','date']])).to_numpy()
        d=d.sort_values(['Agent','date']).reset_index(drop=True)
        g=d.groupby('Agent')
        gap=d.date.sub(g.date.shift()).dt.days
        consecutive=gap.eq(1)
        prev=g.barn_set.shift()
        d['movement']='not_consecutive'
        for i in d.index[consecutive]:
            a,c=prev[i],d.barn_set[i]
            d.loc[i,'movement']=('unknown' if not a or not c else 'definite_change' if a.isdisjoint(c) else 'same_single_barn' if len(a)==len(c)==1 else 'ambiguous_multi_barn')
        risk=consecutive & g.infected.shift().eq(0)
        new=risk & d.infected.eq(1)
        assert int(new.sum()) == int(d.loc[risk, 'infected'].sum())
        overview.append(dict(year=year,clinical_rows=len(d),cows=d.Agent.nunique(),multi_barn_days=sum(len(x)>1 for x in d.barn_set),consecutive_pairs=int(consecutive.sum()),definite_changes=int(d.movement.eq('definite_change').sum()),cows_definite_change=d.loc[d.movement.eq('definite_change'),'Agent'].nunique()))
        for name, grp in d.groupby('movement'):
            mask=d.movement.eq(name)
            movement.append(dict(year=year,movement=name,pairs=len(grp),at_risk=int((mask&risk).sum()),new_episodes=int((mask&new).sum())))
        for status in ('infected','LA','RA'):
            r=consecutive & g[status].shift().eq(0)
            n=r & d[status].eq(1)
            prior=g[status].transform(lambda s:s.shift(fill_value=0).cummax()).eq(1)
            for name, mask in [('no_previous_recorded_positive',~prior),('previous_recorded_positive',prior)]:
                history.append(dict(year=year,endpoint=status,history=name,at_risk=int((mask&r).sum()),new_episodes=int((mask&n).sum())))
    pd.DataFrame(overview).to_csv(out/'movement_overview.csv',index=False)
    pd.DataFrame(movement).to_csv(out/'movement_transitions.csv',index=False)
    pd.DataFrame(history).to_csv(out/'foot_history.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();analyse(a.raw,a.out)
