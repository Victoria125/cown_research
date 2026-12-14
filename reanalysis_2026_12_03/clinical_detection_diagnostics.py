"""Count first-observation positives and later observed 0→1 transitions.

Detection dates are recorded observation dates, not biological onset dates.
First-observation positives contribute to descriptive detection totals but
not a susceptible-to-infected interval likelihood.
"""
import argparse
from pathlib import Path
import pandas as pd
from run_analysis import read_status


def detection_events(d, status='infected'):
    d = d.sort_values(['Agent', 'date']).reset_index(drop=True)
    prev = d.groupby('Agent')[status].shift()
    start = d.groupby('Agent').date.shift()
    initial = prev.isna() & d[status].eq(1)
    transition = prev.eq(0) & d[status].eq(1)
    result = d.loc[initial | transition, ['Agent', 'date']].copy()
    result['type'] = initial.loc[result.index].map({True:'positive_at_entry', False:'observed_transition'})
    result['previous_observation'] = start.loc[result.index]
    return result.reset_index(drop=True)


def analyse(raw, out):
    out.mkdir(parents=True, exist_ok=True)
    summary, daily = [], []
    for year in (2023, 2024):
        d = read_status(raw, year)
        for endpoint in ('infected','LA','RA'):
            e = detection_events(d,endpoint)
            first = e[e.type.eq('positive_at_entry')]
            later = e[e.type.eq('observed_transition')]
            summary.append(dict(year=year,endpoint=endpoint,animals=d.Agent.nunique(),
                positive_at_entry=len(first),observed_transitions=len(later),
                total_detections=len(e),unique_ever_positive=e.Agent.nunique(),
                transitions_among_entry_positive=int(later.Agent.isin(first.Agent).sum())))
            byday=e.groupby(['date','type']).size().unstack(fill_value=0).reindex(
                columns=['positive_at_entry','observed_transition'],fill_value=0)
            byday['total_detections']=byday.sum(axis=1)
            daily.append(byday.reset_index().assign(year=year,endpoint=endpoint))
    summary=pd.DataFrame(summary)
    summary.to_csv(out/'detection_summary.csv',index=False)
    pd.concat(daily,ignore_index=True).to_csv(out/'detections_by_date.csv',index=False)
    print(summary.to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    analyse(a.raw,a.out)
