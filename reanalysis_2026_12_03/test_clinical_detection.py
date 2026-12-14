import pandas as pd
from clinical_detection_diagnostics import detection_events

def test_detection_includes_initial_positive_without_repeated_flags():
    d=pd.DataFrame({'Agent':[1,1,1,1,2,2,3], 'date':pd.to_datetime(['2024-01-01','2024-01-02','2024-01-03','2024-01-07','2024-01-01','2024-01-02','2024-01-01']), 'infected':[1,1,0,1,0,1,0]})
    result=detection_events(d)
    assert len(result)==3
    assert (result.type=='positive_at_entry').sum()==1
    assert (result.type=='observed_transition').sum()==2
    assert result.loc[result.type.eq('positive_at_entry'),'previous_observation'].isna().all()
    assert result.Agent.nunique()==2
