"""Check Figure 9 membership overlap and paired test criteria from the source extract."""
from pathlib import Path
import sys, argparse, csv
def main():
    if not __debug__:
        raise RuntimeError('Run without optimization so that all verification checks are active.')
    r1 = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--r1',type=Path,default=r1)
    parser.add_argument('--source',type=Path,default=r1.parent / 'basic_slice_prem/Data/Raw/triage_cleaned_working.csv')
    parser.add_argument('--output',type=Path,default=r1.parent / 'Local_Outputs/Figure-09-verified.csv')
    args = parser.parse_args()
    sys.path.insert(0,str(args.r1.resolve()/'Code'))
    import construct_matched as c
    import numpy as np
    import pandas as pd
    data = pd.read_csv(args.source,low_memory=False)
    y = data.y.to_numpy(int)
    assert (len(y), int(y.sum())) == (204247,63660)
    X = c.transport(data)
    groups = c.profile_groups(X)
    masks,_ = c.candidate_library(X)
    assert len(masks.columns)==78
    outer=c.group_fold(groups,5,c.SEED)
    test=np.flatnonzero(outer==0)
    rem=np.flatnonzero(outer!=0)
    inner=c.group_fold(groups[rem],5,c.SEED+1)
    valid=rem[inner==0]
    fit=rem[inner!=0]
    assert (len(fit),len(valid),len(test))==(137933,25484,40830)
    sets=[set(groups[x]) for x in (fit,valid,test)]
    assert sum(map(len,sets))==len(set.union(*sets))
    rng=np.random.default_rng(c.SEED)
    ref=pd.read_csv(args.r1/'Aggregates/Construct/construct_matched.csv')
    output=[]
    for scenario in ('young_AND_abdominal_pain','older_AND_diabetes','chest_pain_AND_cardiovascular_history'):
        hidden=masks[scenario].to_numpy(bool)
        pos=fit[hidden[fit] & (y[fit]==1)]
        remove=rng.choice(pos,size=int(.80*len(pos)),replace=False)
        keep=np.setdiff1d(pos,remove)
        for model in c.MODELS:
            pair=ref[(ref.scenario==scenario)&(ref.model==model)].set_index('arm')
            r=pair.loc['Discovered_repair']
            base=pair.loc['Underrepresented_ERM']
            assert base.selected_candidates==r.selected_candidates
            keys=r.selected_candidates.split('|')
            rank=int(r.exact_hidden_rule_rank)
            assert len(keys)==3 and (scenario in keys)==(rank<=3)
            assert bool(r.exact_recovered_top10)==(rank<=10)
            assert r.removed_hidden_positive_rows==len(remove)
            assert r.hidden_test_n==hidden[test].sum()
            n=masks.loc[keep,keys].sum(axis=1)
            effects=[r[k]-base[k] for k in ['hidden_AUPRC','global_AUPRC','global_Brier']]
            ok=effects[0]>0 and effects[1]>=-.005 and effects[2]<=.010
            assert ok==bool(r.repair_success)
            output.append([scenario,model,rank,r.selected_candidates,len(keep),int((n>0).sum()),int((n>=2).sum()),*effects,ok])
    assert sum(row[-1] for row in output)==3
    assert sum(row[2]<=10 for row in output)==8
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open('x',newline='',encoding='utf-8') as stream:
        writer=csv.writer(stream)
        writer.writerow('scenario model rank top3 retained_target_admissions weighted_target_admissions weight_5 target_delta_AP global_delta_AP global_delta_Brier success'.split())
        writer.writerows(output)
    print('Verified all 12 comparisons. Aggregate results saved to',args.output)
if __name__=='__main__':main()
