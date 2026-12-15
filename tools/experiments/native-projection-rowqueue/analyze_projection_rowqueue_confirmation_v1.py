#!/usr/bin/env python3
"""Frozen independent-strata paired bootstrap; no discovery pooling or promotion."""
from pathlib import Path
import json,sys
import numpy as np
from run_projection_rowqueue_confirmation_v1 import ROOT,B,TAG,OUT,REF,CAND,SUITES,read,sha,unchanged,save
sys.path.insert(0,str(ROOT/'tools'))
from benchmark_native_phase0 import guard

def main():
 guard(ROOT/'build/benchmark-status')
 output=B/f'{TAG}-confirmation-analysis.json';assert not output.exists()
 controller=read(OUT);assert controller['completed']and not controller.get('error');assert controller['executed_suites']==['standard','extended'];assert controller['rounds_per_suite']==20 and controller['bootstrap_seed']==20261215 and controller['discovery_samples_combined']is False
 unchanged(controller['frozen_sha256'])
 from check_projection_rowqueue_qualification_v1 import validate
 assert controller['qualification']==validate(full=True)
 names=['native-reference-build-20',f'native-candidate-{TAG}-build'];strata=[];raw=[];profiles=[];raw_hashes={};configs=None
 for suite,tokens,fixtures in SUITES:
  path=B/f'{TAG}-{suite}-confirmation.json';raw_hashes[str(path)]=sha(path);j=read(path)
  assert j['completed']and not j.get('error')and not j.get('cleanup_error')and j['paired_sampling_complete']and j['preflight_same_precision_ids_passed']
  assert j['mode']=='confirmation'and j['rounds']==20 and j['tokens']==tokens and j['context_suite']==suite and j['warmups_per_visit_profile']==1 and len(j['visits'])==40
  assert [c['name']for c in j['configurations']]==names;assert [c['binary']for c in j['configurations']]==[str(REF),str(CAND)]
  assert all(c['decode_threads']==12 and c['prefill_threads']==6 for c in j['configurations']);assert not j['gpu']and not j['pytorch']
  if configs is None:configs=j['configurations']
  else:assert configs==j['configurations']
  for group in ('inputs','source_hashes'):
   for p,d in j[group].items():assert controller['frozen_sha256'][p]==d,p
  assert set(j['prompts'])==set(fixtures);values=np.empty((20,len(fixtures),3))
  assert [v['config']for v in j['preflight']]==names
  for config in j['configurations']:
   manifest=read(Path(config['binary']).parent/'manifest.json');assert j['native_builds'][config['binary']]==manifest
   assert j['inputs'][config['binary']]==manifest['binary_sha256']
  for c,(profile,fixture)in enumerate(fixtures.items()):
   assert j['prompts'][profile]['ids']==read(fixture);expected=j['expected_output_ids'][profile];assert len(expected)==tokens
   profiles.append(dict(suite=suite,profile=profile,context_tokens=len(read(fixture)),output_tokens=tokens))
   for visit in j['preflight']:
    assert visit['phase']=='preflight'and set(visit['profiles'])==set(fixtures)
    warmups=visit['profiles'][profile]['warmups'];assert len(warmups)==1
    for warm in warmups:assert warm['output_token_ids']==expected and warm['finish_reason']=='length'and not warm['eos_observed']and warm['output_token_count']==tokens
   for i in range(20):
    visits=j['visits'][2*i:2*i+2];assert [v['config']for v in visits]==(names if i%2==0 else names[::-1])
    for order,v in enumerate(visits):
     assert v['round']==i and v['order_index']==order and v['phase']=='scored'and set(v['profiles'])==set(fixtures)
     part=v['profiles'][profile];assert len(part['warmups'])==1
     for result in [*part['warmups'],part['scored']]:
      assert result['output_token_ids']==expected and result['finish_reason']=='length'and not result['eos_observed']and result['output_token_count']==tokens
    pair={v['config']:v['profiles'][profile]['scored']for v in visits};left,right=[pair[n]for n in names]
    for result in (left,right):
     for metric in ('steady_decode_tokens_per_second','first_token_seconds','request_seconds'):assert np.isfinite(result[metric])and result[metric]>0
    ratios=[right['steady_decode_tokens_per_second']/left['steady_decode_tokens_per_second'],left['first_token_seconds']/right['first_token_seconds'],left['request_seconds']/right['request_seconds']]
    assert np.isfinite(ratios).all()and all(v>0 for v in ratios);values[i,c]=ratios
    raw.append(dict(suite=suite,round=i,profile=profile,reference_before_candidate=i%2==0,reference={k:left[k]for k in ('steady_decode_tokens_per_second','first_token_seconds','request_seconds')},candidate={k:right[k]for k in ('steady_decode_tokens_per_second','first_token_seconds','request_seconds')},ratios=dict(zip(('decode','ttft','request'),ratios))))
  strata.append(values)
 assert [p['context_tokens']for p in profiles]==[85,452,1024,2048,3968]
 rng=np.random.default_rng(20261215);boot_parts=[];point_parts=[]
 for values in strata:
  # Draw separately for each stratum; retain within-suite cross-context dependence.
  indices=rng.integers(0,20,size=(20000,20));boot_parts.append(np.median(values[indices],axis=1));point_parts.append(np.median(values,axis=0))
 boot=np.concatenate(boot_parts,axis=1);point=np.concatenate(point_parts,axis=0)
 primary=float(np.exp(np.log(point[:,0]).mean()));primary_ci=np.quantile(np.exp(np.log(boot[:,:,0]).mean(axis=1)),[.025,.975]).tolist()
 rows=[]
 for c,profile in enumerate(profiles):
  metrics={}
  for k,name in enumerate(('decode','ttft','request')):
   ci=np.quantile(boot[:,c,k],[.005,.995]).tolist();metrics[name]=dict(median_paired_ratio=float(point[c,k]),percentile_99_ci=ci,lower_bound_exceeds_point95=ci[0]>.95)
  rows.append(dict(**profile,metrics=metrics))
 primary_pass=primary_ci[0]>1;regression_pass=all(row['metrics'][metric]['lower_bound_exceeds_point95']for row in rows for metric in ('decode','request'))
 unchanged(controller['frozen_sha256']);unchanged(raw_hashes)
 save(output,dict(completed=True,controller_report_sha256=sha(OUT),analyzer_sha256=sha(Path(__file__)),raw_report_sha256=raw_hashes,configurations=configs,rounds_per_suite=20,bootstrap_replicates=20000,bootstrap_seed=20261215,resampling='Independent standard and extended strata; whole paired rounds shared only within each stratum',primary=dict(statistic='Geometric mean of five context median paired decode ratios',point=primary,percentile_95_ci=primary_ci,lower_bound_exceeds_one=primary_pass),contexts=rows,raw_pairs=raw,discovery_samples_combined=False,regression_bound_passed=regression_pass,advance_to_next_evaluation=primary_pass and regression_pass,release_authorized=False,absolute_oracle_pass_claimed=False,limitations=['All20 pairs in each suite retained; no discovery samples enter estimates.','Independent-strata bootstrap does not correct common host drift or cross-suite dependence.','Each metric family uses five99% percentile intervals; nominal95% Bonferroni coverage is not simultaneous across metric families.','Twenty pairs and percentile bootstrap do not remove host placement, thermal, sleep or instrumentation confounds.','Unexcluded regression is uncertainty, not equivalence; direct tuned-llama and browser release gates remain separate.']))
 print(output)
if __name__=='__main__':main()
