#!/usr/bin/env python3
"""Independent20pair analysis; no pooling, adaptive thresholds or release action."""
from pathlib import Path
import argparse,hashlib,json,random
import numpy as np
ROOT=Path(__file__).resolve().parents[2];B=ROOT/'build/native-cpu'
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=argparse.ArgumentParser();p.add_argument('--report',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();src=a.report.resolve();out=a.output.resolve();assert not out.exists();source_sha=sha(src);j=json.loads(src.read_text())
assert sha(Path(__file__).resolve())==j['source_hashes'][str(Path(__file__).resolve())],'Analysis changed after preregistered capture'
assert j['completed']and not j.get('cleanup_error')and not j.get('error')and j['paired_sampling_complete']and j['preflight_full_logits_bit_identical']and j['rounds']==20 and j['tokens']==128 and j['warmups_per_visit_profile']==1 and len(j['visits'])==40
assert j['mode']=='confirmation'and j['preregistration']['seed']==20261114 and j['preregistration']['discovery_pairs_combined']is False
configs=j['configurations'];names=[c['name']for c in configs];assert names==['native-build20-d12-p6','native-active8-attention-d12-p6']
assert [str(Path(c['binary']).resolve())for c in configs]==[str(B/'build-20/qwen_cpu'),str(B/'decode-attention-active8-v2-build/qwen_cpu')]
assert all(c['decode_threads']==12 and c['prefill_threads']==6 for c in configs)
for c in configs:assert j['inputs'][c['binary']]==j['native_builds'][c['binary']]['binary_sha256']
profiles=['context'+str(n)for n in (192,768,1536,2560,3328)];assert set(j['prompts'])==set(profiles)
ratios=np.empty((20,5,3));raw=[];start=random.Random(20261114).randrange(2);assert j['preregistration']['starting_arm_index']==start
for i in range(20):
 visits=j['visits'][2*i:2*i+2];assert [v['config']for v in visits]==(names if (i+start)%2==0 else names[::-1])
 for k,v in enumerate(visits):assert v['round']==i and v['order_index']==k and v['phase']=='scored'and set(v['profiles'])==set(profiles)
 pair={v['config']:v for v in visits}
 for c,profile in enumerate(profiles):
  left,right=[pair[n]['profiles'][profile]['scored']for n in names]
  assert left['output_token_ids']==right['output_token_ids']==j['expected_output_ids'][profile]and len(left['output_token_ids'])==128
  assert left['finish_reason']==right['finish_reason']=='length'and not left['eos_observed']and not right['eos_observed']
  values=[right['steady_decode_tokens_per_second']/left['steady_decode_tokens_per_second'],left['first_token_seconds']/right['first_token_seconds'],left['request_seconds']/right['request_seconds']]
  assert np.isfinite(values).all()and all(x>0 for x in values);ratios[i,c]=values
  raw.append(dict(round=i,profile=profile,reference_before_candidate=pair[names[0]]['order_index']<pair[names[1]]['order_index'],reference={k:left[k]for k in ('first_token_seconds','request_seconds','steady_decode_tokens_per_second')},candidate={k:right[k]for k in ('first_token_seconds','request_seconds','steady_decode_tokens_per_second')},ratios=dict(zip(('decode','ttft','request'),values))))
# Same paired-round indices across all contexts preserve round-level dependence.
rng=np.random.default_rng(20261114);indices=rng.integers(0,20,size=(20000,20));boot=np.median(ratios[indices],axis=1);point=np.median(ratios,axis=0)
primary=float(np.exp(np.log(point[:,0]).mean()));primary_boot=np.exp(np.log(boot[:,:,0]).mean(axis=1));ci=np.quantile(primary_boot,[.025,.975]).tolist()
rows=[]
for c,profile in enumerate(profiles):
 metrics={}
 for k,name in enumerate(('decode','ttft','request')):
  interval=np.quantile(boot[:,c,k],[.005,.995]).tolist();metrics[name]=dict(median_paired_ratio=float(point[c,k]),percentile_99_ci=interval,minimum_pair=float(ratios[:,c,k].min()),maximum_pair=float(ratios[:,c,k].max()),lower_bound_exceeds_point95=interval[0]>.95)
 rows.append(dict(profile=profile,metrics=metrics))
record=dict(completed=True,source_report=str(src),source_report_sha256=source_sha,analyzer_sha256=sha(Path(__file__)),configurations=configs,rounds=20,bootstrap_replicates=20000,bootstrap_seed=20261114,primary=dict(statistic='Geometric mean of five context median paired decode ratios',point=primary,percentile_95_ci=ci),contexts=rows,raw_pairs=raw,discovery_samples_combined=False,release_authorized=False,absolute_oracle_pass_claimed=False,limitations=['Intervals resample whole paired rounds jointly across contexts; all20 pairs and allfive contexts retained.','Each metric family uses five99% percentile intervals (Bonferroni nominal95% family coverage); no joint95% claim across both decode and request families.','Percentile bootstrap with20 pairs can be uncertain; it does not remove host drift, placement confounds or instrumentation bias.','Original85/452/1024/2048/3968 regression controls, final llama comparisons and browser acceptance remain separate requirements.','No automatic context threshold, promotion or release decision.'])
assert sha(src)==source_sha
with out.open('x')as f:json.dump(record,f,indent=2,allow_nan=False);f.write('\n')
print(out)
