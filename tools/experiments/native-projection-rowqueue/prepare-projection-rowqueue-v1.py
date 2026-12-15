#!/usr/bin/env python3
"""Original isolated fixed row-queue scheduling candidate; source preparation only."""
from pathlib import Path
import hashlib,json,difflib
R=Path(__file__).resolve().parents[2];B=R/'build/native-cpu';out=B/'projection-rowqueue-v1-source';assert not out.exists()
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();st=json.loads((B/'build-20/staging.json').read_text());assert st['completed']
old={}
for name in ('core.cpp','core.hpp','main.cpp'):
 p=R/'engine'/name;assert sha(p)==st['shared_source_after'][str(p)];old[name]=p.read_text()
s=old['core.cpp'];needle='struct Mapping {';assert s.count(needle)==1
helper='''// Fixed row blocks; relaxed fetch_add assigns unique disjoint ranges.
// Existing Pool publication/completion owns all callback/cursor lifetimes.
template<class Fn> void projection_blocks(Pool& pool,size_t rows,size_t block,Fn fn) {
    struct alignas(128) Cursor {std::atomic<size_t> next{0};};
    Cursor cursor;
    pool.run(rows,[&](size_t,size_t,int worker){
        for(;;) {
            const size_t begin=cursor.next.fetch_add(block,std::memory_order_relaxed);
            if(begin>=rows)break;
            fn(begin,std::min(rows,begin+block),worker);
        }
    });
}
'''
s=s.replace(needle,helper+needle)
a=s.index('    void project(Tensor&');b=s.index('    // Independent projections',a);piece=s[a:b]
oldcall='            pool.run(size_t(batch)*w.rows,[&](size_t begin,size_t end,int){';assert piece.count(oldcall)==1;piece=piece.replace(oldcall,'            auto rows=[&](size_t begin,size_t end,int){')
assert piece.count('            });')==1
piece=piece.replace('            });','            };\n            if(batch==1)projection_blocks(pool,w.rows,w.rows==vocabulary?256:64,rows);\n            else pool.run(size_t(batch)*w.rows,rows);')
s=s[:a]+piece+s[b:]
a=s.index('    template<size_t N> void project_group(');b=s.index('    void project_verify_range(',a);piece=s[a:b];assert piece.count('        pool.run(total,')==1;piece=piece.replace('        pool.run(total,','        projection_blocks(pool,total,64,');s=s[:a]+piece+s[b:]
out.mkdir()
for name in old:(out/name).write_text(s if name=='core.cpp'else old[name])
(out/'candidate.patch').write_text(''.join(difflib.unified_diff(old['core.cpp'].splitlines(True),s.splitlines(True),fromfile='a/engine/core.cpp',tofile='b/engine/core.cpp')))
meta=dict(prepared_only=True,executed=False,base_build='build-20',baseline_source_sha256=st['shared_source_after'],source_sha256={str((out/n).resolve()):sha(out/n)for n in old},policy='Fixed64-row blocks for B1 hidden projections/grouped projections;256-row blocks for vocabulary head. No context threshold, sweep, affinity, calibration or worker-count change.',scope='No Pool change; callback ignores static ranges and claims via one cacheline-isolated relaxed atomic per job. B>1 SGEMM/fallback and B2 paths unchanged. Final B1 vocabulary head also runs after prefill with its existing6-worker pool.',limitations=['Projection wall dominance does not prove static-core imbalance; this is an exploratory scheduling hypothesis.','O/down have only16blocks at64 rows, limiting balancing granularity.','Approximately5970 useful claims/token plus up to1692 terminal claims with12workers; shared cursor traffic is new overhead.','All physical workers still acknowledge completion; late wakeups/park waits are not removed.','Rows stream contiguously inside each block but static per-worker ownership is not preserved across calls.','Requires full relative gates; does not repair known baseline63/64 absolute oracle failures.'])
(out/'experiment.json').write_text(json.dumps(meta,indent=2)+'\n');print(out)
