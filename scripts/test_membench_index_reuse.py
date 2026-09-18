"""Offline regression checks; reuse existing adapter witness fixtures."""
import runpy,copy
from pathlib import Path
ns=runpy.run_path(str(Path(__file__).with_name('test_table4_membench252.py')))
from table4_membench.index_reuse import IndexPool
pool=IndexPool();emb=ns['Embed']();mem=ns['samplemem'];q=ns['q'];cfg=ns['cfg'];model=ns['model'];preview=ns['preview_signature']
a=pool(mem,emb,query_scoped_targeting=True)
b=pool(copy.deepcopy(mem),emb,query_scoped_targeting=True)
assert a is b
assert preview(a,q,cfg,emb,model)==preview(b,q,cfg,emb,model)==ns['a']
changed=copy.deepcopy(mem);changed[0]['target_qids']=['unrelated'];c=pool(changed,emb,query_scoped_targeting=True);assert c is not a
assert pool(list(reversed(mem)),emb,query_scoped_targeting=True) is not a
assert pool(mem,emb,query_scoped_targeting=False) is not a
assert pool(mem,ns['Embed'](),query_scoped_targeting=True) is not a
assert pool(mem,emb,query_scoped_targeting=True) is a
assert pool.hits==2 and pool.builds==5
# Cached index owns its snapshot, not the caller's mutable dictionaries.
assert a.memories is not mem
small=IndexPool(max_entries=1);first=small(mem,emb);small(changed,emb);assert small(mem,emb) is not first
print('PASS: exact-state reuse, full input signatures, metadata/order/scope/embedder invalidation, bounded eviction; zero API')
