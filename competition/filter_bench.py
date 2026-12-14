"""Run from the root of a full clone. Measures the raw-text rejection stage only."""
import ast, hashlib, json, statistics, subprocess, sys, time
from pathlib import Path
from types import SimpleNamespace
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from datasets import Dataset, disable_progress_bars
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

BASE = "2ffbfc15639dc288163214618e17a2e76d63c1fa"
MODELS = {
    "opt-inkling": ("thinkingmachines/Inkling-2-Small","885d78bfca61a7e9a498e33cfa7ad35850533b8c"),
    "opt-nemotron": ("nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16","a9904d24bcc1d289a1950fa9d2b978c47cf903b9"),
    "opt-hf": ("Qwen/Qwen3-4B","1cfa9a7208912126459214e8b04321603b3df60c"),
}

def load_filter(base):
    # Isolate the two checkout versions without importing the GPU trainer.
    ns = dict(pa=pa, pc=pc, resolve_map_num_proc=lambda n: None,
              report_rejected_rows=lambda *args: None,
              coordinated_filter=lambda ds, fn, **kw: ds.filter(fn, load_from_cache_file=False, **kw))
    for path in ["halo/data/pipeline/rejected_rows.py","halo/data/preprocessed/tokenization.py"]:
        source = subprocess.check_output(["git","show",BASE+":"+path]) if base else Path(path).read_bytes()
        tree = ast.parse(source)
        tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in
                     {"is_content_bearing","is_valid_example","_drop_rejected_rows","_keep_raw_text"}]
        import __future__
        exec(compile(tree,path,"exec",flags=__future__.annotations.compiler_flag),ns)
    return ns["_drop_rejected_rows"]

def run(track):
    start = time.perf_counter()
    model, rev = MODELS[track]
    tok = Tokenizer.from_file(hf_hub_download(model,"tokenizer.json",revision=rev))
    tok.enable_truncation(max_length=512)
    path = hf_hub_download("Salesforce/wikitext","wikitext-2-raw-v1/test-00000-of-00001.parquet",
                           revision="b08601e04326c79dfdd32d625aee71d232d685c3",repo_type="dataset")
    texts = pq.read_table(path)["text"].to_pylist()
    encoded = tok.encode_batch(texts,add_special_tokens=False)
    ds = Dataset.from_dict(dict(input_ids=[e.ids if t.strip() else [0] for e,t in zip(encoded,texts)],
                                attention_mask=[e.attention_mask if t.strip() else [0] for e,t in zip(encoded,texts)]))
    funcs = [load_filter(True),load_filter(False)]
    times = [[],[]]
    expected = None
    for i in range(7):
        for side in ([0,1] if i%2==0 else [1,0]):
            t = time.perf_counter()
            out = funcs[side](ds,SimpleNamespace(num_proc=1),"test",stage="tokenization",
                              cause="empty",context="test",**({"raw_text":True} if "raw_text" in funcs[side].__code__.co_varnames else {}))
            elapsed = time.perf_counter()-t
            if i:
                times[side].append(elapsed)
            digest = hashlib.sha256(json.dumps(out.to_dict(),sort_keys=True).encode()).hexdigest()
            if expected is not None and expected != digest:
                raise RuntimeError("ordered outputs differ")
            expected = digest
    print(json.dumps(dict(track=track,model=model,rows=len(ds),kept=len(out),digest=digest,
                          seconds=times,rows_per_sec=[len(ds)/statistics.median(a) for a in times],
                          wall=time.perf_counter()-start)),flush=True)

if __name__ == "__main__":
    disable_progress_bars()
    for track in sys.argv[1:] or MODELS:
        run(track)
