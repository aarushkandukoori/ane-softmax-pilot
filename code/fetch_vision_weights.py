"""Fetch ONLY the vision tower + connector weights of SmolVLM2-500M-Video-Instruct.

Why: the repo's model.safetensors is 2.03 GB (fp32, vision + language model) and only the vision tower and
connector are needed. A safetensors file starts with a JSON header that lists the byte range of every tensor,
so we read the header and then download only the byte ranges of tensors named model.vision_model.* and
model.connector.* (HTTP Range requests).

Output: <pilot>/weights/smolvlm2_500m_vision_connector_fp32.safetensors plus a JSON log of what was fetched.
Small config files go into the Hugging Face cache under HF_HOME (set to <pilot>/hf-cache by the caller).

Usage: HF_HOME=<pilot>/hf-cache python fetch_vision_weights.py
"""
import json
import os
import sys
import time

import numpy as np
import requests
from huggingface_hub import get_safetensors_metadata, hf_hub_download, hf_hub_url
from safetensors.numpy import save_file

REPO = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
REV = "4cde9d208e19519c36917aa170fffc7e381aa0ad"  # pinned commit (checked 2026-11-30)
PILOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(PILOT, "weights")
OUT = os.path.join(OUT_DIR, "smolvlm2_500m_vision_connector_fp32.safetensors")
PREFIXES = ("model.vision_model.", "model.connector.")
DTYPES = {"F32": np.float32, "F16": np.float16, "BF16": None}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    # 1) small config files (go to HF_HOME cache)
    cfg_paths = {}
    for name in ["config.json", "preprocessor_config.json", "processor_config.json"]:
        cfg_paths[name] = hf_hub_download(REPO, name, revision=REV)
    # 2) header of model.safetensors (huggingface_hub reads it with a Range request)
    meta = get_safetensors_metadata(REPO, revision=REV)
    (fname, fmeta), = meta.files_metadata.items()
    header_len_bytes = None
    url = hf_hub_url(REPO, fname, revision=REV)
    # header length = first 8 bytes (little-endian u64); data section starts at 8 + header_len
    r = requests.get(url, headers={"Range": "bytes=0-7"}, timeout=60)
    r.raise_for_status()
    header_len = int.from_bytes(r.content[:8], "little")
    data_start = 8 + header_len
    # full header JSON with data_offsets
    r = requests.get(url, headers={"Range": f"bytes=8-{8 + header_len - 1}"}, timeout=60)
    r.raise_for_status()
    header = json.loads(r.content)
    names = sorted([k for k in header if k != "__metadata__" and k.startswith(PREFIXES)],
                   key=lambda k: header[k]["data_offsets"][0])
    all_names = [k for k in header if k != "__metadata__"]
    lo = min(header[k]["data_offsets"][0] for k in names)
    hi = max(header[k]["data_offsets"][1] for k in names)
    # the selected tensors must form ranges we can fetch; fetch each contiguous run separately
    runs = []
    for k in names:
        a, b = header[k]["data_offsets"]
        if runs and runs[-1][1] == a:
            runs[-1][1] = b
            runs[-1][2].append(k)
        else:
            runs.append([a, b, [k]])
    fetched = {}
    log_runs = []
    t0 = time.time()
    for a, b, ks in runs:
        buf = bytearray()
        chunk = 64 * 1024 * 1024
        pos = a
        while pos < b:
            end = min(b, pos + chunk)
            rr = requests.get(url, headers={"Range": f"bytes={data_start + pos}-{data_start + end - 1}"},
                              timeout=300)
            rr.raise_for_status()
            if rr.status_code != 206 or len(rr.content) != end - pos:
                raise RuntimeError(f"bad range response {rr.status_code} len {len(rr.content)} want {end - pos}")
            buf += rr.content
            pos = end
        for k in ks:
            ta, tb = header[k]["data_offsets"]
            dt = DTYPES[header[k]["dtype"]]
            arr = np.frombuffer(bytes(buf[ta - a:tb - a]), dtype=dt).reshape(header[k]["shape"])
            fetched[k] = arr.copy()
        log_runs.append({"start": a, "end": b, "bytes": b - a, "n_tensors": len(ks)})
    n_params = int(sum(v.size for v in fetched.values()))
    n_vision = int(sum(v.size for k, v in fetched.items() if k.startswith("model.vision_model.")))
    n_conn = int(sum(v.size for k, v in fetched.items() if k.startswith("model.connector.")))
    save_file(fetched, OUT, metadata={"source": f"{REPO}@{REV}/{fname}", "note": "vision tower + connector only"})
    info = {
        "repo": REPO, "revision": REV, "file": fname,
        "header_bytes": header_len, "n_tensors_in_file": len(all_names),
        "n_tensors_fetched": len(fetched), "params_fetched": n_params,
        "params_vision_model": n_vision, "params_connector": n_conn,
        "bytes_fetched": int(sum(x["bytes"] for x in log_runs)), "runs": log_runs,
        "seconds": round(time.time() - t0, 1), "out": os.path.relpath(OUT, PILOT),
        "config_files": {k: os.path.relpath(v, PILOT) for k, v in cfg_paths.items()},
        "dtypes": sorted(set(header[k]["dtype"] for k in names)),
    }
    with open(os.path.join(PILOT, "results", "weights_fetch.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(json.dumps({k: v for k, v in info.items() if k != "runs"}, indent=2))


if __name__ == "__main__":
    sys.exit(main())
