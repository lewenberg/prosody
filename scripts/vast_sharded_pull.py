#!/usr/bin/env python3
"""Shard remaining Boondocks 2160p episodes across helper Vast IPs -> main volume, then auto-destroy helpers."""

from __future__ import annotations

import concurrent.futures
import json
import subprocess
import sys
import time
from pathlib import Path
import gdown

DRIVE_URL = "https://drive.google.com/drive/folders/1PYqTMjp1r4q7NXkgDcWdq5-nEs9LH1Zq"
SSH_KEY = str(Path.home() / ".ssh/vast")
MAIN_HOST = "ssh1.vast.ai"
MAIN_PORT = "21142"
HELPER_IDS = [69099418, 69099421]

REMOTE_WORKER_SCRIPT = r'''
import concurrent.futures, json, os, shlex, subprocess, sys, time
from pathlib import Path
import gdown

items = json.loads(Path("/tmp/shard.json").read_text())
MAIN_HOST = sys.argv[1]
MAIN_PORT = sys.argv[2]
SSH_KEY = "/tmp/vast_key"
os.chmod(SSH_KEY, 0o600)

def run_one(idx, total, fid, rel_path):
    local_dir = Path("/tmp/dl") / Path(rel_path).parent
    local_dir.mkdir(parents=True, exist_ok=True)
    tmp_file = local_dir / (Path(rel_path).name + ".part")
    done_file = local_dir / Path(rel_path).name
    url = f"https://drive.google.com/uc?id={fid}"
    last_err = ""
    for attempt in range(1, 4):
        try:
            t0 = time.time()
            out = gdown.download(url, str(tmp_file), quiet=True)
            if out and tmp_file.exists() and tmp_file.stat().st_size > 10_000_000:
                tmp_file.replace(done_file)
                mb = done_file.stat().st_size / (1024 * 1024)
                dt = time.time() - t0
                # Ensure remote parent dir exists and scp directly to main volume
                remote_dir = f"/workspace/vol/boondocks_2160p/{Path(rel_path).parent}"
                remote_path = f"/workspace/vol/boondocks_2160p/{rel_path}"
                subprocess.run(
                    ["ssh", "-i", SSH_KEY, "-o", "StrictHostKeyChecking=no", "-p", MAIN_PORT, f"root@{MAIN_HOST}",
                     f"mkdir -p {shlex.quote(remote_dir)}"],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                t1 = time.time()
                subprocess.run(
                    ["scp", "-i", SSH_KEY, "-o", "StrictHostKeyChecking=no", "-P", MAIN_PORT,
                     str(done_file), f"root@{MAIN_HOST}:{shlex.quote(remote_path)}"],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                dt_up = time.time() - t1
                done_file.unlink(missing_ok=True)
                print(f"[{idx:02d}/{total}] OK {rel_path} ({mb:.0f} MB | dl {mb/max(dt,0.1):.1f} MB/s | push {mb/max(dt_up,0.1):.1f} MB/s)", flush=True)
                return (rel_path, True, "OK")
            last_err = "empty gdown output"
        except Exception as e:
            last_err = str(e)
        tmp_file.unlink(missing_ok=True)
        done_file.unlink(missing_ok=True)
        if attempt < 3:
            time.sleep(4 * attempt)
    print(f"[{idx:02d}/{total}] FAIL {rel_path}: {last_err[:140]}", flush=True)
    return (rel_path, False, last_err[:140])

ok = 0
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
    futs = [pool.submit(run_one, i, len(items), it["id"], it["path"]) for i, it in enumerate(items, 1)]
    for fut in concurrent.futures.as_completed(futs):
        _, is_ok, _ = fut.result()
        if is_ok:
            ok += 1
print(f"SHARD_DONE {ok}/{len(items)}", flush=True)
'''


def wait_for_ssh(inst_id: int) -> tuple[str, str]:
    deadline = time.time() + 300
    while time.time() < deadline:
        raw = subprocess.check_output(["vastai", "show", "instance", str(inst_id), "--raw"]).decode()
        d = json.loads(raw)
        status = d.get("actual_status") or ""
        host = d.get("ssh_host") or ""
        port = str(d.get("ssh_port") or "")
        if status == "running" and host and port:
            res = subprocess.run(
                ["ssh", "-i", SSH_KEY, "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=5", "-p", port, f"root@{host}", "echo OK"],
                capture_output=True, text=True,
            )
            if res.returncode == 0 and "OK" in res.stdout:
                print(f"[helper {inst_id}] SSH ready at {host}:{port}", flush=True)
                return host, port
        time.sleep(4)
    raise RuntimeError(f"Helper {inst_id} did not reach SSH in time")


def destroy_helper(inst_id: int) -> None:
    subprocess.run(["vastai", "destroy", "instance", str(inst_id)], input="y\n", text=True, capture_output=True)
    print(f"[helper {inst_id}] Destroyed.", flush=True)


def run_helper(inst_id: int, shard: list[dict]) -> tuple[int, int]:
    try:
        host, port = wait_for_ssh(inst_id)
        shard_tmp = Path(f"/tmp/shard_{inst_id}.json")
        worker_tmp = Path(f"/tmp/worker_{inst_id}.py")
        shard_tmp.write_text(json.dumps(shard))
        worker_tmp.write_text(REMOTE_WORKER_SCRIPT)

        for local, remote in [(shard_tmp, "/tmp/shard.json"), (worker_tmp, "/tmp/worker.py"), (Path(SSH_KEY), "/tmp/vast_key")]:
            subprocess.run(
                ["scp", "-i", SSH_KEY, "-o", "StrictHostKeyChecking=no", "-P", port, str(local), f"root@{host}:{remote}"],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )

        print(f"[helper {inst_id}] Installing gdown + starting {len(shard)} episodes...", flush=True)
        proc = subprocess.Popen(
            ["ssh", "-i", SSH_KEY, "-o", "StrictHostKeyChecking=no", "-p", port, f"root@{host}",
             f"pip install -q gdown && python3 -u /tmp/worker.py {MAIN_HOST} {MAIN_PORT}"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        ok_count = 0
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip()
            if line and "Welcome to vast.ai" not in line and "Have fun!" not in line:
                print(f"[helper {inst_id}] {line}", flush=True)
                if line.startswith("SHARD_DONE "):
                    ok_count = int(line.split()[1].split("/")[0])
        proc.wait()
        return ok_count, len(shard)
    finally:
        destroy_helper(inst_id)


def main() -> int:
    # 1. Get existing MKVs on main volume
    existing_out = subprocess.check_output(
        ["ssh", "-i", SSH_KEY, "-o", "StrictHostKeyChecking=no", "-p", MAIN_PORT, f"root@{MAIN_HOST}",
         "cd /workspace/vol/boondocks_2160p && find . -name '*.mkv' -size +50M"],
        text=True,
    )
    existing = {line.strip().lstrip("./") for line in existing_out.splitlines() if line.strip()}
    print(f"Already on main volume: {len(existing)} MKVs", flush=True)

    # 2. List all 55 target files from Drive
    all_files = gdown.download_folder(DRIVE_URL, skip_download=True, quiet=True)
    targets = [
        {"id": f.id, "path": f.path}
        for f in sorted(all_files, key=lambda x: x.path)
        if "/" in f.path and "2160p" in f.path.split("/")[0] and f.path not in existing
    ]
    print(f"Remaining to download: {len(targets)} episodes across {len(HELPER_IDS)} helper IPs", flush=True)
    if not targets:
        return 0

    shards = [targets[i::len(HELPER_IDS)] for i in range(len(HELPER_IDS))]
    total_ok = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(HELPER_IDS)) as pool:
        futs = [pool.submit(run_helper, hid, sh) for hid, sh in zip(HELPER_IDS, shards)]
        for fut in concurrent.futures.as_completed(futs):
            try:
                ok, n = fut.result()
                total_ok += ok
            except Exception as e:
                print(f"Helper error (continuing): {e}", flush=True)

    print(f"\nHelpers finished: {total_ok}/{len(targets)} new episodes pushed to /workspace/vol", flush=True)

    # 3. Extract 48 kHz lossless FLAC + SRT for all MKVs on main box
    print("Extracting lossless 48 kHz FLAC + SRTs on main box...", flush=True)
    subprocess.run(
        ["ssh", "-i", SSH_KEY, "-o", "StrictHostKeyChecking=no", "-p", MAIN_PORT, f"root@{MAIN_HOST}",
         "FFDIR=$(python3 -c \"import static_ffmpeg, os, shutil; static_ffmpeg.add_paths(); print(os.path.dirname(shutil.which('ffmpeg')))\"); "
         "export PATH=\"$FFDIR:$PATH\"; "
         "python3 -u -c '\n"
         "import concurrent.futures, subprocess\n"
         "from pathlib import Path\n"
         "mkv_root = Path(\"/workspace/vol/boondocks_2160p\")\n"
         "aud_root = Path(\"/workspace/vol/boondocks_audio\")\n"
         "mkvs = sorted(mkv_root.rglob(\"*.mkv\"))\n"
         "def ext(p):\n"
         "    rel = p.relative_to(mkv_root)\n"
         "    out_dir = aud_root / rel.parent\n"
         "    out_dir.mkdir(parents=True, exist_ok=True)\n"
         "    flac = out_dir / (rel.stem + \".flac\")\n"
         "    srt = out_dir / (rel.stem + \".srt\")\n"
         "    if not (flac.exists() and flac.stat().st_size > 1_000_000):\n"
         "        probe = subprocess.run([\"ffprobe\",\"-v\",\"error\",\"-select_streams\",\"a:0\",\"-show_entries\",\"stream=codec_name\",\"-of\",\"csv=p=0\",str(p)], capture_output=True, text=True)\n"
         "        codec = probe.stdout.strip().splitlines()[0] if probe.stdout.strip() else \"\"\n"
         "        acodec = \"copy\" if codec == \"flac\" else \"flac\"\n"
         "        subprocess.run([\"ffmpeg\",\"-v\",\"error\",\"-y\",\"-i\",str(p),\"-map\",\"0:a:0\",\"-c:a\",acodec,str(flac)], check=True)\n"
         "    if not srt.exists():\n"
         "        subprocess.run([\"ffmpeg\",\"-v\",\"error\",\"-y\",\"-i\",str(p),\"-map\",\"0:s:0\",str(srt)], capture_output=True)\n"
         "    return rel.name\n"
         "with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:\n"
         "    done = list(pool.map(ext, mkvs))\n"
         "print(f\"EXTRACTED_ALL: {len(done)} episodes\", flush=True)\n"
         "' && df -h /workspace/vol && echo \"MKVs: $(find /workspace/vol/boondocks_2160p -name '*.mkv' | wc -l) | FLACs: $(find /workspace/vol/boondocks_audio -name '*.flac' | wc -l) | SRTs: $(find /workspace/vol/boondocks_audio -name '*.srt' | wc -l)\""],
        check=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
