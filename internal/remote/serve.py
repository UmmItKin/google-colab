import os
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request

LLAMA_DIR = '/content/llama'
MODEL_DIR = '/content/models'
DRIVE_DIR = '/content/drive/MyDrive/colab-llm'
PORT = '18080'
TAG = 'b13171'
DEFAULT_MODEL_URL = 'https://huggingface.co/DavidAU/Qwen3.5-9B-The-Defiant-Fable-Uncensored-Heretic-NEO-IMATRIX-MAX-MTP-GGUF/resolve/main/Qwen3.5-9B-The-Defiant-Fable-Uncnr-Heretic-plusIQ-TOOLS-NEO-MAX-MTP-Q6_K.gguf'

MODEL_URL = os.environ.get('LLM_MODEL_URL') or DEFAULT_MODEL_URL
MODEL_FILE = os.path.basename(urllib.parse.urlparse(MODEL_URL).path) or 'model.gguf'
MODEL_ALIAS = os.environ.get('LLM_ALIAS') or 'defiant-fable'
MODEL_CTX = os.environ.get('LLM_CTX') or '65536'
MODEL_PATH = f'{MODEL_DIR}/{MODEL_FILE}'
DRIVE_MODEL = f'{DRIVE_DIR}/models/{MODEL_FILE}'


def emit(pct, msg):
    print(f'BAR|{pct}|{msg}', flush=True)


def die_remote(msg):
    print(f'ERR|{msg}', flush=True)
    sys.exit(1)


def remote_size(url):
    try:
        req = urllib.request.Request(url, method='HEAD')
        with urllib.request.urlopen(req, timeout=15) as r:
            return int(r.headers.get('Content-Length') or 0)
    except Exception:
        return 0


def copy_with_bar(src, dst, base_pct, span, label):
    part = f'{dst}.part'
    total = os.path.getsize(src) or 1
    cp = subprocess.Popen(['cp', '-f', src, part], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    while cp.poll() is None:
        cur = os.path.getsize(part) if os.path.exists(part) else 0
        emit(base_pct + int(span * min(cur, total) / total), f'{label} {cur / (1024**3):.2f} / {total / (1024**3):.2f} GiB')
        time.sleep(1)
    if cp.returncode != 0:
        die_remote(cp.stderr.read().decode('utf-8', 'replace')[-400:])
    os.rename(part, dst)


os.makedirs(LLAMA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
use_drive = os.path.isdir('/content/drive/MyDrive')
if use_drive:
    os.makedirs(f'{DRIVE_DIR}/llama', exist_ok=True)
    os.makedirs(f'{DRIVE_DIR}/models', exist_ok=True)

if not os.access(f'{LLAMA_DIR}/llama-server', os.X_OK):
    if use_drive and os.access(f'{DRIVE_DIR}/llama/llama-server', os.X_OK):
        emit(12, 'Copying llama-server from Google Drive...')
        shutil.copytree(f'{DRIVE_DIR}/llama', LLAMA_DIR, dirs_exist_ok=True)
    else:
        emit(12, 'Downloading llama-server (CUDA 12.8)...')
        for pkg in (f'llama-{TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz', f'cudart-llama-{TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz'):
            r = subprocess.run(
                f'curl -fsSL "https://github.com/ggml-org/llama.cpp/releases/download/{TAG}/{pkg}" | tar -xz -C "{LLAMA_DIR}" --strip-components=1',
                shell=True,
            )
            if r.returncode != 0:
                die_remote(f'Failed to download {pkg}')
        if use_drive:
            shutil.copytree(LLAMA_DIR, f'{DRIVE_DIR}/llama', dirs_exist_ok=True)

ssh_mode = os.environ.get('SSH_MODE') == '1'
if not ssh_mode and subprocess.call(['which', 'cloudflared'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) != 0:
    if use_drive and os.access(f'{DRIVE_DIR}/cloudflared', os.X_OK):
        shutil.copy2(f'{DRIVE_DIR}/cloudflared', '/usr/local/bin/cloudflared')
    else:
        emit(18, 'Downloading cloudflared...')
        if subprocess.call(['curl', '-fsSL', 'https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64', '-o', '/usr/local/bin/cloudflared']) != 0:
            die_remote('Failed to download cloudflared')
        os.chmod('/usr/local/bin/cloudflared', 0o755)
        if use_drive:
            shutil.copy2('/usr/local/bin/cloudflared', f'{DRIVE_DIR}/cloudflared')

expected_bytes = remote_size(MODEL_URL)
if not os.path.exists(MODEL_PATH):
    if use_drive and os.path.exists(DRIVE_MODEL) and os.path.getsize(DRIVE_MODEL) >= expected_bytes > 0:
        copy_with_bar(DRIVE_MODEL, MODEL_PATH, 20, 65, 'Copying model from Drive')
    else:
        part = f'{MODEL_PATH}.part'
        dl = subprocess.Popen(['curl', '-fsSL', '-C', '-', MODEL_URL, '-o', part], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        while dl.poll() is None:
            cur = os.path.getsize(part) if os.path.exists(part) else 0
            if expected_bytes > 0:
                pct = 20 + int(65 * min(cur, expected_bytes) / expected_bytes)
                emit(pct, f'Downloading {MODEL_FILE} ({cur / (1024**3):.2f} / {expected_bytes / (1024**3):.2f} GiB)')
            else:
                emit(45, f'Downloading {MODEL_FILE} ({cur / (1024**3):.2f} GiB)')
            time.sleep(1)
        if dl.returncode != 0:
            die_remote(dl.stderr.read().decode('utf-8', 'replace')[-400:])
        os.rename(part, MODEL_PATH)

if use_drive and (not os.path.exists(DRIVE_MODEL) or (expected_bytes > 0 and os.path.getsize(DRIVE_MODEL) < expected_bytes)):
    copy_with_bar(MODEL_PATH, DRIVE_MODEL, 80, 5, 'Backing up model to Drive')

emit(86, f'Starting llama-server ({MODEL_ALIAS}, ctx {MODEL_CTX})...')
for pat in ('[l]lama-server', '[c]loudflared tunnel'):
    subprocess.call(['pkill', '-f', pat])
time.sleep(1)

env = dict(os.environ, LD_LIBRARY_PATH=f'{LLAMA_DIR}:' + os.environ.get('LD_LIBRARY_PATH', ''))
srv_log = open('/tmp/llama-server.log', 'wb')
cmd = [
    f'{LLAMA_DIR}/llama-server', '-m', MODEL_PATH,
    '--alias', MODEL_ALIAS, '--jinja',
    '--host', '127.0.0.1', '--port', PORT,
    '-c', MODEL_CTX, '-ctk', 'q8_0', '-ctv', 'q8_0',
    '-ngl', '99', '-fa', 'on', '--no-warmup',
    '--temp', '0.6', '--repeat-penalty', '1.0',
]
if os.environ.get('LLAMA_API_KEY'):
    cmd += ['--api-key', os.environ['LLAMA_API_KEY']]
srv = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=srv_log, stderr=subprocess.STDOUT, start_new_session=True)

for i in range(150):
    try:
        urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health', timeout=2).read()
        break
    except Exception:
        if srv.poll() is not None:
            die_remote(open('/tmp/llama-server.log', 'rb').read().decode('utf-8', 'replace')[-800:])
        emit(86 + min(8, i // 2), f'Loading model onto GPU ({i*2}s)...')
        time.sleep(2)
else:
    die_remote('Timed out waiting for llama-server /health')

if ssh_mode:
    emit(99, 'Opening SSH port forward...')
else:
    emit(95, 'Connecting cloudflared tunnel...')
    cf_log = open('/tmp/cf.log', 'wb')
    cf = subprocess.Popen(
        ['/usr/local/bin/cloudflared', 'tunnel', '--no-autoupdate', 'run', '--token', os.environ['CLOUDFLARE_TUNNEL_TOKEN']],
        stdin=subprocess.DEVNULL, stdout=cf_log, stderr=subprocess.STDOUT, start_new_session=True,
    )
    for i in range(30):
        if cf.poll() is not None:
            die_remote(open('/tmp/cf.log', 'rb').read().decode('utf-8', 'replace')[-600:])
        data = open('/tmp/cf.log', 'rb').read().decode('utf-8', 'replace') if os.path.exists('/tmp/cf.log') else ''
        if 'Registered tunnel connection' in data:
            break
        emit(95 + min(4, i // 3), 'Registering Cloudflare edge tunnel...')
        time.sleep(1)
    else:
        die_remote('Timed out waiting for cloudflared tunnel registration')

    emit(99, 'Verifying public HTTPS endpoint...')
