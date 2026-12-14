import base64
import gc
import glob
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request

LLAMA_DIR = '/content/llama'
MODEL_DIR = '/content/models'
PORT = '18081'
TAG = 'b13171'
BASE_HF = 'https://huggingface.co/DavidAU/Qwen3.5-9B-The-Defiant-Fable-Uncensored-Heretic-NEO-IMATRIX-MAX-MTP-GGUF/resolve/main'
DEFAULT_MODEL_URL = f'{BASE_HF}/Qwen3.5-9B-The-Defiant-Fable-Uncnr-Heretic-NEO-MAX-Q4_K_M.gguf'
DEFAULT_MMPROJ_URL = f'{BASE_HF}/mmproj-F16.gguf'

MODEL_URL = os.environ.get('VIDEO_MODEL_URL') or DEFAULT_MODEL_URL
MMPROJ_URL = os.environ.get('VIDEO_MMPROJ_URL') or DEFAULT_MMPROJ_URL
WHISPER_MODEL = os.environ.get('WHISPER_MODEL') or 'turbo'
VIDEO_LANG = os.environ.get('VIDEO_LANG') or 'Traditional Chinese (繁體中文)'

MODEL_FILE = os.path.basename(urllib.parse.urlparse(MODEL_URL).path) or 'vision-model.gguf'
MMPROJ_FILE = os.path.basename(urllib.parse.urlparse(MMPROJ_URL).path) or 'mmproj.gguf'
MODEL_PATH = f'{MODEL_DIR}/{MODEL_FILE}'
MMPROJ_PATH = f'{MODEL_DIR}/{MMPROJ_FILE}'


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


def pip_install(pkgs):
    if subprocess.call(['which', 'uv'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0:
        cmd = ['uv', 'pip', 'install', '--system', '-q', *pkgs]
    else:
        cmd = [sys.executable, '-m', 'pip', 'install', '-q', *pkgs]
    if subprocess.call(cmd) != 0:
        die_remote(f'Failed to install {" ".join(pkgs)}')


os.makedirs(LLAMA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

video_url = os.environ.get('VIDEO_URL', '')
if video_url:
    emit(14, 'Installing yt-dlp and downloading video...')
    pip_install(['yt-dlp'])
    for p in glob.glob('/content/input_video*'):
        os.remove(p)
    if subprocess.call(['yt-dlp', '-f', 'mp4/best', '-o', '/content/input_video.%(ext)s', video_url], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE) != 0:
        if subprocess.call(['curl', '-fsSL', video_url, '-o', '/content/input_video']) != 0:
            die_remote('Failed to download video URL')
    matches = sorted(glob.glob('/content/input_video*'))
    if not matches:
        die_remote('Downloaded video missing')
    video_path = matches[0]
else:
    vid_parts = sorted(glob.glob('/content/vid_part_*'))
    if vid_parts:
        emit(17, f'Assembling {len(vid_parts)} uploaded video chunks...')
        with open('/content/input_video', 'wb') as out_f:
            for vp in vid_parts:
                with open(vp, 'rb') as in_f:
                    shutil.copyfileobj(in_f, out_f, 4 * 1024 * 1024)
                os.remove(vp)
    video_path = '/content/input_video'

if subprocess.call(['which', 'ffmpeg'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) != 0:
    emit(16, 'Installing ffmpeg...')
    subprocess.check_call(['apt-get', 'update', '-qq'], stdout=subprocess.DEVNULL)
    subprocess.check_call(['apt-get', 'install', '-y', '-qq', 'ffmpeg'], stdout=subprocess.DEVNULL)

emit(18, 'Installing openai-whisper...')
pip_install(['openai-whisper'])

emit(22, f'Extracting audio & loading Whisper ({WHISPER_MODEL})...')
wav_path = '/tmp/audio.wav'
has_audio = (
    subprocess.call(['ffmpeg', '-y', '-i', video_path, '-vn', '-ac', '1', '-ar', '16000', wav_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0
    and os.path.exists(wav_path)
    and os.path.getsize(wav_path) > 1000
)

speech_lines = []
if has_audio:
    import numpy as np
    import torch
    import wave
    import whisper

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    wm = whisper.load_model(WHISPER_MODEL, device=device)
    with wave.open(wav_path, 'rb') as wf:
        audio_arr = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    emit(25, f'Transcribing speech (Whisper {WHISPER_MODEL} on {device})...')
    transcribe_kwargs = {'fp16': (device == 'cuda'), 'condition_on_previous_text': False}
    if 'chinese' in VIDEO_LANG.lower() or '繁體' in VIDEO_LANG or 'zh' in VIDEO_LANG.lower():
        transcribe_kwargs['initial_prompt'] = '以下是繁體中文的語音內容。'
    res = wm.transcribe(audio_arr, **transcribe_kwargs)
    for s in res.get('segments', []):
        m1, s1 = divmod(int(s['start']), 60)
        m2, s2 = divmod(int(s['end']), 60)
        speech_lines.append(f"[{m1:02d}:{s1:02d} - {m2:02d}:{s2:02d}] {s['text'].strip()}")
    del wm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
else:
    speech_lines.append('(No audio track detected)')

emit(32, 'Extracting video keyframes...')
frames_dir = '/tmp/frames'
shutil.rmtree(frames_dir, ignore_errors=True)
os.makedirs(frames_dir, exist_ok=True)
dur_out = subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'default=noprint_wrappers=1:nokey=1', video_path]).decode().strip()
duration = max(1.0, float(dur_out or 1.0))
step = max(4, int(duration // 16) or 1)
subprocess.check_call([
    'ffmpeg', '-y', '-i', video_path,
    '-vf', f"fps=1/{step},scale='min(1024,iw)':-2",
    '-frames:v', '16', '-q:v', '3', f'{frames_dir}/frame_%03d.jpg',
], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
frames = sorted(glob.glob(f'{frames_dir}/frame_*.jpg'))

if not os.access(f'{LLAMA_DIR}/llama-server', os.X_OK):
    emit(36, 'Downloading llama-server (CUDA 12.8)...')
    for pkg in (f'llama-{TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz', f'cudart-llama-{TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz'):
        r = subprocess.run(
            f'curl -fsSL "https://github.com/ggml-org/llama.cpp/releases/download/{TAG}/{pkg}" | tar -xz -C "{LLAMA_DIR}" --strip-components=1',
            shell=True,
        )
        if r.returncode != 0:
            die_remote(f'Failed to download {pkg}')

if not os.path.exists(MMPROJ_PATH):
    emit(40, f'Downloading {MMPROJ_FILE}...')
    if subprocess.call(['curl', '-fsSL', MMPROJ_URL, '-o', f'{MMPROJ_PATH}.part']) != 0:
        die_remote(f'Failed to download {MMPROJ_FILE}')
    os.rename(f'{MMPROJ_PATH}.part', MMPROJ_PATH)

expected_bytes = remote_size(MODEL_URL)
if not os.path.exists(MODEL_PATH):
    part = f'{MODEL_PATH}.part'
    dl = subprocess.Popen(['curl', '-fsSL', '-C', '-', MODEL_URL, '-o', part], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    while dl.poll() is None:
        cur = os.path.getsize(part) if os.path.exists(part) else 0
        if expected_bytes > 0:
            pct = 42 + int(36 * min(cur, expected_bytes) / expected_bytes)
            emit(pct, f'Downloading {MODEL_FILE} ({cur / (1024**3):.2f} / {expected_bytes / (1024**3):.2f} GiB)')
        else:
            emit(58, f'Downloading {MODEL_FILE} ({cur / (1024**3):.2f} GiB)')
        time.sleep(1)
    if dl.returncode != 0:
        die_remote(dl.stderr.read().decode('utf-8', 'replace')[-400:])
    os.rename(part, MODEL_PATH)

emit(80, 'Starting vision llama-server...')
subprocess.call(['pkill', '-f', f'--port {PORT}'])
time.sleep(1)
env = dict(os.environ, LD_LIBRARY_PATH=f'{LLAMA_DIR}:' + os.environ.get('LD_LIBRARY_PATH', ''))
srv_log = open('/tmp/llama-video.log', 'wb')
srv = subprocess.Popen([
    f'{LLAMA_DIR}/llama-server', '-m', MODEL_PATH, '--mmproj', MMPROJ_PATH,
    '--alias', 'vision', '--jinja',
    '--host', '127.0.0.1', '--port', PORT,
    '-c', '16384', '-ctk', 'q8_0', '-ctv', 'q8_0',
    '-ngl', '99', '-fa', 'on', '--no-warmup',
    '--temp', '0.3', '--repeat-penalty', '1.0',
], env=env, stdin=subprocess.DEVNULL, stdout=srv_log, stderr=subprocess.STDOUT, start_new_session=True)

try:
    for i in range(150):
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health', timeout=2).read()
            break
        except Exception:
            if srv.poll() is not None:
                die_remote(open('/tmp/llama-video.log', 'rb').read().decode('utf-8', 'replace')[-800:])
            emit(80 + min(6, i // 4), f'Loading vision model onto GPU ({i*2}s)...')
            time.sleep(2)
    else:
        die_remote('Timed out waiting for vision llama-server')

    def chat(messages, max_tokens=1024, base_pct=87, span=8, label='Analyzing'):
        req = urllib.request.Request(
            f'http://127.0.0.1:{PORT}/v1/chat/completions',
            data=json.dumps({
                'model': 'vision',
                'messages': messages,
                'max_tokens': max_tokens,
                'stream': True,
                'chat_template_kwargs': {'enable_thinking': False},
            }).encode(),
            headers={'Content-Type': 'application/json'},
        )
        out, reason = [], []
        toks, t0, last_emit = 0, time.monotonic(), 0.0
        with urllib.request.urlopen(req, timeout=180) as r:
            for raw in r:
                line = raw.decode('utf-8', 'replace').strip()
                if not line.startswith('data: '):
                    continue
                payload = line[6:]
                if payload == '[DONE]':
                    break
                delta = json.loads(payload)['choices'][0].get('delta', {})
                if delta.get('content'):
                    out.append(delta['content'])
                    toks += 1
                elif delta.get('reasoning_content'):
                    reason.append(delta['reasoning_content'])
                    toks += 1
                now = time.monotonic()
                if now - last_emit >= 0.8:
                    pct = base_pct + min(span, int(span * min(toks, max_tokens) / max(1, max_tokens // 2)))
                    emit(pct, f'{label} ({toks} tok, {int(now - t0)}s)...')
                    last_emit = now
        return ''.join(out).strip() or ''.join(reason).strip()

    visual_notes = []
    batch_size = 4
    total_batches = max(1, (len(frames) + batch_size - 1) // batch_size)
    for b_idx in range(0, len(frames), batch_size):
        chunk = frames[b_idx:b_idx + batch_size]
        idx_num = b_idx // batch_size + 1
        b_pct = 86 + int(9 * (idx_num - 1) / total_batches)
        b_span = max(1, 9 // total_batches)
        emit(b_pct, f'Reading video frames ({idx_num}/{total_batches})...')
        content = [{
            'type': 'text',
            'text': f'For each frame (every ~{step}s starting at frame #{b_idx+1}), transcribe ALL visible on-screen text (OCR) verbatim and briefly describe what is shown in {VIDEO_LANG}. Preserve original script/characters strictly. Include approximate timestamps [MM:SS].',
        }]
        for f_i, fp in enumerate(chunk):
            sec = (b_idx + f_i) * step
            mm, ss = divmod(sec, 60)
            content.append({'type': 'text', 'text': f'Frame at [{mm:02d}:{ss:02d}]:'})
            b64 = base64.b64encode(open(fp, 'rb').read()).decode()
            content.append({'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{b64}'}})
        visual_notes.append(chat([{'role': 'user', 'content': content}], max_tokens=1200, base_pct=b_pct, span=b_span, label=f'Reading frames ({idx_num}/{total_batches})'))

    emit(95, 'Analyzing transcript & notes...')
    speech_text = '\n'.join(speech_lines)
    visual_text = '\n\n'.join(visual_notes) if visual_notes else '(No frames extracted)'
    summary = chat(
        [{'role': 'user', 'content': f'Combine this spoken transcript and on-screen visual/OCR notes into a clear, accurate Markdown summary + key takeaways in {VIDEO_LANG}.\n\n## Speech\n{speech_text[:12000]}\n\n## Visual / OCR\n{visual_text[:12000]}'}],
        max_tokens=2000,
        base_pct=95,
        span=4,
        label='Analyzing transcript & notes',
    )

    with open('/content/video_transcript.txt', 'w', encoding='utf-8') as f:
        f.write(f'# Video Transcript & Visual Notes\n\n## Summary\n\n{summary}\n\n## On-Screen Text & Visuals\n\n{visual_text}\n\n## Spoken Transcript\n\n{speech_text}\n')
finally:
    srv.terminate()
    try:
        srv.wait(timeout=5)
    except Exception:
        srv.kill()

emit(99, 'Downloading transcript...')
