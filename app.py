import array
import difflib
import hashlib
import io
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st
from pydub import AudioSegment

MAX_UPLOAD_MB = 50
PROJECT_CODE = 'CDS-331-FP'
PROJECT_TITLE = 'AI-Powered Audio Forensics Investigation System'
INSTITUTE = "K.K. Wagh Arts, Commerce, Science & Computer Science College, Nashik (SPPU)"
AUTHORS = ['Jagruti Dagu Gaikwad (14)', 'Nikita Ashok Limbale (30)']

st.set_page_config(page_title='Audio Forensic System', page_icon='🎧', layout='wide')


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def size_text(n):
    v = float(n)
    for u in ('B', 'KB', 'MB', 'GB'):
        if v < 1024 or u == 'GB':
            return f'{v:.2f} {u}'
        v /= 1024


def audit(event, details=''):
    st.session_state.setdefault('audit', []).append({
        'timestamp_utc': now(),
        'event': event,
        'details': details,
    })


def load_audio(data, name):
    ext = Path(name).suffix.lower().lstrip('.')
    if ext not in ('wav', 'mp3'):
        raise ValueError('Only MP3 and WAV are supported.')
    return AudioSegment.from_file(io.BytesIO(data), format=ext)


def wav_bytes(audio):
    out = io.BytesIO()
    audio.export(out, format='wav')
    return out.getvalue()


@st.cache_resource
def load_whisper_model(model_size='tiny'):
    from faster_whisper import WhisperModel
    return WhisperModel(model_size, device='cpu', compute_type='int8')


def transcribe_marathi(audio_bytes, file_suffix='.wav', model_size='tiny'):
    model = load_whisper_model(model_size)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=file_suffix, delete=False) as temp_audio:
            temp_audio.write(audio_bytes)
            temp_path = temp_audio.name
        marathi_prompt = 'हे संभाषण पूर्णपणे शुद्ध मराठी भाषेत आणि देवनागरी लिपीत आहे.'
        segments, info = model.transcribe(
            temp_path,
            language='mr',
            task='transcribe',
            initial_prompt=marathi_prompt,
            beam_size=5,
            temperature=0.0,
            condition_on_previous_text=False,
            repetition_penalty=1.1,
            no_repeat_ngram_size=3,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=500),
        )
        results = list(segments)
        transcript = '\n'.join(seg.text.strip() for seg in results if seg.text.strip())
        timestamp_rows = [
            {
                'Start (s)': round(seg.start, 2),
                'End (s)': round(seg.end, 2),
                'Text': seg.text.strip(),
            }
            for seg in results
            if seg.text.strip()
        ]
        return transcript, timestamp_rows, info.language
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


def screen_audio(audio):
    mono = audio.set_channels(1).set_sample_width(2)
    samples = array.array('h')
    samples.frombytes(mono.raw_data)
    if sys.byteorder != 'little':
        samples.byteswap()
    if not samples:
        raise ValueError('No decoded samples.')
    sr = mono.frame_rate
    total = len(samples)
    chunks = []
    for start in range(0, total, max(1, sr)):
        seg = samples[start:min(start + sr, total)]
        rms = (sum(float(x) * float(x) for x in seg) / len(seg)) ** 0.5
        peak = max(abs(int(x)) for x in seg)
        chunks.append({
            'Start (s)': round(start / sr, 2),
            'End (s)': round((start + len(seg)) / sr, 2),
            'RMS': round(rms, 2),
            'Peak': peak,
            'Near-silent': rms < 35,
            'Possible clipping': peak >= 32760,
        })
    changes = []
    for i in range(1, len(chunks)):
        a, b = chunks[i - 1]['RMS'], chunks[i]['RMS']
        if max(a, b) > 100 and max(a, b) / max(min(a, b), 1) >= 8:
            changes.append({
                'Time (s)': chunks[i]['Start (s)'],
                'Previous RMS': a,
                'Current RMS': b,
                'Indicator': 'Abrupt level change',
            })
    clipped = sum(abs(int(x)) >= 32760 for x in samples)
    summary = {
        'Duration (seconds)': round(len(mono) / 1000, 3),
        'Sample rate (Hz)': sr,
        'Peak amplitude (16-bit)': max(abs(int(x)) for x in samples),
        'Overall RMS': round((sum(float(x) * float(x) for x in samples) / total) ** 0.5, 2),
        'Near-full-scale samples': clipped,
        'Near-silent windows': sum(x['Near-silent'] for x in chunks),
        'Windows with possible clipping': sum(x['Possible clipping'] for x in chunks),
        'Abrupt level-change indicators': len(changes),
        'Caution': 'Basic signal screening only; these indicators do not prove tampering.',
    }
    return summary, chunks, changes


st.title('🎧 AI-Powered Audio Forensic Investigation System')
st.caption('Educational prototype. Preserve the original evidence and treat automated findings as review leads.')

up = st.file_uploader(
    'Upload original audio evidence (MP3 or WAV; maximum 50 MB)',
    type=['mp3', 'wav'],
    help='50 MB is a maximum, not a minimum. A 4 MB file is accepted.',
)
if up is None:
    st.info('Upload an MP3 or WAV file to begin. A 4 MB file is valid.')
    st.markdown('**Modules:** evidence hash and metadata • transcript comparison • signal screening • dynamic workflow graph • edit simulator • optional AI transcription and speaker diarization • audit log and case report')
    st.stop()

data = up.getvalue()
name = up.name
digest = sha(data)
if not data:
    st.error('The selected file is empty.')
    st.stop()
if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
    st.error('File exceeds 50 MB.')
    st.stop()

if st.session_state.get('evidence_hash') != digest:
    st.session_state.evidence_hash = digest
    for k in [
        'screen', 'chunks', 'changes', 'diffs', 'ta_saved', 'tb_saved',
        'transcript', 'segments', 'transcript_language', 'speakers',
        'edited', 'edited_name', 'edited_duration', 'edit_desc',
    ]:
        st.session_state.pop(k, None)
    st.session_state.audit = []
    audit('Evidence uploaded', f'{name}; {len(data)} bytes; SHA-256={digest}')

try:
    audio = load_audio(data, name)
except Exception as e:
    st.error('Upload succeeded, but audio decoding failed. For MP3, make sure FFmpeg is installed and its bin folder is on PATH. Try WAV to test the app.')
    st.code(str(e))
    st.stop()

if len(audio) == 0:
    st.error('Audio duration is zero.')
    st.stop()

st.success(f'Loaded {name} ({size_text(len(data))})')

tabs = st.tabs([
    'Evidence Details', 'Disagreement Radar', 'Audio Screening',
    'Relationship Graph', 'Edit Simulator', 'AI & Speakers', 'Audit & Report',
])

with tabs[0]:
    a, b = st.columns(2)
    with a:
        st.write('**File:**', name)
        st.write('**Size:**', size_text(len(data)))
        st.write('**Format:**', Path(name).suffix.upper())
        st.write('**Duration:**', f'{len(audio) / 1000:.2f} seconds')
        st.write('**Channels:**', audio.channels)
        st.write('**Sample rate:**', f'{audio.frame_rate} Hz')
    with b:
        st.write('**SHA-256**')
        st.code(digest)
        st.caption('Hash identifies these exact bytes; it does not independently prove authenticity.')
    mime = 'audio/mpeg' if name.lower().endswith('.mp3') else 'audio/wav'
    st.audio(data, format=mime)
    st.download_button('Download original uploaded bytes', data, file_name=name, mime=mime, key='original_dl')

with tabs[1]:
    st.subheader('Forensic Disagreement Radar')
    st.write('Compare two transcript versions; this does not determine which is correct.')
    ta = st.text_area('Transcript A', height=130, key='ta')
    tb = st.text_area('Transcript B', height=130, key='tb')
    if st.button('Compare transcripts'):
        if not ta.strip() or not tb.strip():
            st.warning('Enter both transcripts.')
        else:
            wa, wb = ta.split(), tb.split()
            rows = []
            for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=wa, b=wb).get_opcodes():
                if tag != 'equal':
                    rows.append({
                        'Change': tag.upper(),
                        'Transcript A': ' '.join(wa[i1:i2]) or '—',
                        'Transcript B': ' '.join(wb[j1:j2]) or '—',
                    })
            st.session_state.diffs = rows
            st.session_state.ta_saved = ta
            st.session_state.tb_saved = tb
            audit('Transcript comparison', f'{len(rows)} difference group(s)')
    if 'diffs' in st.session_state:
        st.metric('Difference groups', len(st.session_state.diffs))
        if st.session_state.diffs:
            st.dataframe(st.session_state.diffs, width='stretch', hide_index=True)
        else:
            st.success('No word-level differences found.')
        st.caption('Differences are review leads, not proof of manipulation.')

with tabs[2]:
    st.subheader('Audio anomaly screening')
    st.write('Checks one-second windows for near-silence, clipping, and abrupt loudness changes.')
    st.warning('This is basic signal-level screening, not a validated tampering detector. Natural pauses and recording settings can cause similar indicators.')
    if st.button('Run basic audio screening'):
        try:
            s, c, ch = screen_audio(audio)
            st.session_state.screen = s
            st.session_state.chunks = c
            st.session_state.changes = ch
            audit('Audio screening completed', f'{len(c)} windows')
        except Exception as e:
            st.error('Screening failed.')
            st.code(str(e))
    if 'screen' in st.session_state:
        st.json(st.session_state.screen)
        st.dataframe(st.session_state.chunks, width='stretch', hide_index=True)
        if st.session_state.changes:
            st.write('Abrupt level-change indicators')
            st.dataframe(st.session_state.changes, width='stretch', hide_index=True)

with tabs[3]:
    st.subheader('Dynamic evidence relationship graph')
    nodes = ['Original audio evidence']
    edges = []
    for key, label in [
        ('screen', 'Audio screening'),
        ('diffs', 'Transcript comparison'),
        ('transcript', 'AI transcript'),
        ('speakers', 'Speaker diarization'),
        ('edited', 'Edited working copy'),
    ]:
        if key in st.session_state:
            nodes.append(label)
            edges.append(('Original audio evidence', label))
    lines = ['digraph Evidence {', 'graph [rankdir=LR];', 'node [shape=box, style="rounded,filled", fillcolor="#E8F0FE"];']
    for n in nodes:
        lines.append(f'"{n}";')
    for a, b in edges:
        lines.append(f'"{a}" -> "{b}";')
    lines.append('}')
    st.graphviz_chart('\n'.join(lines), width='stretch')
    st.caption('Edges show which analyses were run, not causal links or proof of speaker identity.')

with tabs[4]:
    st.subheader('Audio Edit Impact Simulator')
    st.warning('Creates a separate WAV working copy; the original uploaded bytes are never overwritten.')
    duration = len(audio) / 1000
    mode = st.radio('Edit type', ['Cut a segment', 'Insert silence'], horizontal=True)
    if mode == 'Cut a segment':
        start = st.number_input('Cut start (seconds)', min_value=0.0, max_value=float(duration), value=0.0, step=0.5)
        end = st.number_input('Cut end (seconds)', min_value=0.0, max_value=float(duration), value=float(min(1.5, duration)), step=0.5)
        if st.button('Create cut working copy'):
            if end <= start or start >= duration:
                st.error('Choose a valid segment with end greater than start.')
            else:
                edited = audio[:int(start * 1000)] + audio[int(end * 1000):]
                st.session_state.edited = wav_bytes(edited)
                st.session_state.edited_name = 'edited_cut_working_copy.wav'
                st.session_state.edited_duration = len(edited) / 1000
                st.session_state.edit_desc = f'Cut from {start:.2f}s to {end:.2f}s'
                audit('Edited working copy created', st.session_state.edit_desc)
    else:
        pos = st.number_input('Insertion position (seconds)', min_value=0.0, max_value=float(duration), value=0.0, step=0.5)
        secs = st.number_input('Silence length (seconds)', min_value=0.1, max_value=60.0, value=1.0, step=0.5)
        if st.button('Insert silence and create copy'):
            silence = AudioSegment.silent(duration=int(secs * 1000), frame_rate=audio.frame_rate).set_channels(audio.channels).set_sample_width(audio.sample_width)
            edited = audio[:int(pos * 1000)] + silence + audio[int(pos * 1000):]
            st.session_state.edited = wav_bytes(edited)
            st.session_state.edited_name = 'edited_silence_working_copy.wav'
            st.session_state.edited_duration = len(edited) / 1000
            st.session_state.edit_desc = f'Inserted {secs:.2f}s silence at {pos:.2f}s'
            audit('Edited working copy created', st.session_state.edit_desc)
    if 'edited' in st.session_state:
        st.success(st.session_state.edit_desc)
        st.write(f'Edited duration: {st.session_state.edited_duration:.2f}s')
        st.write('Edited-copy SHA-256')
        st.code(sha(st.session_state.edited))
        st.audio(st.session_state.edited, format='audio/wav')
        st.download_button('Download edited WAV copy', st.session_state.edited, file_name=st.session_state.edited_name, mime='audio/wav', key='edited_dl')

with tabs[5]:
    st.subheader('Optional AI transcription')
    st.caption('Whisper small runs locally on CPU/int8 and is configured for Marathi. First run downloads the model; it needs more RAM and may run slowly on a 4 GB laptop. If your computer freezes or runs out of memory, change "small" to "tiny" in load_whisper_model().')
    if st.button('Transcribe Marathi with Whisper small'):
        try:
            with st.spinner('Loading model and transcribing...'):
                transcript, timestamp_rows, detected_language = transcribe_marathi(
                    data,
                    file_suffix=Path(name).suffix or '.wav',
                    model_size='small',
                )
            st.session_state.transcript = transcript
            st.session_state.segments = timestamp_rows
            st.session_state.transcript_language = detected_language
            audit('AI transcription completed', f'Language {detected_language}')
            st.success(f'Transcription complete. Language: {detected_language}')
        except ImportError:
            st.error('Install optional package: python -m pip install faster-whisper')
        except Exception as e:
            st.error('Transcription failed.')
            st.code(str(e))
    if 'transcript' in st.session_state:
        st.text_area('Marathi transcript — review carefully', value=st.session_state.transcript, height=250)
        if st.session_state.segments:
            st.dataframe(st.session_state.segments, width='stretch')
        else:
            st.warning('No speech was detected. Check the audio.')
        st.download_button('Download AI transcript', st.session_state.transcript.encode(), file_name='ai_transcript.txt', key='transcript_dl')

    st.divider()
    st.subheader('Optional speaker diarization')
    st.write('Estimates who spoke when. This heavyweight optional model may need model access and a Hugging Face token. On a 4 GB RAM PC it may not run reliably.')
    token = st.text_input('Hugging Face access token (optional; used only for this session)', type='password')
    if st.button('Run optional speaker diarization'):
        if not token.strip():
            st.warning('Enter a Hugging Face token with access to the required model.')
        else:
            try:
                from pyannote.audio import Pipeline
                with st.spinner('Loading diarization model...'):
                    pipeline = Pipeline.from_pretrained('pyannote/speaker-diarization-3.1', token=token.strip())
                    with tempfile.NamedTemporaryFile(suffix=Path(name).suffix or '.wav', delete=False) as f:
                        f.write(data)
                        temp = f.name
                    try:
                        result = pipeline(temp)
                    finally:
                        try:
                            os.remove(temp)
                        except OSError:
                            pass
                diar = getattr(result, 'speaker_diarization', result)
                rows = [
                    {
                        'Start (s)': round(seg.start, 2),
                        'End (s)': round(seg.end, 2),
                        'Speaker label': str(speaker),
                    }
                    for seg, _, speaker in diar.itertracks(yield_label=True)
                ]
                st.session_state.speakers = rows
                audit('Speaker diarization completed', f'{len(rows)} segments')
                st.success('Diarization complete. Speaker labels are estimates, not real-world identities.')
            except ImportError:
                st.error('Optional package missing. See README.txt before installing pyannote.audio and a compatible PyTorch version.')
            except Exception as e:
                st.error('Diarization failed. Check token/model access, internet, and package compatibility.')
                st.code(str(e))
    if 'speakers' in st.session_state:
        st.dataframe(st.session_state.speakers, width='stretch', hide_index=True)

with tabs[6]:
    st.subheader('Audit log and case report')
    st.caption('Audit entries are session-only and are not tamper-proof or persistent.')
    log = st.session_state.get('audit', [])
    st.dataframe(log, width='stretch', hide_index=True)
    st.download_button('Download audit log (JSON)', json.dumps(log, indent=2).encode(), file_name='audit_log.json', mime='application/json', key='audit_dl')
    edited_bytes = st.session_state.get('edited')
    report = {
        'report_title': PROJECT_TITLE,
        'course_code': PROJECT_CODE,
        'institute': INSTITUTE,
        'submitted_by': AUTHORS,
        'generated_utc': now(),
        'evidence': {
            'filename': name,
            'size_bytes': len(data),
            'sha256': digest,
            'format': Path(name).suffix.lower().lstrip('.'),
            'duration_seconds': round(len(audio) / 1000, 3),
            'channels': audio.channels,
            'sample_rate_hz': audio.frame_rate,
        },
        'transcript_comparison': {
            'transcript_a': st.session_state.get('ta_saved'),
            'transcript_b': st.session_state.get('tb_saved'),
            'difference_groups': st.session_state.get('diffs'),
        },
        'audio_screening': st.session_state.get('screen'),
        'edit_simulator': {
            'description': st.session_state.get('edit_desc'),
            'filename': st.session_state.get('edited_name'),
            'duration_seconds': st.session_state.get('edited_duration'),
            'sha256': sha(edited_bytes) if edited_bytes else None,
        },
        'ai_transcription': {
            'language': st.session_state.get('transcript_language'),
            'transcript': st.session_state.get('transcript'),
            'segments': st.session_state.get('segments'),
        },
        'speaker_diarization': st.session_state.get('speakers'),
        'audit_log': log,
        'limitations': [
            'Educational prototype, not a validated forensic suite.',
            'Hash does not prove authenticity.',
            'Signal indicators and transcript differences are not proof of tampering.',
            'Audit log is session-only.',
            'Speaker labels are model estimates.',
        ],
    }
    st.download_button(
        'Download case report (JSON)',
        json.dumps(report, indent=2, ensure_ascii=False).encode(),
        file_name='audio_forensic_case_report.json',
        mime='application/json',
        key='case_dl',
    )
    st.caption('For real investigations, maintain a documented chain of custody and use validated forensic procedures.')

st.divider()
st.caption('Educational prototype only. Human review is required for all findings.')