"""Runtime input/configuration checks; no model is constructed on import."""
import json
import math
from pathlib import Path

EMOTIONS = ('neutral', 'happy', 'sad', 'angry', 'fear', 'disgust', 'surprise')

def assert_saved_config(cfg, config_path):
    saved = json.loads(Path(config_path).read_text(encoding='utf-8'))
    current = json.loads(json.dumps(cfg, default=str))
    if current != saved:
        raise ValueError('CFG khác config.json. Chạy lại Cell 03 để lưu cấu hình trước khi chạy stage.')
    return saved

def available_emotions(checkpoint):
    import torch
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    trained = saved.get('trained_emotions')
    if trained is None:
        raise ValueError('Checkpoint thiếu trained_emotions; không tự giả định đã học đủ 7 lớp.')
    if not isinstance(trained, (list, tuple)) or any(e not in EMOTIONS for e in trained):
        raise ValueError('Checkpoint có trained_emotions không hợp lệ.')
    return tuple(e for e in EMOTIONS if e == 'neutral' or e in trained)

def validate_segments(segments, voices, allowed_emotions=None):
    if not isinstance(segments, list) or not segments:
        raise ValueError('Cần ít nhất một đoạn văn bản để sinh âm thanh.')
    allowed = set(EMOTIONS if allowed_emotions is None else allowed_emotions)
    result, identifiers, characters = [], set(), {}
    for row in segments:
        if not isinstance(row, dict): raise ValueError('Mỗi đoạn phải là một object.')
        identifier = row.get('id')
        if type(identifier) is not int or identifier < 0 or identifier in identifiers:
            raise ValueError('ID đoạn phải là số nguyên không âm và không trùng.')
        identifiers.add(identifier)
        text, character = row.get('text'), row.get('character')
        if not isinstance(text, str) or not text.strip(): raise ValueError('Văn bản trống.')
        if not isinstance(character, str) or not character.strip(): raise ValueError('Nhân vật trống.')
        voice, emotion = row.get('voice_id', 'male'), row.get('emotion')
        if voice not in voices: raise ValueError(f'Giọng không hợp lệ: {voice}')
        if emotion not in EMOTIONS: raise ValueError(f'Cảm xúc không hợp lệ: {emotion}')
        strength, pause = row.get('intensity'), row.get('pause_after', .25)
        for name, value, maximum in (('intensity', strength, 1.), ('pause_after', pause, 2.)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= maximum:
                raise ValueError(f'{name} không hợp lệ.')
        if emotion != 'neutral' and strength > 0 and emotion not in allowed:
            raise ValueError(f'Checkpoint chưa học {emotion}; hỗ trợ: {sorted(allowed)}')
        if character in characters and characters[character] != voice:
            raise ValueError(f'Nhân vật {character} đang có nhiều giọng khác nhau.')
        characters[character] = voice
        result.append({**row, 'voice_id':voice, 'intensity':0. if emotion=='neutral' else float(strength),
                       'pause_after':float(pause)})
    return result

def capture_generation_context(cfg, config_path, checkpoint, plan_path):
    from v4_common import digest
    from v4_product import inference_signature
    assert_saved_config(cfg, config_path)
    return {'inference_signature':inference_signature(cfg), 'checkpoint_hash':digest(checkpoint),
            'plan_hash':digest(plan_path), 'config_hash':digest(config_path)}

def publish_generation_context(context, cfg, config_path, checkpoint, plan_path, outdir):
    from v4_common import atomic_json, digest
    if capture_generation_context(cfg, config_path, checkpoint, plan_path) != context:
        raise ValueError('Cấu hình/checkpoint/kế hoạch đổi trong khi sinh audio.')
    outdir = Path(outdir)
    atomic_json(outdir/'generation_context.json', {**context,
        'audio_manifest_hash':digest(outdir/'generated.json'), 'run_hash':digest(outdir/'run.json')})

def require_generation_context(cfg, checkpoint, generated_path):
    from v4_common import digest
    from v4_product import inference_signature
    generated_path = Path(generated_path)
    path = generated_path.parent/'generation_context.json'
    if not path.is_file(): raise ValueError('Audio thiếu cấu hình sinh được xác minh; chạy lại Cell 18 trước khi ghi phiếu.')
    context = json.loads(path.read_text(encoding='utf-8'))
    if (context.get('inference_signature') != inference_signature(cfg) or
        context.get('checkpoint_hash') != digest(checkpoint) or
        context.get('audio_manifest_hash') != digest(generated_path) or
        context.get('plan_hash') != digest(generated_path.parent/'plan.json') or
        context.get('run_hash') != digest(generated_path.parent/'run.json')):
        raise ValueError('Audio/cấu hình sinh không còn khớp; sinh và nghe lại trước khi ghi phiếu.')
    return path
