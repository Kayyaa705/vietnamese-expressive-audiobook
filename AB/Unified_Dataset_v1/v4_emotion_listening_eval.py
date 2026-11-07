"""Local, blind emotion listening packets and honest descriptive summaries.

Only human-entered participant CSVs are observations.  The private survey root
contains the key and protocol; distribute each participant directory separately.
No speech generation, model modification, remote service, or fake ratings occur.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

VERSION = "emotion-listening-v1-20261007"
EMOTIONS = ("neutral", "happy", "sad", "angry", "fear", "disgust", "surprise", "unknown")
RATING_FIELDS = ("participant_id", "blind_id", "consent", "heard_emotion", "intensity_heard", "naturalness")
RANK_FIELDS = ("participant_id", "triplet_id", "consent", "rank_A", "rank_B", "rank_C")
TRIPLET_LEVELS = (0.25, 0.55, 1.0)


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _context(row):
    # Variant is deliberately omitted: a baseline and a zero-control FiLM sample
    # may be identical. Other controls and explicit context remain distinguishable.
    value = {"text": row.get("text", ""), "language": row.get("language", ""),
             "voice": row.get("voice_id", row.get("voice", row.get("voice_name", ""))),
             "condition_source": row.get("condition_source", ""),
             "reference_mode": row.get("reference_mode", ""), "seed": row.get("seed"),
             "checkpoint_hash": row.get("checkpoint_hash", ""),
             "context": row.get("context")}
    return value, hashlib.sha256(_json_bytes(value)).hexdigest()


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _write_csv(path, fields, rows):
    with Path(path).open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def _normalize_manifest(manifest_path):
    path = Path(manifest_path).resolve()
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, list):
        raise ValueError("Manifest must be a JSON list of case objects")
    checkpoint_by_run = defaultdict(set)
    for raw in data:
        if isinstance(raw, dict) and raw.get("run_key") and raw.get("checkpoint_hash"):
            checkpoint_by_run[str(raw["run_key"])].add(str(raw["checkpoint_hash"]))
    cases, excluded, seen = [], [], set()
    for index, raw in enumerate(data):
        if not isinstance(raw, dict):
            raise ValueError(f"Manifest row {index + 1} must be an object")
        row = dict(raw)
        context_provenance = {}
        # Failed attempts can omit output-only checkpoint metadata. The same
        # explicit run key is usable only if it names one checkpoint in this
        # manifest; record the inference instead of creating a second fake group.
        candidates = checkpoint_by_run.get(str(row.get("run_key", "")), set())
        if (str(row.get("status", "ok")).lower() not in ("ok", "success", "successful")
                and not row.get("checkpoint_hash") and len(candidates) == 1):
            row["checkpoint_hash"] = next(iter(candidates))
            context_provenance["checkpoint_hash"] = "inferred_from_unique_checkpoint_for_shared_manifest_run_key"
        case_id = str(row.get("case_id", "")).strip()
        if not case_id or case_id in seen:
            raise ValueError(f"Missing or duplicate case_id at manifest row {index + 1}: {case_id!r}")
        seen.add(case_id)
        emotion = str(row.get("emotion", "")).strip().lower()
        if emotion not in EMOTIONS[:-1]:
            raise ValueError(f"Unsupported true emotion for {case_id}: {emotion!r}")
        try:
            control = float(row.get("intensity", 0))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Nonnumeric intensity for {case_id}") from exc
        if not math.isfinite(control) or not 0 <= control <= 1:
            raise ValueError(f"Intensity outside [0, 1] for {case_id}")
        context, context_id = _context(row)
        # An emotion-labelled baseline at control zero is the neutral condition.
        true_emotion = "neutral" if control == 0 else emotion
        item = {"case_id": case_id, "emotion": true_emotion, "requested_emotion": emotion,
                "intensity": control, "variant": str(row.get("variant", "")),
                "condition_source": str(row.get("condition_source", "")),
                "reference_mode": str(row.get("reference_mode", "")),
                "context": context, "context_id": context_id, "seed": row.get("seed"),
                "context_provenance": context_provenance, "run_key": row.get("run_key"),
                "status": str(row.get("status", "ok")), "audio_hash": None, "path": None}
        supplied = row.get("path", row.get("wav_path", row.get("audio_path")))
        if item["status"].lower() not in ("ok", "success", "successful"):
            item["exclusion_reason"] = "generation_failed"
        elif not supplied:
            item["exclusion_reason"] = "missing_audio_path"
        else:
            wav = Path(supplied)
            if not wav.is_absolute():
                wav = path.parent / wav
            wav = wav.resolve()
            item["path"] = str(wav)
            if not wav.is_file():
                item["exclusion_reason"] = "missing_audio_file"
            else:
                audio_hash = _hash(wav)
                expected = row.get("audio_hash", row.get("wav_hash", row.get("hash")))
                if expected and str(expected).lower() != audio_hash:
                    raise ValueError(f"Source audio hash mismatch for {case_id}: {wav}")
                item["audio_hash"] = audio_hash
        if item.get("exclusion_reason"):
            excluded.append(item)
        cases.append(item)
    return path, cases, excluded


def _balance(ids, participant_ids, votes, rng):
    loads = Counter({participant: 0 for participant in participant_ids})
    assignments = {participant: [] for participant in participant_ids}
    shuffled = list(ids)
    rng.shuffle(shuffled)
    for item_id in shuffled:
        candidates = list(participant_ids)
        rng.shuffle(candidates)
        candidates.sort(key=lambda participant: loads[participant])
        for participant in candidates[:votes]:
            assignments[participant].append(item_id)
            loads[participant] += 1
    for assigned in assignments.values():
        rng.shuffle(assigned)
    return assignments


def _make_plan(manifest_path, listeners, per_clip, seed):
    path, cases, excluded = _normalize_manifest(manifest_path)
    rng = random.Random(seed)
    grouped, items = {}, []
    for case in cases:
        if case.get("exclusion_reason"):
            continue
        dedup_key = (case["context_id"], case["audio_hash"])
        if case["emotion"] == "neutral" and dedup_key in grouped:
            grouped[dedup_key]["aliases"].append(case["case_id"])
            continue
        item = dict(case)
        item["aliases"] = [case["case_id"]]
        items.append(item)
        if case["emotion"] == "neutral":
            grouped[dedup_key] = item
    rng.shuffle(items)
    case_to_id = {}
    for index, item in enumerate(items, 1):
        item["blind_id"] = f"C{index:04d}"
        for case_id in item["aliases"]:
            case_to_id[case_id] = item["blind_id"]
    for case in cases:
        case["blind_id"] = case_to_id.get(case["case_id"])
    triplet_groups = defaultdict(list)
    for case in cases:
        if (case["variant"].lower() == "film" and case["condition_source"].lower() == "prototype"
                and case["requested_emotion"] != "neutral" and case["intensity"] in TRIPLET_LEVELS):
            triplet_groups[(case["context_id"], case["requested_emotion"])].append(case)
    triplets, unavailable = [], []
    for (context_id, emotion), group in sorted(triplet_groups.items()):
        by_level = {level: [case for case in group if case["intensity"] == level] for level in TRIPLET_LEVELS}
        reasons = []
        for level, matches in by_level.items():
            if len(matches) != 1:
                reasons.append({"control": level, "reason": "missing_level" if not matches else "duplicate_level"})
            elif matches[0].get("exclusion_reason"):
                reasons.append({"control": level, "reason": matches[0]["exclusion_reason"]})
        if reasons:
            unavailable.append({"context_id": context_id, "emotion": emotion, "reasons": reasons,
                                "case_ids": [case["case_id"] for case in group]})
        else:
            triplets.append({"context_id": context_id, "emotion": emotion,
                             "blind_ids": [by_level[level][0]["blind_id"] for level in TRIPLET_LEVELS],
                             "controls": list(TRIPLET_LEVELS),
                             "case_ids": [by_level[level][0]["case_id"] for level in TRIPLET_LEVELS],
                             "unverified_context_fields": [field for field in ("seed", "checkpoint_hash")
                                                           if group[0]["context"].get(field) in (None, "")]})
    rng.shuffle(triplets)
    for index, triplet in enumerate(triplets, 1):
        triplet["triplet_id"] = f"R{index:04d}"
    participants = [f"P{index:03d}" for index in range(1, listeners + 1)]
    clip_assignments = _balance([item["blind_id"] for item in items], participants, per_clip, rng)
    ranking_assignments = _balance([triplet["triplet_id"] for triplet in triplets], participants, per_clip, rng)
    triplet_map = {triplet["triplet_id"]: triplet for triplet in triplets}
    assignments = {}
    for participant in participants:
        ranks = []
        for triplet_id in ranking_assignments[participant]:
            choices = list(triplet_map[triplet_id]["blind_ids"])
            rng.shuffle(choices)
            ranks.append({"triplet_id": triplet_id, "choices": dict(zip("ABC", choices))})
        assignments[participant] = {"clips": clip_assignments[participant], "triplets": ranks}
    counts = {"planned_cases": len(cases), "successful_cases": len(cases) - len(excluded),
              "excluded_cases": len(excluded), "unique_listening_items": len(items),
              "unique_audio_hashes": len({item["audio_hash"] for item in items}),
              "neutral_aliases_collapsed": len(cases) - len(excluded) - len(items),
              "complete_triplets": len(triplets), "unavailable_triplets": len(unavailable),
              "planned_clip_votes": len(items) * per_clip, "planned_ranking_votes": len(triplets) * per_clip}
    settings = {"listeners": listeners, "per_clip": per_clip, "seed": seed}
    plan = {"version": VERSION, "manifest_path": str(path), "manifest_hash": _hash(path),
            "settings": settings, "counts": counts, "planned_classes": sorted({case["emotion"] for case in cases}),
            "cases": cases, "items": items, "triplets": triplets, "unavailable_triplets": unavailable,
            "assignments": assignments,
            "method": {"intensity": "Perceived intensity 1–5 within the emotion the listener hears; neutral=1, unknown may be blank or 1–5 if strength is audible but its category unclear.",
                       "ranking": "Dense ascending ranks 1–3, ties allowed; numeric control is a descriptive reference.",
                       "uncertainty": "Two-way pigeonhole cluster bootstrap over anonymous listeners and unique audio hashes.",
                       "distribution": "Distribute participant directories individually; root contains private truth.",
                       "consent": "Explicit voluntary yes per completed row; no personal names are collected."}}
    plan["mapping_hash"] = hashlib.sha256(_json_bytes({"items": items, "triplets": triplets, "assignments": assignments})).hexdigest()
    return plan


def _packet_html(participant, assignment):
    # Only blind identifiers and anonymous local paths reach the browser.
    public = {"participant_id": participant, "clips": assignment["clips"], "triplets": assignment["triplets"]}
    payload = json.dumps(public, ensure_ascii=False).replace("<", "\\u003c")
    template = r'''<!doctype html>
<html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Đánh giá giọng nói</title>
<style>body{font:16px system-ui;max-width:1000px;margin:24px auto;padding:0 18px;color:#15283b;background:#f3f6f9}section{padding:18px;background:white;margin:16px 0;border-radius:12px}label{display:inline-block;margin:8px 12px 8px 0}select{padding:6px}audio{max-width:100%;vertical-align:middle}button{padding:10px;margin:8px;background:#164c73;color:white;border:0;border-radius:6px}.warn{color:#912d17}h2{margin-top:0}small{display:block;color:#526473}</style>
<h1>Đánh giá cảm xúc trong giọng nói</h1><p>Mã người nghe: <strong id="pid"></strong>. Không nhập tên, số điện thoại hay thông tin cá nhân. Việc tham gia là tự nguyện; có thể dừng hoặc bỏ câu bất cứ lúc nào.</p>
<section><label><input type="checkbox" id="consent"> Tôi đồng ý tham gia và cho phép dùng đánh giá ẩn danh cho nghiên cứu.</label>
<p>Nghe bằng tai nghe ở mức âm lượng thoải mái và giữ nguyên mức âm lượng trong buổi. Có thể nghe lại. Nghỉ giữa hai phần nếu cần. Không trao đổi đáp án với người khác.</p>
<p>Phần 1: chọn cảm xúc <b>bạn thực sự nghe thấy</b>, sau đó chấm cường độ của cảm xúc đó: 1 = hầu như không thể hiện; 2 = nhẹ; 3 = vừa; 4 = rõ; 5 = rất rõ. Chọn trung tính thì cường độ = 1. Chọn không rõ thì có thể để trống cường độ; nếu nghe cảm xúc thể hiện rõ nhưng chưa xác định loại, vẫn có thể chấm mức độ rõ từ 1–5. Với cảm xúc buồn, cường độ cao có thể là buồn rõ dù âm lượng nhỏ. Thang này không đo âm lượng, mức kích thích hay giá trị điều khiển của mô hình.</p>
<p>Chấm độ tự nhiên riêng: 1 = rất không tự nhiên; 2 = không tự nhiên; 3 = trung bình; 4 = tự nhiên; 5 = rất tự nhiên. Đánh giá giọng nói, nhịp điệu và chất lượng âm thanh; không dùng điểm tự nhiên để thay điểm cảm xúc.</p>
<p>Phần 2: nghe A, B và C trong từng nhóm. Xếp từ cảm xúc thể hiện yếu nhất (hạng 1) đến mạnh nhất. Có thể cho bằng nhau. Dùng hạng liên tiếp từ 1: 1/2/3, 1/1/2, 1/2/2 hoặc 1/1/1. Nếu không thể so sánh, để trống cả nhóm. Không suy đoán cảm xúc từ mã tệp.</p>
<p class="warn">Trang lưu tạm câu trả lời trong bộ nhớ của trình duyệt này. Tải cả hai CSV sau khi làm xong và gửi cho người phụ trách. Các tệp ratings.csv và ranking.csv đi kèm là mẫu trống; trang không tự sửa chúng.</p></section>
<h2>Phần 1 — từng đoạn</h2><div id="clips"></div><button id="export_clips">Tải ratings.csv</button>
<h2>Phần 2 — so sánh ba đoạn</h2><div id="ranks"></div><button id="export_ranks">Tải ranking.csv</button><p id="message" class="warn"></p>
<script>
const DATA=__PAYLOAD__;
document.getElementById('pid').textContent=DATA.participant_id;
const cacheKey='voice-survey-__TOKEN__-'+DATA.participant_id;
let saved={};try{saved=JSON.parse(localStorage.getItem(cacheKey)||'{}')}catch(e){}
const labels={neutral:'Trung tính',happy:'Vui',sad:'Buồn',angry:'Giận',fear:'Sợ',disgust:'Ghê sợ',surprise:'Ngạc nhiên',unknown:'Không rõ'};
function select(id,options){let s=document.createElement('select');s.id=id;s.add(new Option('Để trống',''));options.forEach(([v,t])=>s.add(new Option(t,v)));if(saved[id]!==undefined)s.value=saved[id];s.onchange=save;return s}
function wrap(text,element){let label=document.createElement('label');label.append(text,element);return label}
function audio(id){let a=document.createElement('audio');a.controls=true;a.preload='none';a.src='audio/'+id+'.wav';return a}
function save(){document.querySelectorAll('select,input').forEach(e=>saved[e.id]=e.type==='checkbox'?e.checked:e.value);try{localStorage.setItem(cacheKey,JSON.stringify(saved))}catch(e){}}
const consent=document.getElementById('consent');consent.checked=saved.consent===true;consent.onchange=save;
DATA.clips.forEach(id=>{let s=document.createElement('section');let h=document.createElement('h2');h.textContent=id;s.append(h,audio(id),document.createElement('br'));s.append(wrap('Cảm xúc ',select(id+'_emotion',Object.entries(labels))));s.append(wrap('Cường độ ',select(id+'_intensity',[1,2,3,4,5].map(v=>[v,String(v)]))));s.append(wrap('Độ tự nhiên ',select(id+'_naturalness',[1,2,3,4,5].map(v=>[v,String(v)]))));document.getElementById('clips').append(s)});
DATA.triplets.forEach(t=>{let s=document.createElement('section');let h=document.createElement('h2');h.textContent=t.triplet_id;s.append(h);Object.entries(t.choices).forEach(([letter,id])=>{let d=document.createElement('div');let b=document.createElement('b');b.textContent=letter+' ';d.append(b,audio(id),wrap('Hạng ',select(t.triplet_id+'_'+letter,[1,2,3].map(v=>[v,String(v)]))));s.append(d)});document.getElementById('ranks').append(s)});
function csvCell(v){return '"'+String(v??'').replaceAll('"','""')+'"'}
function download(name,rows){if(!consent.checked){document.getElementById('message').textContent='Cần đồng ý tham gia trước khi xuất đánh giá. Nếu không đồng ý, hãy đóng trang.';return}save();let data='\ufeff'+rows.map(r=>r.map(csvCell).join(',')).join('\r\n')+'\r\n';let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([data],{type:'text/csv;charset=utf-8'}));a.download=name;a.click();URL.revokeObjectURL(a.href);document.getElementById('message').textContent='Đã xuất '+name+'. Gửi tệp đã tải xuống cho người phụ trách.'}
document.getElementById('export_clips').onclick=()=>{for(const id of DATA.clips){let e=document.getElementById(id+'_emotion').value,i=document.getElementById(id+'_intensity').value;if(e==='neutral'&&i&&i!=='1'){document.getElementById('message').textContent=id+': trung tính cần cường độ 1.';return}}download('ratings.csv',[['participant_id','blind_id','consent','heard_emotion','intensity_heard','naturalness'],...DATA.clips.map(id=>[DATA.participant_id,id,'yes',document.getElementById(id+'_emotion').value,document.getElementById(id+'_intensity').value,document.getElementById(id+'_naturalness').value])])};
document.getElementById('export_ranks').onclick=()=>{for(const t of DATA.triplets){let v='ABC'.split('').map(l=>document.getElementById(t.triplet_id+'_'+l).value);let used=v.filter(Boolean);if(used.length&&used.length!==3){document.getElementById('message').textContent=t.triplet_id+': điền đủ ba hạng hoặc để trống cả nhóm.';return}if(used.length){let u=[...new Set(used.map(Number))].sort();if(u.some((n,i)=>n!==i+1)){document.getElementById('message').textContent=t.triplet_id+': hạng phải liên tiếp từ 1.';return}}}download('ranking.csv',[['participant_id','triplet_id','consent','rank_A','rank_B','rank_C'],...DATA.triplets.map(t=>[DATA.participant_id,t.triplet_id,'yes',...'ABC'.split('').map(l=>document.getElementById(t.triplet_id+'_'+l).value)])])};
</script></html>'''
    token = hashlib.sha256(_json_bytes(public)).hexdigest()[:16]
    return template.replace("__PAYLOAD__", payload).replace("__TOKEN__", token)


def _validate_plan(plan):
    if plan.get("version") != VERSION:
        raise ValueError("Unsupported survey protocol version")
    mapping = {name: plan[name] for name in ("items", "triplets", "assignments")}
    if hashlib.sha256(_json_bytes(mapping)).hexdigest() != plan.get("mapping_hash"):
        raise ValueError("Private survey mapping changed; restore the original protocol")
    manifest = Path(plan["manifest_path"])
    if not manifest.is_file() or _hash(manifest) != plan["manifest_hash"]:
        raise ValueError("Source manifest missing or changed; use a new survey directory")
    for case in plan["cases"]:
        if case.get("exclusion_reason"):
            continue
        path = Path(case["path"])
        if not path.is_file() or _hash(path) != case["audio_hash"]:
            raise ValueError(f"Source WAV moved or changed for {case['case_id']}")


def create_emotion_survey(manifest_path, out_dir, listeners=20, per_clip=3, seed=42):
    """Create balanced blind packets once; identical reruns preserve all responses.

    A changed manifest/settings, changed WAV, existing unowned output directory,
    or corrupted mapping is rejected. Choose a new out_dir for a revised study.
    """
    for name, value in (("listeners", listeners), ("per_clip", per_clip)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if per_clip > listeners:
        raise ValueError("per_clip cannot exceed listeners; each item needs distinct listeners")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    out = Path(out_dir).resolve()
    plan = _make_plan(manifest_path, listeners, per_clip, seed)
    protocol_path = out / "protocol.json"
    if protocol_path.is_file():
        previous = json.loads(protocol_path.read_text(encoding="utf-8"))
        _validate_plan(previous)
        if any(previous.get(key) != plan.get(key) for key in ("manifest_hash", "settings", "mapping_hash")):
            raise ValueError("Survey manifest/settings changed; use a new out_dir to preserve responses")
        # The normal summary validation catches wrong IDs, edits and missing audio
        # before reporting that an existing packet is safely reusable.
        result = summarize_emotion_survey(out, bootstrap=0)
        return {"status": "existing", "out_dir": str(out), "protocol_path": str(protocol_path),
                "counts": previous["counts"], "participant_ids": sorted(previous["assignments"]),
                "summary_status": result["status"]}
    if out.exists() and any(out.iterdir()):
        raise ValueError("Nonempty out_dir has no survey protocol; refusing to overwrite")
    out.mkdir(parents=True, exist_ok=True)
    item_map = {item["blind_id"]: item for item in plan["items"]}
    key_rows = []
    for case in plan["cases"]:
        key_rows.append({"case_id": case["case_id"], "blind_id": case["blind_id"] or "",
                         "true_emotion": case["emotion"], "requested_emotion": case["requested_emotion"],
                         "control": case["intensity"], "variant": case["variant"],
                         "condition_source": case["condition_source"], "reference_mode": case["reference_mode"],
                         "seed": case["seed"], "context_id": case["context_id"],
                         "context_json": json.dumps(case["context"], ensure_ascii=False, sort_keys=True),
                         "audio_hash": case["audio_hash"] or "", "source_path": case["path"] or "",
                         "status": "excluded" if case.get("exclusion_reason") else "included",
                         "exclusion_reason": case.get("exclusion_reason", "")})
    fields = ("case_id", "blind_id", "true_emotion", "requested_emotion", "control", "variant",
              "condition_source", "reference_mode", "seed", "context_id", "context_json", "audio_hash",
              "source_path", "status", "exclusion_reason")
    _write_csv(out / "researcher_key.csv", fields, key_rows)
    _write_csv(out / "exclusions.csv", fields, [row for row in key_rows if row["status"] == "excluded"])
    rank_keys = []
    for participant, assignment in plan["assignments"].items():
        folder = out / "participants" / participant
        audio = folder / "audio"
        audio.mkdir(parents=True)
        used = set(assignment["clips"])
        for triplet in assignment["triplets"]:
            for letter, blind_id in triplet["choices"].items():
                used.add(blind_id)
                item = item_map[blind_id]
                rank_keys.append({"participant_id": participant, "triplet_id": triplet["triplet_id"],
                                  "letter": letter, "blind_id": blind_id, "control": item["intensity"],
                                  "true_emotion": item["emotion"], "context_id": item["context_id"]})
        for blind_id in sorted(used):
            shutil.copyfile(item_map[blind_id]["path"], audio / f"{blind_id}.wav")
        _write_csv(folder / "ratings.csv", RATING_FIELDS,
                   [{"participant_id": participant, "blind_id": blind_id, "consent": "", "heard_emotion": "",
                     "intensity_heard": "", "naturalness": ""} for blind_id in assignment["clips"]])
        _write_csv(folder / "ranking.csv", RANK_FIELDS,
                   [{"participant_id": participant, "triplet_id": rank["triplet_id"], "consent": "",
                     "rank_A": "", "rank_B": "", "rank_C": ""} for rank in assignment["triplets"]])
        (folder / "index.html").write_text(_packet_html(participant, assignment), encoding="utf-8")
    _write_csv(out / "triplet_key.csv", ("participant_id", "triplet_id", "letter", "blind_id", "control",
                                       "true_emotion", "context_id"), rank_keys)
    _write_json(out / "unavailable_triplets.json", plan["unavailable_triplets"])
    _write_json(protocol_path, plan)
    (out / "README_RESEARCHER.md").write_text(
        "# Bộ nghe mù đánh giá cảm xúc\n\n"
        "Chỉ gửi riêng từng thư mục participants/Pxxx cho một người nghe; mở index.html trong thư mục đó. "
        "Không gửi thư mục gốc vì protocol.json và các researcher_key/triplet_key chứa đáp án. "
        "Mã Pxxx là mã ẩn danh, không ghi tên người nghe.\n\n"
        "Người nghe đồng ý tham gia trong trang, nghe và tải hai CSV. Người phụ trách thay ratings.csv và ranking.csv "
        "trong đúng thư mục Pxxx bằng tệp trả lời nhận được. Không đổi mã, tiêu đề cột hay tệp audio. "
        "Để trống các câu không trả lời. Không điền đáp án giả để thử trong bộ dùng nghiên cứu.\n\n"
        "Số đo dùng cả các mức kiểm soát 0.25/0.55/1.0 nhưng không quy đổi chúng thành ngưỡng cường độ nghe. "
        "Cường độ 1–5 được chấm cho cảm xúc thực sự nghe thấy; trung tính = 1, không rõ có thể để trống "
        "hoặc chấm độ rõ 1–5 nếu chỉ chưa xác định loại cảm xúc. "
        "Độ tự nhiên được chấm riêng. Hạng bằng nhau được chấp nhận nếu dùng số liên tiếp từ 1.\n\n"
        "Chạy summarize_emotion_survey(out_dir) sau khi nhận CSV. Bản tổng hợp kiểm tra mã, phạm vi số, "
        "sự đồng ý tham gia, tệp âm thanh và manifest. Kết quả trống là null với trạng thái awaiting_ratings. "
        "Giữ nguyên manifest và âm thanh nguồn khi tổng hợp. Nếu thay thiết kế, dùng thư mục khảo sát mới.\n",
        encoding="utf-8")
    return {"status": "created", "out_dir": str(out), "protocol_path": str(protocol_path),
            "counts": plan["counts"], "participant_ids": sorted(plan["assignments"])}


def _read_csv(path, expected_fields):
    if not path.is_file():
        raise ValueError(f"Missing response file: {path}")
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != list(expected_fields):
            raise ValueError(f"Wrong response columns in {path}; expected {','.join(expected_fields)}")
        rows = []
        for number, row in enumerate(reader, 2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Malformed CSV row {number} in {path}")
            rows.append({key: value.strip() for key, value in row.items()})
    return rows


def _scale(value, minimum, maximum, location):
    if value == "":
        return None
    try:
        numeric = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Nonnumeric rating in {location}: {value!r}") from exc
    if not math.isfinite(numeric) or not numeric.is_integer() or not minimum <= numeric <= maximum:
        raise ValueError(f"Rating outside integer scale {minimum}–{maximum} in {location}: {value!r}")
    return int(numeric)


def _consent(value, location):
    if value.lower() not in ("", "yes", "no"):
        raise ValueError(f"Consent must be blank, yes, or no in {location}")
    return value.lower() == "yes"


def _read_responses(out, plan):
    item_map = {item["blind_id"]: item for item in plan["items"]}
    triplet_map = {triplet["triplet_id"]: triplet for triplet in plan["triplets"]}
    root = out / "participants"
    participants = set(plan["assignments"])
    if not root.is_dir():
        raise ValueError("Missing participants directory")
    for child in root.iterdir():
        if child.name not in participants or not child.is_dir():
            raise ValueError(f"Orphan participant path: {child}")
    clips, ranks, report = [], [], Counter()
    for participant, assignment in plan["assignments"].items():
        folder = root / participant
        expected_audio = set(assignment["clips"])
        for ranking in assignment["triplets"]:
            expected_audio.update(ranking["choices"].values())
        audio_folder = folder / "audio"
        actual = {child.name for child in audio_folder.iterdir()} if audio_folder.is_dir() else set()
        if actual != {f"{blind_id}.wav" for blind_id in expected_audio}:
            raise ValueError(f"Missing, moved, or orphan packet WAV in {folder}")
        for blind_id in expected_audio:
            if _hash(audio_folder / f"{blind_id}.wav") != item_map[blind_id]["audio_hash"]:
                raise ValueError(f"Packet WAV hash mismatch: {participant}/{blind_id}")
        seen = set()
        for row in _read_csv(folder / "ratings.csv", RATING_FIELDS):
            blind_id = row["blind_id"]
            location = f"{participant}/ratings.csv/{blind_id}"
            if row["participant_id"] != participant or blind_id not in assignment["clips"]:
                raise ValueError(f"Orphan or wrong participant/blind ID in {location}")
            if blind_id in seen:
                raise ValueError(f"Duplicate response ID in {location}")
            seen.add(blind_id)
            consent = _consent(row["consent"], location)
            heard = row["heard_emotion"].lower()
            if heard and heard not in EMOTIONS:
                raise ValueError(f"Unknown heard_emotion in {location}: {heard!r}")
            intensity = _scale(row["intensity_heard"], 1, 5, location + "/intensity_heard")
            naturalness = _scale(row["naturalness"], 1, 5, location + "/naturalness")
            if heard == "neutral" and intensity not in (None, 1):
                raise ValueError(f"Neutral heard emotion requires intensity 1 in {location}")
            has_response = bool(heard) or intensity is not None or naturalness is not None
            if has_response:
                report["clip_rows_with_answers"] += 1
            if has_response and not consent:
                report["clip_rows_excluded_no_consent"] += 1
                continue
            if not has_response:
                continue
            item = item_map[blind_id]
            clips.append({"participant_id": participant, "blind_id": blind_id, "heard_emotion": heard or None,
                          "intensity_heard": intensity, "naturalness": naturalness,
                          "true_emotion": item["emotion"], "control": item["intensity"],
                          "context_id": item["context_id"], "audio_hash": item["audio_hash"],
                          "variant": item["variant"], "condition_source": item["condition_source"]})
        if seen != set(assignment["clips"]):
            raise ValueError(f"Response file dropped planned clip IDs for {participant}; retain blank rows")
        expected_ranks = {rank["triplet_id"]: rank for rank in assignment["triplets"]}
        seen = set()
        for row in _read_csv(folder / "ranking.csv", RANK_FIELDS):
            triplet_id = row["triplet_id"]
            location = f"{participant}/ranking.csv/{triplet_id}"
            if row["participant_id"] != participant or triplet_id not in expected_ranks:
                raise ValueError(f"Orphan or wrong participant/triplet ID in {location}")
            if triplet_id in seen:
                raise ValueError(f"Duplicate response ID in {location}")
            seen.add(triplet_id)
            consent = _consent(row["consent"], location)
            values = {letter: _scale(row[f"rank_{letter}"], 1, 3, location + f"/rank_{letter}") for letter in "ABC"}
            has_response = any(value is not None for value in values.values())
            if has_response:
                report["ranking_rows_with_answers"] += 1
            if all(value is not None for value in values.values()):
                distinct = sorted(set(values.values()))
                if distinct != list(range(1, len(distinct) + 1)):
                    raise ValueError(f"Ranking must use dense ascending ranks starting at 1 in {location}")
            elif has_response:
                report["ranking_rows_incomplete"] += 1
            if has_response and not consent:
                report["ranking_rows_excluded_no_consent"] += 1
                continue
            if not all(value is not None for value in values.values()):
                continue
            private = triplet_map[triplet_id]
            choice = expected_ranks[triplet_id]["choices"]
            control = {letter: item_map[choice[letter]]["intensity"] for letter in "ABC"}
            concordant = discordant = tied = 0
            for left, right in itertools.combinations("ABC", 2):
                product = (control[left] - control[right]) * (values[left] - values[right])
                concordant += product > 0
                discordant += product < 0
                tied += product == 0
            ranks.append({"participant_id": participant, "triplet_id": triplet_id,
                          "true_emotion": private["emotion"], "context_id": private["context_id"],
                          "audio_hash": hashlib.sha256(_json_bytes(sorted(item_map[blind_id]["audio_hash"] for blind_id in choice.values()))).hexdigest(),
                          "concordant_pairs": concordant, "discordant_pairs": discordant, "tied_pairs": tied,
                          "pair_concordance": (concordant + 0.5 * tied) / 3,
                          "strict_order_correct": concordant == 3, "ranks": values, "controls": control})
        if seen != set(expected_ranks):
            raise ValueError(f"Response file dropped planned triplet IDs for {participant}; retain blank rows")
    return clips, ranks, dict(report)


def _recognition(rows, classes, weights=None, evaluation_classes=None):
    weights = weights or [1.0] * len(rows)
    confusion = {true: {heard: 0.0 for heard in EMOTIONS} for true in classes}
    for row, weight in zip(rows, weights):
        if row["heard_emotion"]:
            confusion[row["true_emotion"]][row["heard_emotion"]] += weight
    support = {emotion: sum(confusion[emotion].values()) for emotion in classes}
    covered = [emotion for emotion in classes if support[emotion] > 0]
    requested = covered if evaluation_classes is None else evaluation_classes
    total = sum(support.values())
    recall, f1 = {}, {}
    for emotion in covered:
        tp = confusion[emotion][emotion]
        fp = sum(confusion[true][emotion] for true in classes if true != emotion)
        fn = support[emotion] - tp
        recall[emotion] = tp / support[emotion]
        f1[emotion] = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    macro_ready = bool(requested) and all(emotion in covered for emotion in requested)
    return {"accuracy": sum(confusion[emotion][emotion] for emotion in classes) / total if total else None,
            "macro_f1": mean(f1[emotion] for emotion in requested) if macro_ready else None,
            "uar": mean(recall[emotion] for emotion in requested) if macro_ready else None,
            "all_planned_classes_macro_f1": mean(f1.values()) if len(covered) == len(classes) and classes else None,
            "all_planned_classes_uar": mean(recall.values()) if len(covered) == len(classes) and classes else None,
            "confusion": confusion, "class_support": support, "per_class_recall": recall, "per_class_f1": f1,
            "evaluated_classes": covered, "missing_classes": [emotion for emotion in classes if emotion not in covered],
            "n_votes": total}


def _percentile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _ci(rows, function, keys, bootstrap, rng):
    result = {key: None for key in keys}
    listeners = sorted({row["participant_id"] for row in rows})
    items = sorted({row["audio_hash"] for row in rows})
    if not bootstrap or len(listeners) < 2 or len(items) < 2:
        return {"method": "two_way_pigeonhole_cluster_bootstrap", "requested_replicates": bootstrap,
                "usable_replicates": {key: 0 for key in keys}, "intervals_95": result,
                "status": "awaiting_ratings" if not rows else ("disabled" if not bootstrap else "insufficient_clusters")}
    draws = {key: [] for key in keys}
    for _ in range(bootstrap):
        lcounts = Counter(rng.choices(listeners, k=len(listeners)))
        icounts = Counter(rng.choices(items, k=len(items)))
        weights = [lcounts[row["participant_id"]] * icounts[row["audio_hash"]] for row in rows]
        metric = function(rows, weights)
        for key in keys:
            value = metric[key]
            if value is not None and math.isfinite(value):
                draws[key].append(value)
    for key, values in draws.items():
        if values:
            result[key] = [_percentile(values, 0.025), _percentile(values, 0.975)]
    return {"method": "two_way_pigeonhole_cluster_bootstrap", "requested_replicates": bootstrap,
            "usable_replicates": {key: len(values) for key, values in draws.items()},
            "intervals_95": result, "status": "estimated"}


def _ranks(values):
    ordered = sorted(enumerate(values), key=lambda pair: pair[1])
    result = [0.0] * len(values)
    position = 0
    while position < len(values):
        stop = position + 1
        while stop < len(values) and ordered[stop][1] == ordered[position][1]:
            stop += 1
        rank = (position + 1 + stop) / 2
        for index, _ in ordered[position:stop]:
            result[index] = rank
        position = stop
    return result


def _spearman(xs, ys):
    if len(xs) < 3:
        return None
    xr, yr = _ranks(xs), _ranks(ys)
    mx, my = mean(xr), mean(yr)
    denominator = math.sqrt(sum((x - mx) ** 2 for x in xr) * sum((y - my) ** 2 for y in yr))
    return sum((x - mx) * (y - my) for x, y in zip(xr, yr)) / denominator if denominator else None


def _group_scale(rows, field, correct_only=False):
    by_item = defaultdict(list)
    for row in rows:
        value = row[field]
        if value is None or (correct_only and row["heard_emotion"] != row["true_emotion"]):
            continue
        by_item[row["blind_id"]].append(row)
    item_means, by_emotion = [], defaultdict(list)
    for blind_id, observations in sorted(by_item.items()):
        item = observations[0]
        entry = {"blind_id": blind_id, "emotion": item["true_emotion"], "control": item["control"],
                 "context_id": item["context_id"], "variant": item["variant"],
                 "mean": mean(row[field] for row in observations), "n_votes": len(observations)}
        item_means.append(entry)
        by_emotion[item["true_emotion"]].append(entry)
    summaries = {}
    for emotion, items in sorted(by_emotion.items()):
        emotional = [item for item in items if item["control"] > 0 and item["variant"].lower() == "film"]
        matched = defaultdict(list)
        for item in emotional:
            matched[item["context_id"]].append(item)
        context_correlations = []
        for context_id, group in sorted(matched.items()):
            context_correlations.append({"context_id": context_id, "n_items": len(group),
                                         "control_levels": sorted({item["control"] for item in group}),
                                         "spearman": _spearman([item["control"] for item in group], [item["mean"] for item in group])})
        rhos = [group["spearman"] for group in context_correlations if group["spearman"] is not None]
        summaries[emotion] = {"n_items": len(items), "mean_of_item_means": mean(item["mean"] for item in items),
                              "control_spearman": mean(rhos) if rhos and emotion != "neutral" else None,
                              "control_spearman_definition": "Unweighted mean of descriptive Spearman correlations within matched generation contexts; no pooled voice/language correlation.",
                              "matched_context_correlations": context_correlations if emotion != "neutral" else [],
                              "control_correlation_n_items": len(emotional) if emotion != "neutral" else 0,
                              "control_levels": sorted({item["control"] for item in emotional}) if emotion != "neutral" else []}
    numeric = [row[field] for row in rows if row[field] is not None and (not correct_only or row["heard_emotion"] == row["true_emotion"])]
    answering = [row for row in rows if row[field] is not None and (not correct_only or row["heard_emotion"] == row["true_emotion"])]
    return {"n_votes": len(numeric), "n_items": len(item_means),
            "n_listeners": len({row["participant_id"] for row in answering}),
            "n_unique_audio_hashes": len({row["audio_hash"] for row in answering}), "mean": mean(numeric) if numeric else None,
            "by_true_emotion": summaries, "item_means": item_means}


def _ranking_metric(rows, weights=None):
    weights = weights or [1.0] * len(rows)
    total = sum(weights)
    return {"pair_concordance": sum(row["pair_concordance"] * weight for row, weight in zip(rows, weights)) / total if total else None,
            "strict_order_accuracy": sum(row["strict_order_correct"] * weight for row, weight in zip(rows, weights)) / total if total else None}


def summarize_emotion_survey(out_dir, bootstrap=1000):
    """Validate anonymous responses and write summary.json plus answered_votes.csv.

    Missing answers stay missing. Intensity can be present without a class answer;
    all scales are validated even on incomplete or nonconsenting rows. Confidence
    intervals resample listener and audio clusters, never individual vote rows.
    """
    if isinstance(bootstrap, bool) or not isinstance(bootstrap, int) or bootstrap < 0:
        raise ValueError("bootstrap must be a nonnegative integer")
    out = Path(out_dir).resolve()
    protocol = out / "protocol.json"
    if not protocol.is_file():
        raise ValueError("Missing protocol.json; create the survey first")
    plan = json.loads(protocol.read_text(encoding="utf-8"))
    _validate_plan(plan)
    clips, ranks, response_report = _read_responses(out, plan)
    recognized = [row for row in clips if row["heard_emotion"]]
    recognition = _recognition(recognized, plan["planned_classes"])
    recognition.update({"n_listeners": len({row["participant_id"] for row in recognized}),
                        "n_items": len({row["blind_id"] for row in recognized}),
                        "n_unique_audio_hashes": len({row["audio_hash"] for row in recognized}),
                        "planned_votes": plan["counts"]["planned_clip_votes"],
                        "missing_votes": plan["counts"]["planned_clip_votes"] - len(recognized)})
    rng = random.Random(plan["settings"]["seed"] + 71027)
    recognition["macro_scope"] = "Planned true classes with observed recognition coverage; see all_planned_classes_* for complete-class metrics."
    recognition["confidence"] = _ci(recognized, lambda rows, weights: _recognition(rows, plan["planned_classes"], weights, recognition["evaluated_classes"]),
                                      ("accuracy", "macro_f1", "uar"), bootstrap, rng)
    ranking = _ranking_metric(ranks)
    ranking.update({"n_votes": len(ranks), "n_listeners": len({row["participant_id"] for row in ranks}),
                    "n_triplets": len({row["triplet_id"] for row in ranks}),
                    "planned_votes": plan["counts"]["planned_ranking_votes"],
                    "missing_votes": plan["counts"]["planned_ranking_votes"] - len(ranks),
                    "concordant_pairs": sum(row["concordant_pairs"] for row in ranks),
                    "discordant_pairs": sum(row["discordant_pairs"] for row in ranks),
                    "tied_pairs": sum(row["tied_pairs"] for row in ranks),
                    "by_emotion": {emotion: dict(_ranking_metric([row for row in ranks if row["true_emotion"] == emotion]),
                                                 n_votes=sum(row["true_emotion"] == emotion for row in ranks))
                                   for emotion in sorted({row["true_emotion"] for row in ranks})}})
    ranking["confidence"] = _ci(ranks, _ranking_metric, ("pair_concordance", "strict_order_accuracy"), bootstrap, rng)
    intensity = _group_scale(clips, "intensity_heard")
    intensity["planned_votes"] = plan["counts"]["planned_clip_votes"]
    intensity["missing_votes"] = plan["counts"]["planned_clip_votes"] - intensity["n_votes"]
    intensity["correctly_recognized_subset"] = _group_scale(clips, "intensity_heard", correct_only=True)
    intensity["interpretation"] = "Descriptive association with control within intended emotion; ratings refer to the emotion actually heard, not universal arousal or a model threshold."
    naturalness = _group_scale(clips, "naturalness")
    naturalness["planned_votes"] = plan["counts"]["planned_clip_votes"]
    naturalness["missing_votes"] = plan["counts"]["planned_clip_votes"] - naturalness["n_votes"]
    # A correlation between model control and naturalness does not define emotional strength.
    for value in naturalness["by_true_emotion"].values():
        value.pop("control_spearman", None)
        value.pop("control_spearman_definition", None)
        value.pop("matched_context_correlations", None)
        value.pop("control_correlation_n_items", None)
        value.pop("control_levels", None)
    participants_answered = {row["participant_id"] for row in clips + ranks}
    planned = plan["counts"]["planned_clip_votes"] + plan["counts"]["planned_ranking_votes"]
    complete_clip = sum(bool(row["heard_emotion"]) and row["intensity_heard"] is not None and row["naturalness"] is not None for row in clips)
    complete = complete_clip + len(ranks)
    status = "awaiting_ratings" if not clips and not ranks else ("complete" if complete == planned else "partial")
    result = {"status": status, "version": VERSION, "manifest_hash": plan["manifest_hash"],
              "counts": plan["counts"], "response_validation": response_report,
              "coverage": {"planned_listeners": plan["settings"]["listeners"], "n_listeners_with_consented_answers": len(participants_answered),
                           "complete_clip_votes": complete_clip, "complete_ranking_votes": len(ranks),
                           "planned_classes": plan["planned_classes"], "missing_recognition_classes": recognition["missing_classes"]},
              "recognition": recognition, "intensity": intensity, "naturalness": naturalness, "ranking": ranking,
              "unavailable_triplets": plan["unavailable_triplets"],
              "limitations": ["Anonymous listener IDs identify clusters, not personal identities; verify distinct human recruitment outside this packet.",
                              "These pilot texts/voices are limited contexts; listener/audio bootstrap intervals do not establish generalization to other texts or voices.",
                              "Unknown and off-target answers remain in confusion columns; macro F1/UAR use planned true classes with observed coverage.",
                              "Perceived intensity and numeric model control have different scales; correlation and pair concordance are descriptive."]}
    _write_json(out / "summary.json", result)
    vote_fields = ("participant_id", "blind_id", "heard_emotion", "intensity_heard", "naturalness", "true_emotion",
                   "control", "context_id", "audio_hash", "variant", "condition_source")
    _write_csv(out / "answered_votes.csv", vote_fields, clips)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create")
    create.add_argument("manifest_path")
    create.add_argument("out_dir")
    create.add_argument("--listeners", type=int, default=20)
    create.add_argument("--per-clip", type=int, default=3)
    create.add_argument("--seed", type=int, default=42)
    summarize = commands.add_parser("summarize")
    summarize.add_argument("out_dir")
    summarize.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    result = create_emotion_survey(args.manifest_path, args.out_dir, args.listeners, args.per_clip, args.seed) if args.command == "create" else summarize_emotion_survey(args.out_dir, args.bootstrap)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
