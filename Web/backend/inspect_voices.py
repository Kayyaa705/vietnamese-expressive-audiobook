import sys
sys.path.insert(0, 'E:/KLTN/Web/backend')
from engines.vieneu_engine import VieNeuTTSEngine

e = VieNeuTTSEngine()
print("=== VOICES IN VIENEU-TTS ===")
for k, v in e._synth.synth.voices.items():
    desc = v.get("description", "")
    gender = v.get("gender", "")
    region = v.get("region", "")
    style = v.get("style", "")
    print(f"{k:15s} | {gender:6s} | {region:6s} | {style:15s} | {desc}")
