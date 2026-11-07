"""Reproducible independent/continuous long-reading tests; no training."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
from v4_common import atomic_json, digest, key

PARAGRAPHS = [
 'Buổi sáng, tôi mở cửa sổ và nhìn xuống con đường nhỏ. Một người hàng xóm đang tưới cây trước sân.',
 'Chiếc bàn gỗ vẫn nằm cạnh bức tường cũ. Trên bàn có cuốn sổ, cây bút và một tách nước còn ấm.',
 'Tôi nhận được một lá thư từ người bạn đã đi xa. Bạn kể về căn nhà mới và những ngày đầu làm việc.',
 'Ngoài sân, vài chiếc lá rơi xuống sau cơn gió. Tôi nhặt chúng lên rồi đặt vào chiếc giỏ ở góc vườn.',
 'Mẹ gọi tôi vào ăn sáng. Cả nhà ngồi quanh bàn và nhắc lại câu chuyện của buổi chiều hôm trước.',
 'Khi đồng hồ điểm tám giờ, tôi bắt đầu đi đến thư viện. Con đường hôm nay có nhiều xe hơn mọi ngày.',
 'Người thủ thư đưa cho tôi một quyển sách bìa xanh. Tôi chọn chỗ ngồi gần cửa sổ để đọc từng trang.',
 'Trong sách có một câu chuyện về chuyến tàu đi qua nhiều thị trấn. Mỗi nơi đều có một người kể chuyện khác nhau.',
 'Tôi dừng lại ở đoạn nói về một người cha và con gái. Họ cùng sửa chiếc xe đạp trước khi trời tối.',
 'Một tiếng chuông vang lên từ hành lang. Tôi đánh dấu trang đang đọc rồi đi xuống tầng dưới uống nước.',
 'Ở sân sau, hai người sinh viên đang trao đổi bài tập. Họ vừa viết vào sổ vừa chỉ lên tấm bảng nhỏ.',
 'Tôi quay lại chỗ ngồi và mở tiếp quyển sách. Ánh nắng đã chuyển sang phía bên kia của căn phòng.',
 'Đến trưa, thư viện bắt đầu vắng người. Tôi cất cuốn sổ vào túi và trả sách ở quầy trước cửa.',
 'Trên đường về, tôi ghé qua cửa hàng bánh. Người bán hàng gói chiếc bánh vào giấy rồi đưa cho tôi.',
 'Một chiếc xe buýt dừng ở trạm gần đó. Những hành khách bước xuống và lần lượt đi qua vạch dành cho người đi bộ.',
 'Tôi về nhà khi nồi cơm vừa chín. Mẹ đặt bát lên bàn, còn em tôi mang chiếc ghế từ phòng khách vào.',
 'Sau bữa trưa, tôi đọc lại lá thư buổi sáng. Có một đoạn bạn hỏi về cây khế đã trồng trước nhà.',
 'Tôi lấy điện thoại chụp một tấm hình của cây. Trên cành có vài quả nhỏ nằm giữa những chiếc lá xanh.',
 'Buổi chiều, trời bắt đầu có mây. Tôi đưa quần áo từ sân vào nhà rồi đóng cửa ở phía sau bếp.',
 'Em tôi ngồi làm bài bên chiếc đèn nhỏ. Thỉnh thoảng em hỏi một câu, và tôi cùng em xem lại bài học.',
 'Khi bài tập đã xong, chúng tôi đi mua vài món đồ. Cửa hàng nằm ở đầu con ngõ, cạnh tiệm sửa xe.',
 'Chúng tôi chọn một quyển vở và một hộp bút. Người thu ngân kiểm tra từng món rồi ghi số tiền lên hóa đơn.',
 'Trên lối về, hai anh em gặp bác hàng xóm. Bác hỏi về việc học và nhờ chúng tôi chuyển một chiếc hộp vào sân.',
 'Cơn mưa đến lúc chúng tôi vừa về tới cửa. Nước chảy từ mái hiên xuống những viên gạch phía dưới.',
 'Tôi đặt chiếc hộp lên kệ rồi thay áo. Ngoài phòng khách, tiếng radio đang phát chương trình buổi tối.',
 'Cả nhà chuẩn bị bữa ăn cùng nhau. Tôi rửa rau, mẹ nấu canh, còn em xếp những chiếc bát quanh bàn.',
 'Sau bữa tối, chúng tôi xem một chương trình về các ngôi làng ven biển. Người dẫn chuyện giới thiệu từng địa danh trên bản đồ.',
 'Tôi viết thư trả lời người bạn. Tôi kể về thư viện, cây khế và những công việc đã làm trong ngày.',
 'Khi viết xong, tôi đọc lại từng dòng để kiểm tra. Tôi gấp lá thư và đặt bên cạnh cuốn sổ trên bàn.',
 'Đêm xuống, con đường ngoài cửa đã thưa người. Tôi tắt đèn phòng khách rồi khép cửa sổ trước khi đi ngủ.',
]

def prepare_suite(cfg, checkpoint, out):
    from runtime_controls import available_emotions
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    allowed=available_emotions(checkpoint)
    variants=[('baseline','neutral',0.)]+[('film',e,.55) for e in ('happy','sad') if e in allowed]
    # One fixed preset initially; add female/more strengths as separate strata,
    # never claim this single-voice suite validates every voice/intensity.
    voice=cfg['target_voices']['male']; cases=[]
    page='\n\n'.join(PARAGRAPHS[:20])
    half='\n\n'.join(PARAGRAPHS[:10])
    for variant,emotion,strength in variants:
        tag=f'{variant}_{emotion}'
        for i,text in enumerate(PARAGRAPHS):
            cases.append({'case_id':f'{tag}_paragraph_{i+1:02d}','suite':'independent','paragraph_index':i+1,
                'text':text,'language':'vi','voice_id':'male','voice_name':voice,'emotion':emotion,
                'variant':variant,'intensity':strength,'seed':42})
        for name,text in (('half_page',half),('one_page',page)):
            cases.append({'case_id':f'{tag}_{name}','suite':name,'text':text,'language':'vi',
                'voice_id':'male','voice_name':voice,'emotion':emotion,'variant':variant,'intensity':strength,'seed':42})
    atomic_json(out/'plan.json',cases)
    atomic_json(out/'protocol.json',{'checkpoint_hash':digest(checkpoint),'voice':voice,
        'independent_groups':[15,20,30],'groups_are_nested':True,'unique_paragraphs':30,
        'continuous_groups':[15,20,30],'half_page_whitespace_units':len(half.split()),
        'one_page_whitespace_units':len(page.split()),'page_definition':'approximate amount of text; not a typeset page',
        'written_by':'original diagnostic prose, neutral content to reduce semantic emotion bias',
        'matched_controls':'same text, voice and seed; baseline vs happy/sad at .55',
        'not_validated':['all seven emotions','three perceptual intensities','female voice','whole actual book'],
        'human_emotion_proven':False,'planned_independent_and_page_files':len(cases)})
    return out/'plan.json'

def assemble_suite(cfg, out):
    import soundfile as sf
    from v4_boundaries import join_with_report
    out=Path(out); rows=json.loads((out/'clips/generated.json').read_text(encoding='utf-8'))
    products=[]; variants=sorted({(r['variant'],r['emotion']) for r in rows})
    for variant,emotion in variants:
        group=[r for r in rows if r['variant']==variant and r['emotion']==emotion and r['suite']=='independent']
        by_index={r['paragraph_index']:r for r in group}
        for n in (15,20,30):
            selected=[by_index[i] for i in range(1,n+1)]
            failed=[r['case_id'] for r in selected if r['status']!='ok']
            record={'case_id':f'{variant}_{emotion}_continuous_{n}','suite':'continuous','paragraph_count':n,
                'variant':variant,'emotion':emotion,'language':'vi','voice_id':'male',
                'voice_name':selected[0]['voice_name'],'intensity':selected[0]['intensity'],
                'text':'\n\n'.join(r['text'] for r in selected),'source_case_ids':[r['case_id'] for r in selected]}
            if failed: products.append({**record,'status':'failed','failed_source_cases':failed}); continue
            arrays=[]
            for r in selected:
                wav,sr=sf.read(r['path'],dtype='float32')
                if sr!=48000 or wav.ndim!=1: raise ValueError('Expected mono 48kHz source')
                arrays.append(wav)
            before=time.perf_counter()
            audio,boundaries=join_with_report(arrays,selected,48000,pauses=[.65]*(n-1))
            filename=out/f'{record["case_id"]}.wav'; sf.write(filename,audio,48000,subtype='PCM_16')
            duration=len(audio)/48000
            generation_seconds=sum(r['seconds'] for r in selected)
            products.append({**record,'status':'ok','path':str(filename),'duration':duration,
                'seconds':generation_seconds,'rtf':generation_seconds/duration,'join_seconds':time.perf_counter()-before,
                'audio_hash':digest(filename),'checkpoint_hash':selected[0]['checkpoint_hash'],
                'boundary_processing':boundaries,'trace':[t for r in selected for t in r.get('trace',[])],
                'emotion_proven':False})
    atomic_json(out/'all_generated.json',rows+products)
    return out/'all_generated.json'

def run_suite(cfg, checkpoint, out, max_cases=None):
    from v4_inference import generate_plan
    out=Path(out); plan=prepare_suite(cfg,checkpoint,out)
    if max_cases:
        values=json.loads(plan.read_text(encoding='utf-8'))
        # Smoke covers baseline and both emotions on identical first paragraph.
        values=[r for r in values if r.get('paragraph_index')==1][:max_cases]
        plan=out/'smoke_plan.json'; atomic_json(plan,values)
    try: generate_plan(cfg,plan,checkpoint,out/'clips')
    except RuntimeError as error:
        if 'Generation has failed chunks; see generated.json' not in str(error): raise
        if not (out/'clips/generated.json').exists(): raise
        # Keep failed cases visible and never substitute clips into the counts.
    if max_cases:
        target=out/'clips/generated.json'
    else: target=assemble_suite(cfg,out)
    from v4_long_metrics import evaluate_long, create_long_survey
    evaluate_long(target,out/'metrics')
    create_long_survey(target,out/'survey',listeners=20)
    return target

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--config',required=True); p.add_argument('--checkpoint',required=True)
    p.add_argument('--out',required=True); p.add_argument('--prepare-only',action='store_true'); p.add_argument('--max-cases',type=int)
    a=p.parse_args(); cfg=json.loads(Path(a.config).read_text(encoding='utf-8'))
    if a.prepare_only: print(prepare_suite(cfg,a.checkpoint,a.out))
    else: print(run_suite(cfg,a.checkpoint,a.out,a.max_cases))
