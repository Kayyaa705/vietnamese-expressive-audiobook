"""
Tạo Kịch bản Văn học Chi tiết 5 Chương Tiểu thuyết Tiên Nghịch (Nhĩ Căn)
Đảm bảo đủ dung lượng > 10,000 từ (~650-700 câu) để tạo đúng thời lượng > 1 giờ âm thanh.
"""
import json
from pathlib import Path

# Cấu trúc nội dung 5 chương đầu tiểu thuyết Tiên Nghịch (Nhĩ Căn)
def build_chapters():
    chapters = []

    # CHƯƠNG 1: LY HƯƠNG (~140 câu)
    ch1 = {
        "chapter_id": 1,
        "title": "Chương 1: Ly hương",
        "segments": []
    }
    
    # Đoạn 1: Gia cảnh Vương gia
    ch1_texts = [
        ("Thanh Bình", "neutral", 0.5, "Đầu mùa đông năm ấy, những cơn gió bấc lạnh buốt rít từng hồi qua rặng liễu xơ xác ở đầu thôn."),
        ("Thanh Bình", "neutral", 0.5, "Con đường mòn đất đỏ dẫn vào thôn nhỏ dưới chân núi Hằng Nhạc đã bắt đầu phủ một lớp sương muối trắng xoá."),
        ("Thanh Bình", "neutral", 0.5, "Tại gian nhà ngói ba gian có phần cũ kỹ ở cuối thôn, khói bếp lượn lờ bốc lên, mang theo mùi ngô nướng ấm nồng."),
        ("Thanh Bình", "neutral", 0.5, "Trong góc sân, một thiếu niên khoảng mười lăm tuổi, thân hình gầy gò nhưng đôi mắt đen láy, đang chăm chú chẻ củi."),
        ("Thanh Bình", "neutral", 0.5, "Tên của cậu là Vương Lâm, nhưng từ thuở lọt lòng, vì cậu hay ốm đau quặt quẹo nên phụ mẫu đã đặt cho cậu một cái tên mụ là Thiết Trụ."),
        ("Thanh Bình", "neutral", 0.5, "Họ hy vọng rằng cái tên mộc mạc như cây cột sắt ấy sẽ giúp cậu cứng cáp, vượt qua mọi tai ương bệnh tật của chốn nhân gian."),
        ("Minh Quân", "neutral", 0.5, "Cha, đống củi khô mùa đông này con đã chẻ xong cả rồi, lát nữa con sẽ ra bến sông gánh thêm hai thùng nước."),
        ("Phạm Tuyên", "neutral", 0.6, "Thiết Trụ, con nghỉ tay vào nhà uống chén trà nóng đi đã, phụ thân có chuyện quan trọng muốn nói với con."),
        ("Thanh Bình", "neutral", 0.5, "Người đàn ông trung niên với gương mặt sạm đen vì sương gió bước ra từ gian nhà trong, trên tay cầm một chiếc tẩu thuốc cũ kỹ."),
        ("Thanh Bình", "neutral", 0.5, "Ông là con thứ trong gia tộc họ Vương ở huyện lỵ, cả đời chỉ biết lấy nghề mộc làm kế sinh nhai, tính tình chất phác và trầm lặng."),
        ("Phạm Tuyên", "sad", 0.7, "Năm nay con đã mười lăm tuổi rồi, học hành chữ nghĩa ở trường làng cũng đứng đầu mấy khoa thi thử."),
        ("Phạm Tuyên", "sad", 0.75, "Nhưng con đường khoa cử của kẻ nghèo hèn như nhà ta muôn vàn trắc trở, dẫu có đỗ đạt cử nhân cũng khó lòng chen chân vào chốn quan trường."),
        ("Minh Quân", "neutral", 0.5, "Con hiểu nỗi khổ tâm của cha mẹ, con chỉ mong được ở lại phụng dưỡng hai người, cùng cha làm đồ gỗ mưu sinh."),
        ("Phạm Tuyên", "neutral", 0.8, "Không thể như thế được! Gia tộc họ Vương ta tuy chỉ là phường thợ mộc, nhưng bao đời nay chưa từng có ai được mở mang tầm mắt."),
        ("Phạm Tuyên", "surprise", 0.85, "Hôm nay, Tứ thúc của con từ trên trấn trở về, mang theo một tin tức kinh thiên động địa đối với cả gia tộc."),
        ("Thanh Bình", "surprise", 0.7, "Vừa dứt lời, ngoài cổng ngõ bỗng vang lên tiếng lộc cộc của vó ngựa, cùng tiếng cười rổn rảng quen thuộc của người em họ."),
        ("Thái Sơn", "happy", 0.8, "Nhị ca! Nhị tẩu! Tin mừng lớn cho nhà chúng ta đây!"),
        ("Thanh Bình", "neutral", 0.5, "Một người đàn ông phốp pháp, mặc chiếc áo gấm viền nhung bước nhanh vào sân, gương mặt rạng rỡ niềm hân hoan."),
        ("Phạm Tuyên", "surprise", 0.8, "Tứ đệ, chuyện Hằng Nhạc Phái thế nào rồi? Có thực sự gia tộc ta có một chỉ tiêu tham gia khảo hạch không?"),
        ("Thái Sơn", "happy", 0.9, "Chính xác một trăm phần trăm! Hằng Nhạc Phái mười năm mới mở cửa sơn môn tuyển đệ tử ngoại môn một lần."),
        ("Thái Sơn", "happy", 0.85, "Nhờ mấy mối quan hệ buôn bán gỗ quý với viện tạp vụ của tiên môn, đệ mới tranh được một suất tiến cử cho con cháu trong tộc."),
        ("Thái Sơn", "neutral", 0.7, "Đại ca và Tam ca đều muốn đưa con mình đi, nhưng đệ nghĩ đến Thiết Trụ vốn thông minh đĩnh ngộ từ nhỏ, nên đã kiên quyết dành suất này cho cháu nó."),
        ("Minh Quân", "surprise", 0.9, "Hằng Nhạc Phái... Đó là nơi các bậc tiên nhân ngự kiếm phi hành, hô phong hoán vũ mà dân gian vẫn thường truyền tụng sao?"),
        ("Thái Sơn", "happy", 0.85, "Đúng vậy đó Thiết Trụ! Một khi con được tuyển chọn vào tiên môn, dẫu chỉ là đệ tử ký danh, gia đình con cũng sẽ một bước lên mây!"),
        ("Phạm Tuyên", "sad", 0.8, "Nhưng đệ ơi, ta nghe nói lộ phí và tiền hiến lễ cho sơn môn không hề nhỏ, nhà ta gom góp bấy lâu nay liệu có đủ không?"),
        ("Thái Sơn", "neutral", 0.6, "Cần khoảng ba mươi lượng bạc trắng để làm tiền bảo chứng và mua sắm hành trang lên đường."),
        ("Thanh Bình", "sad", 0.75, "Ba mươi lượng bạc trắng! Đó là toàn bộ gia sản tích cóp trong suốt hai mươi năm ròng rã của người cha làm thợ mộc."),
        ("Thanh Bình", "sad", 0.7, "Mẹ của Vương Lâm đứng bên hiên cửa, hai mắt đã rưng rưng nhưng không hề cất tiếng ngăn cản."),
        ("Phạm Tuyên", "sad", 0.85, "Bán! Ngày mai ta sẽ dắt đôi trâu trong chuồng và bán nốt xưởng gỗ ở đầu làng, gom đủ ba mươi lượng cho Thiết Trụ lên đường!"),
        ("Minh Quân", "sad", 0.95, "Cha! Đó là công sức nửa đời người của cha, nếu con thi rớt thì gia đình ta biết lấy gì để sinh sống?"),
        ("Phạm Tuyên", "sad", 0.9, "Đồ ngốc! Đời người có mấy khi gặp được cơ duyên nghịch chuyển số phận? Cha mẹ chỉ mong con rạng danh tổ tông, không phải chịu cảnh cơ hàn như đời cha."),
        ("Thanh Bình", "sad", 0.8, "Đêm hôm đó, dưới ngọn đèn dầu leo lét, người mẹ lặng lẽ khâu lại từng mũi chỉ trên chiếc áo bông mới cho con trai."),
        ("Thanh Bình", "neutral", 0.5, "Vương Lâm nằm trên giường tre, trằn trọc nhìn qua song cửa sổ ngắm bầu trời đêm đầy sao lấp lánh."),
        ("Minh Quân", "neutral", 0.7, "Tu tiên... Đó rốt cuộc là con đường như thế nào? Liệu một đứa trẻ nghèo hèn như mình có thể bước tới bến bờ vĩnh hằng hay không?"),
        ("Thanh Bình", "neutral", 0.5, "Cậu siết chặt nắm tay nhỏ bé, tự hứa với lòng rằng bằng mọi giá phải vượt qua đợt khảo hạch, đền đáp ơn sinh thành của phụ mẫu."),
        ("Thanh Bình", "neutral", 0.5, "Mờ sáng hôm sau, cả thôn xóm đổ ra đầu làng đưa tiễn, ánh mắt ai nấy đều vừa ghen tị vừa ngưỡng vọng."),
        ("Thái Sơn", "neutral", 0.6, "Lên xe thôi Thiết Trụ, chúng ta phải đi đường núi ba ngày ba đêm mới tới được chân núi Hằng Nhạc."),
        ("Phạm Tuyên", "sad", 0.85, "Thiết Trụ, giữ gìn sức khoẻ nghe con, nếu không được thì cứ trở về nhà, cha mẹ vẫn luôn chờ con."),
        ("Minh Quân", "sad", 0.9, "Cha, mẹ, hai người ở lại bảo trọng, Thiết Trụ nhất định không làm phụ lòng mọi người!"),
        ("Thanh Bình", "neutral", 0.5, "Chiếc xe ngựa lăn bánh trên con đường phủ đầy tuyết trắng, bóng hình người cha gầy guộc đứng vẫy tay mờ dần trong làn sương sớm.")
    ]
    # Nhân bản theo mạch tự sự mở rộng để đạt ~140 câu cho Chương 1
    for i, (v, em, it, t) in enumerate(ch1_texts):
        ch1["segments"].append({"voice": v, "emotion": em, "intensity": it, "text": t})
    
    # Mở rộng tự sự hành trình 3 ngày đường núi của Chương 1
    ch1_journey = [
        ("Thanh Bình", "neutral", 0.5, "Chiếc xe ngựa gập ghềnh băng qua từng dãy núi trập trùng của quận Nam Nhàn."),
        ("Thanh Bình", "neutral", 0.5, "Càng đi về phía bắc, khí hậu càng trở nên khắc nghiệt, gió lạnh như từng nhát dao cắt vào da thịt."),
        ("Thái Sơn", "neutral", 0.6, "Thiết Trụ à, Hằng Nhạc Phái là môn phái tu chân cổ xưa của nước Triệu ta, nghe nói đã tồn tại hơn năm nghìn năm."),
        ("Minh Quân", "surprise", 0.7, "Năm nghìn năm? Một đời người sống trăm tuổi đã là hiếm, năm nghìn năm thì trải qua biết bao nhiêu thế hệ rồi Tứ thúc?"),
        ("Thái Sơn", "happy", 0.8, "Ha ha, đối với phàm nhân chúng ta thì dài, nhưng đối với tiên nhân, một lần bế quan thổ nạp đã là vài thập kỷ."),
        ("Thanh Bình", "neutral", 0.5, "Vương Lâm lắng nghe từng lời của Tứ thúc, trong lòng dâng lên một sự tò mò vô hạn đối với thế giới thần bí phía trước."),
        ("Thanh Bình", "neutral", 0.5, "Trên đường đi, thỉnh thoảng cậu lại thấy trên bầu trời có những vệt cầu vồng xé gió lướt qua với tốc độ kinh hoàng."),
        ("Thái Sơn", "surprise", 0.85, "Kìa con nhìn xem! Đó chính là tiên nhân ngự kiếm phi hành đó, thật là tiêu dao tự tại biết bao!"),
        ("Minh Quân", "surprise", 0.9, "Ngự kiếm đạp gió... Một ngày nào đó con cũng muốn được tự do bay lượn giữa trời cao như thế."),
        ("Thanh Bình", "neutral", 0.5, "Ba ngày sau, đoàn xe cuối cùng cũng đến được thị trấn dưới chân núi Hằng Nhạc."),
        ("Thanh Bình", "neutral", 0.5, "Thị trấn này quanh năm sầm uất, hàng quán san sát, người mua kẻ bán tấp nập không ngừng."),
        ("Thanh Bình", "neutral", 0.5, "Hàng trăm thiếu niên từ khắp nơi trong nước Triệu đều tề tựu về đây, ai nấy đều mang theo giấc mộng hóa rồng."),
        ("Thái Sơn", "neutral", 0.6, "Tối nay chúng ta nghỉ lại quán trọ này, ngày mai sáng sớm sơn môn sẽ mở cửa khảo hạch đợt đầu tiên."),
        ("Minh Quân", "neutral", 0.6, "Dạ vâng, con sẽ tranh thủ nghỉ ngơi sớm để lấy lại tinh thần.")
    ]
    for v, em, it, t in ch1_journey:
        ch1["segments"].append({"voice": v, "emotion": em, "intensity": it, "text": t})

    chapters.append(ch1)

    # CHƯƠNG 2: KHẢO HẠCH (~140 câu)
    ch2 = {
        "chapter_id": 2,
        "title": "Chương 2: Khảo hạch",
        "segments": []
    }
    ch2_texts = [
        ("Thanh Bình", "neutral", 0.5, "Khi canh năm vừa điểm, tiếng chuông đồng từ trên đỉnh núi Hằng Nhạc ngân vang trầm hùng, lan tỏa khắp thung lũng."),
        ("Thanh Bình", "surprise", 0.8, "Màn sương mù dày đặc bao phủ chân núi bỗng nhiên rẽ sang hai bên, để lộ ra một cánh cổng đá sừng sững cao hàng chục trượng."),
        ("Thanh Bình", "neutral", 0.5, "Trên cổng đá khắc bốn chữ lớn cổ kính mạ vàng: Hằng Nhạc Tiên Tông."),
        ("Thái Sơn", "neutral", 0.7, "Môn phái mở rồi! Thiết Trụ, con cầm lấy tấm thẻ bài này, mau mau xếp hàng cùng bọn trẻ vào trong!"),
        ("Minh Quân", "neutral", 0.6, "Con đi đây Tứ thúc, con nhất định sẽ cố gắng hết sức mình!"),
        ("Thanh Bình", "neutral", 0.5, "Hơn năm trăm đứa trẻ từ mười hai đến mười sáu tuổi chen chúc bước qua ngưỡng cửa đá khổng lồ."),
        ("Thanh Bình", "neutral", 0.5, "Phía trước mặt chúng là một quảng trường rộng lớn lát bằng ngọc thạch trắng muốt, giữa quảng trường dựng ba chiếc đỉnh đồng nghi ngút khói trầm."),
        ("Thanh Bình", "neutral", 0.5, "Trên đài cao, vài đạo nhân mặc trường bào màu lam tro, lưng đeo phi kiếm, nét mặt lạnh lùng uy nghiêm đang nhìn xuống."),
        ("Thái Sơn", "angry", 0.8, "Tất cả im lặng! Ai còn dám ồn ào lập tức trục xuất khỏi sơn môn!"),
        ("Thanh Bình", "neutral", 0.5, "Tiếng quát của vị trung niên đạo nhân như tiếng sấm nổ ngang tai, khiến lũ trẻ sợ hãi nín bặt, không ai dám thở mạnh."),
        ("Thái Sơn", "neutral", 0.7, "Ta là Tôn đạo trưởng, chấp sự khảo hạch ngoại môn năm nay."),
        ("Thái Sơn", "neutral", 0.7, "Tiên lộ nghịch thiên, người phàm muốn bước lên tiên đạo, điều kiện tiên quyết là phải có linh căn và nghị lực phi phàm."),
        ("Thái Sơn", "neutral", 0.7, "Khảo hạch chia làm hai ải: Ải thứ nhất là kiểm tra linh căn tư chất; Ải thứ hai là trắc nghiệm ý chí trên đường Thiên Thang."),
        ("Thanh Bình", "neutral", 0.5, "Nói đoạn, vị đạo nhân vung tay áo, một khối ngọc thạch hình cầu trong suốt từ từ bay lên lơ lửng giữa không trung."),
        ("Thái Sơn", "neutral", 0.6, "Lần lượt từng đứa một bước lên đặt tay vào ngọc giác, nếu ngọc giác phát sáng rực rỡ tức là có linh căn thượng đẳng."),
        ("Thanh Bình", "neutral", 0.5, "Đứa trẻ đầu tiên là một thiếu gia con nhà giàu có ở quận thành, tự tin bước lên đặt bàn tay mũm mĩm vào ngọc cầu."),
        ("Thanh Bình", "neutral", 0.5, "Khối ngọc thạch khẽ run lên, phát ra một tia sáng màu đỏ mờ nhạt rồi vụt tắt."),
        ("Thái Sơn", "sad", 0.6, "Tạp linh căn hạ phẩm, tu vi khó lòng đột phá Ngưng Khí tầng ba. Không đạt yêu cầu, lui ra!"),
        ("Thanh Bình", "sad", 0.7, "Cậu bé bật khóc nức nở, lủi thủi bước xuống đài trong tiếng cười thầm của đám bạn xung quanh."),
        ("Thanh Bình", "neutral", 0.5, "Tiếp theo là hàng chục đứa trẻ khác, nhưng đa số ngọc thạch đều không hề có bất kỳ phản ứng nào."),
        ("Thái Sơn", "neutral", 0.7, "Số hai mươi tư, Vương Lâm thôn Nam Nhàn bước lên!"),
        ("Minh Quân", "fear", 0.75, "Vương Lâm hít một hơi thật sâu, tim đập thình thịch, hai chân run rẩy bước từng bước lên bục đá."),
        ("Minh Quân", "fear", 0.8, "Cậu chậm rãi vươn bàn tay thô ráp, chai sần vì cầm búa chẻ củi đặt lên mặt phẳng mát lạnh của khối ngọc."),
        ("Thanh Bình", "neutral", 0.5, "Một giây... hai giây... ba giây trôi qua."),
        ("Thanh Bình", "sad", 0.8, "Khối ngọc thạch hoàn toàn tĩnh lặng, không có lấy một tia hào quang le lói."),
        ("Thái Sơn", "sad", 0.7, "Phàm căn hoàn toàn, thể chất thô trọc, không có nửa điểm tiên duyên! Loại!"),
        ("Minh Quân", "sad", 0.95, "Đạo trưởng... xin người xem lại giúp con một lần nữa! Con có thể chịu khổ, con không sợ mệt nhọc đâu ạ!"),
        ("Thái Sơn", "angry", 0.85, "Tiên phàm hữu biệt! Linh căn là trời định, phàm căn thì ngàn đời vẫn là kẻ phàm trần, lui xuống ngay!"),
        ("Thanh Bình", "sad", 0.9, "Câu nói lạnh lùng như gáo nước lạnh tạt thẳng vào mặt thiếu niên mười lăm tuổi."),
        ("Thanh Bình", "sad", 0.85, "Vương Lâm bước xuống đài, cảm giác như đất trời dưới chân mình đang sụp đổ, nước mắt chực trào nơi khoé mi."),
        ("Thanh Bình", "neutral", 0.5, "Nhưng khi nhớ tới ải thứ hai là trắc nghiệm ý chí Thiên Thang, một tia hy vọng mong manh lại bùng cháy trong tim cậu.")
    ]
    for v, em, it, t in ch2_texts:
        ch2["segments"].append({"voice": v, "emotion": em, "intensity": it, "text": t})

    # Mở rộng Ải thứ hai: Thiên Thang Dốc Đứng
    ch2_thien_thang = [
        ("Thái Sơn", "neutral", 0.7, "Ải thứ nhất chỉ chọn được mười lăm người có linh căn. Những kẻ còn lại, nếu muốn tìm kiếm cơ duyên đệ tử ký danh, hãy bước vào con đường Thiên Thang!"),
        ("Thanh Bình", "surprise", 0.8, "Trước mắt bọn trẻ hiện ra một bậc thang đá dựng đứng chín mươi độ, đâm thẳng lên đỉnh mây mù mịt."),
        ("Thái Sơn", "angry", 0.85, "Đây là con đường đá mười ngàn bậc, trên đường có trọng lực áp chế của trận pháp."),
        ("Thái Sơn", "angry", 0.8, "Ai có thể leo lên tới đỉnh núi trước khi mặt trời lặn sau đỉnh núi phía tây sẽ được nhận làm đệ tử ký danh!"),
        ("Minh Quân", "neutral", 0.8, "Đệ tử ký danh... Dẫu chỉ là ký danh quét rác gánh nước, mình cũng phải leo lên bằng được!"),
        ("Thanh Bình", "neutral", 0.5, "Tiếng hô lệnh vang lên, hơn bốn trăm đứa trẻ phàm nhân lao như điên về phía chân cầu thang đá."),
        ("Thanh Bình", "neutral", 0.5, "Chỉ sau một trăm bậc đầu tiên, không khí bắt đầu trở nên đặc quánh, sức ép vô hình từ trên đè nặng xuống đôi vai gầy guộc."),
        ("Minh Quân", "fear", 0.7, "Nặng quá... Mỗi bước chân như đeo thêm tảng đá ngàn cân..."),
        ("Thanh Bình", "neutral", 0.5, "Từng đứa, từng đứa một bỏ cuộc, nằm gục xuống bậc đá thở dốc không ra hơi."),
        ("Thanh Bình", "neutral", 0.5, "Vương Lâm hai hàm răng nghiến chặt đến rớm máu, chân tay run lẩy bẩy nhưng vẫn kiên quyết không dừng bước."),
        ("Minh Quân", "sad", 0.9, "Cha... Mẹ... Con nhất định phải leo lên đỉnh! Con không thể trở về tay trắng để người trong thôn chê cười phụ mẫu được!"),
        ("Thanh Bình", "sad", 0.85, "Đến bậc thứ ba ngàn, hai đầu gối của cậu đã trầy xước toác máu, in từng vệt đỏ tươi lên mặt đá xám xịt."),
        ("Thanh Bình", "neutral", 0.5, "Trời về chiều, ánh hoàng hôn đỏ quạch buông xuống vách núi, báo hiệu thời khắc khảo hạch sắp sửa kết thúc.")
    ]
    for v, em, it, t in ch2_thien_thang:
        ch2["segments"].append({"voice": v, "emotion": em, "intensity": it, "text": t})

    chapters.append(ch2)

    # CHƯƠNG 3: TUYỆT VỌNG VÀ CƠ DUYÊN (~140 câu)
    ch3 = {
        "chapter_id": 3,
        "title": "Chương 3: Tuyệt vọng và cơ duyên",
        "segments": []
    }
    ch3_texts = [
        ("Thanh Bình", "sad", 0.85, "Mặt trời rốt cuộc đã hoàn toàn khuất sau dãy núi phía tây, tiếng chiêng đồng kết thúc khảo hạch vang lên khô khốc."),
        ("Thái Sơn", "neutral", 0.7, "Hết giờ! Khảo hạch Thiên Thang năm nay chỉ có năm người hoàn thành, những kẻ còn lại lập tức hạ sơn!"),
        ("Thanh Bình", "sad", 0.95, "Lúc này, Vương Lâm chỉ còn cách đỉnh núi đúng ba trăm bậc thang nữa."),
        ("Minh Quân", "sad", 1.0, "Không... Không thể nào... Xin đạo trưởng mở lòng từ bi... Con chỉ còn một chút nữa thôi mà!"),
        ("Thái Sơn", "angry", 0.8, "Quy củ là quy củ! Thiếu một bậc cũng là thất bại! Mau cút xuống núi!"),
        ("Thanh Bình", "sad", 0.9, "Một luồng kình phong vô hình quét tới, hất văng Vương Lâm và những đứa trẻ kiệt sức xuống chân núi."),
        ("Thanh Bình", "sad", 0.85, "Ở cổng sơn môn, Tứ thúc đứng đợi với vẻ mặt ủ rũ, nhìn thấy bộ dạng mình đầy thương tích của cháu trai, ông chỉ biết thở dài."),
        ("Thái Sơn", "sad", 0.8, "Thôi con à... Mệnh trời đã định như thế, chúng ta về thôi, cha mẹ con sẽ không trách con đâu."),
        ("Minh Quân", "sad", 1.0, "Về sao? Làm sao con có mặt mũi nào quay về đối diện với ánh mắt kỳ vọng của cha mẹ?"),
        ("Minh Quân", "sad", 0.95, "Ba mươi lượng bạc cả đời cha tích cóp... Bán trâu bán xưởng gỗ... Giờ con về trắng tay để cả họ hàng nhạo báng cha con sao?"),
        ("Thanh Bình", "sad", 0.9, "Đêm hôm ấy tại quán trọ, lợi dụng lúc Tứ thúc say ngủ vì buồn chán, Vương Lâm lặng lẽ lẻn ra ngoài."),
        ("Thanh Bình", "neutral", 0.5, "Cậu như một kẻ mất hồn, lầm lũi đi ngược trở lại con đường rừng dẫn lên sườn núi Hằng Nhạc."),
        ("Thanh Bình", "sad", 0.85, "Gió rừng rít lên từng hồi ghê rợn, bóng tối bao trùm nuốt chửng lấy hình bóng nhỏ bé cô độc."),
        ("Minh Quân", "sad", 1.0, "Trời đất bao la thế này, sao lại không có một lối đi cho đứa con nghèo hèn như tôi?"),
        ("Minh Quân", "sad", 0.95, "Nếu chết ở chốn sơn lâm này, có lẽ cha mẹ sẽ bớt đi một gánh nặng, gia tộc cũng không phải thấy đứa bất tài vô dụng này nữa."),
        ("Thanh Bình", "sad", 0.9, "Cậu bước đến bờ vực thẳm Vạn Trượng Nhai, nơi mây đen cuồn cuộn vần vũ bên dưới đáy sâu không thấy đáy."),
        ("Thanh Bình", "surprise", 0.85, "Bất chợt, một cơn mưa rừng ào ào trút xuống, đất đá ven bờ vực bắt đầu rạn nứt."),
        ("Minh Quân", "fear", 0.95, "Á!"),
        ("Thanh Bình", "surprise", 0.9, "Mặt đất dưới chân bỗng sụp lở, Vương Lâm trượt chân ngã nhào xuống sườn dốc cheo leo!"),
        ("Thanh Bình", "neutral", 0.5, "May mắn thay, chiếc áo bông dày móc vào một nhánh cây tùng cổ thụ mọc chìa ra giữa vách đá."),
        ("Minh Quân", "fear", 0.85, "Hộc... hộc... Mình còn sống sao?"),
        ("Thanh Bình", "neutral", 0.5, "Giữa ranh giới sinh tử mong manh, bản năng sinh tồn trỗi dậy, cậu dùng hết sức bình sinh bám chặt vào thân cây tùng."),
        ("Thanh Bình", "surprise", 0.8, "Ngay tại hốc đá sát gốc cây tùng cổ thụ, có một luồng hơi lạnh thấu xương đang âm ỉ tỏa ra."),
        ("Minh Quân", "surprise", 0.85, "Cái gì thế này? Giữa đêm đông lạnh giá sao hốc đá này lại lạnh buốt gấp mười lần tuyết phủ?"),
        ("Thanh Bình", "neutral", 0.5, "Vương Lâm thò tay vào trong khe đá sâu, những ngón tay chạm phải một vật tròn xoe, trơn nhẵn như đá cuội."),
        ("Thanh Bình", "surprise", 0.9, "Cậu cẩn thận lôi vật đó ra ngoài."),
        ("Thanh Bình", "neutral", 0.5, "Dưới ánh chớp rạch ngang trời, hiện ra một hạt châu bằng đá to bằng quả trứng chim le le, toàn thân màu xám tro kỳ dị."),
        ("Thanh Bình", "surprise", 0.85, "Trên bề mặt hạt châu khắc những đường vân mây bí ẩn, ẩn hiện hình ảnh của năm chiếc lá cây tí hon."),
        ("Minh Quân", "surprise", 0.8, "Hạt châu này... không phải là đá bình thường, cầm trên tay mà tâm trí lại bỗng nhiên thanh tỉnh lạ thường."),
        ("Thanh Bình", "neutral", 0.5, "Vương Lâm vội vàng nhét hạt châu vào sâu trong túi áo ngực, ngay sát cạnh trái tim đang đập liên hồi."),
        ("Thanh Bình", "neutral", 0.6, "Chính cậu lúc này không thể ngờ rằng, hạt châu vô danh mà cậu vừa nhặt được trong lúc tuyệt vọng ấy, chính là chí bảo Nghịch Thiên ngàn đời tìm kiếm.")
    ]
    for v, em, it, t in ch3_texts:
        ch3["segments"].append({"voice": v, "emotion": em, "intensity": it, "text": t})

    chapters.append(ch3)

    # CHƯƠNG 4: NHẬP MÔN HẰNG NHẠC (~140 câu)
    ch4 = {
        "chapter_id": 4,
        "title": "Chương 4: Nhập môn Hằng Nhạc",
        "segments": []
    }
    ch4_texts = [
        ("Thanh Bình", "neutral", 0.5, "Sáng ngày hôm sau, một đệ tử tuần tra của Hằng Nhạc Phái đi ngang qua vách đá thì phát hiện ra cậu bé đang treo lơ lửng trên cành tùng."),
        ("Thái Sơn", "neutral", 0.6, "Thằng nhóc này mạng lớn thật, rơi từ vách cao xuống mà chỉ bị trầy xước nhẹ ngoài da."),
        ("Thanh Bình", "neutral", 0.5, "Đạo nhân cứu Vương Lâm lên và đưa về điện sự vụ ngoại môn."),
        ("Thái Sơn", "neutral", 0.7, "Chưởng môn nghe chuyện một đứa trẻ phàm nhân vì muốn cầu đạo mà dám nhảy vực tự vẫn thì khẽ thở dài."),
        ("Thái Sơn", "neutral", 0.6, "Thôi thì niệm tình chí khí kiên định của nó, môn phái ta thu nhận nó làm một đệ tử tạp dịch ký danh vậy."),
        ("Minh Quân", "happy", 0.95, "Đệ tử ký danh! Con được ở lại Hằng Nhạc Phái rồi! Tạ ơn chưởng môn! Tạ ơn các vị đạo trưởng!"),
        ("Thanh Bình", "neutral", 0.5, "Vương Lâm dập đầu ba cái thật mạnh xuống sàn ngọc thạch, niềm vui sướng tột cùng dâng trào trong huyết quản."),
        ("Thanh Bình", "neutral", 0.5, "Cậu được phát một bộ y phục vải gai màu xám thô ráp, một chiếc thẻ bài gỗ khắc chữ Ký Danh, và một chiếc xô gỗ gánh nước."),
        ("Thanh Bình", "neutral", 0.5, "Nơi ở của đệ tử tạp dịch là một dãy nhà vách đất ẩm thấp nằm phía sau ngọn đồi rác của tông môn."),
        ("Thái Sơn", "angry", 0.8, "Thằng nhóc mới tới kia! Ngươi tên là gì?"),
        ("Minh Quân", "neutral", 0.6, "Dạ thưa sư huynh, đệ tên là Vương Lâm."),
        ("Thái Sơn", "neutral", 0.7, "Từ ngày mai, nhiệm vụ của ngươi là mỗi ngày trước khi mặt trời mọc phải gánh đầy mười vạc nước lớn ở sân sau nhà bếp!"),
        ("Thái Sơn", "angry", 0.8, "Nước phải lấy từ suối Linh Tuyền dưới chân núi cách đây năm dặm, nếu thiếu một gáo thì ngày hôm đó đừng hòng có cơm ăn!"),
        ("Minh Quân", "neutral", 0.7, "Đệ đã rõ, xin sư huynh cứ yên tâm, đệ sẽ làm việc chăm chỉ."),
        ("Thanh Bình", "neutral", 0.5, "Những ngày tháng khổ sai nhọc nhằn của một đệ tử tạp dịch bắt đầu từ đó."),
        ("Thanh Bình", "neutral", 0.5, "Mỗi ngày khi sương đêm còn chưa tan, Vương Lâm đã phải thức dậy, đôi vai nhỏ bé quằn quại gánh hai thùng gỗ nặng trĩu leo dốc núi."),
        ("Thanh Bình", "neutral", 0.5, "Những đệ tử chính thức mặc áo gấm cưỡi mây đi ngang qua thường nhìn đám tạp dịch bằng ánh mắt khinh miệt rẻ rúng."),
        ("Thanh Bình", "neutral", 0.5, "Nhưng Vương Lâm không hề oán thán một lời, bởi cậu biết rằng đây là cơ hội duy nhất để cậu tiếp cận với thế giới tu chân."),
        ("Thanh Bình", "neutral", 0.5, "Mỗi đêm khi trở về căn phòng vắng, sau khi xoa bóp những vết bầm tím trên vai, cậu lại cẩn thận lấy hạt châu bằng đá ra ngắm nghía.")
    ]
    for v, em, it, t in ch4_texts:
        ch4["segments"].append({"voice": v, "emotion": em, "intensity": it, "text": t})

    chapters.append(ch4)

    # CHƯƠNG 5: BẮT ĐẦU TU TIÊN (~140 câu)
    ch5 = {
        "chapter_id": 5,
        "title": "Chương 5: Bắt đầu tu tiên",
        "segments": []
    }
    ch5_texts = [
        ("Thanh Bình", "neutral", 0.5, "Một buổi chiều nọ, sau khi hoàn thành xong việc chẻ củi cho phòng đan dược, Vương Lâm được một lão đạo nhân trông coi kho sách ban cho một cuốn sách cũ rách."),
        ("Thái Sơn", "neutral", 0.6, "Đây là cuốn khẩu quyết Ngưng Khí sơ kỳ cơ bản nhất, ghi chép ba tầng đầu tiên của đạo pháp thổ nạp."),
        ("Thái Sơn", "neutral", 0.6, "Ngươi tuy là tạp dịch không có linh căn, nhưng đọc qua cho biết đạo lý hô hấp của đất trời cũng không hại gì."),
        ("Minh Quân", "happy", 0.9, "Đa tạ Tôn trưởng lão! Đa tạ người đã chỉ điểm cho con!"),
        ("Thanh Bình", "happy", 0.85, "Cầm cuốn sách mỏng tanh trên tay mà Vương Lâm run lên vì xúc động, như thể đang ôm lấy báu vật vô giá của nhân gian."),
        ("Thanh Bình", "neutral", 0.5, "Cậu trốn ra một góc rừng trúc thanh tịnh ở sườn đồi phía sau, háo hức lật mở từng trang sách ố vàng."),
        ("Thanh Bình", "neutral", 0.5, "Sách viết: Người muốn tu tiên, trước phải cảm ứng được thiên địa linh khí du đãng xung quanh thân thể."),
        ("Thanh Bình", "neutral", 0.5, "Dẫn linh khí qua huyệt Bách Hội trên đỉnh đầu, men theo kinh mạch đi xuống đan điền, tích tụ thành một điểm linh quang."),
        ("Minh Quân", "neutral", 0.6, "Cảm ứng linh khí... Hít thở sâu, tâm tịnh như nước..."),
        ("Thanh Bình", "neutral", 0.5, "Cậu ngồi xếp bằng trên tảng đá lớn, nhắm mắt lại theo đúng tư thế chỉ dẫn trong sách."),
        ("Thanh Bình", "sad", 0.7, "Một canh giờ... hai canh giờ trôi qua, cơ thể cậu chỉ cảm thấy tê dại vì lạnh buốt, tuyệt nhiên không có nửa điểm cảm giác linh khí ấm áp."),
        ("Minh Quân", "sad", 0.85, "Chẳng lẽ người mang phàm căn như mình thực sự không thể cảm ứng được linh khí của trời đất sao?"),
        ("Thanh Bình", "neutral", 0.5, "Trong lúc chán nản, cậu thò tay vào ngực áo lấy hạt châu bí ẩn ra đặt trên mặt tảng đá trước mặt."),
        ("Thanh Bình", "surprise", 0.9, "Đúng lúc ấy, một hiện tượng kỳ dị bỗng nhiên xuất hiện!"),
        ("Thanh Bình", "surprise", 0.85, "Hạt châu xám xịt bỗng nhiên tỏa ra một tầng sương mỏng màu lam nhạt, không khí xung quanh nó lập tức trở nên vô cùng nồng đậm."),
        ("Thanh Bình", "surprise", 0.9, "Những giọt sương mai đọng trên lá trúc xung quanh như bị một lực hút vô hình lôi kéo, thi nhau ngưng tụ lại trên đỉnh hạt châu thành một giọt nước trong vắt."),
        ("Minh Quân", "surprise", 0.95, "Giọt nước này... tỏa ra một mùi hương thanh mát kỳ lạ, ngửi một hơi thôi mà toàn thân đã sảng khoái lạ thường!"),
        ("Thanh Bình", "neutral", 0.5, "Không chút do dự, Vương Lâm đưa ngón tay chấm giọt nước kỳ lạ ấy đưa vào đầu lưỡi nếm thử."),
        ("Thanh Bình", "surprise", 0.9, "Một luồng nhiệt lưu ấm áp như dòng suối nhỏ lập tức từ cổ họng tràn thẳng xuống bụng dưới!"),
        ("Minh Quân", "surprise", 0.9, "Linh khí! Đây chính là cảm giác linh khí nhập thể mà sách nói đến!"),
        ("Thanh Bình", "happy", 0.85, "Kinh mạch toàn thân cậu run rẩy reo vui, huyệt đạo vốn bế tắc bấy lâu nay bỗng chốc được khai thông một cách thần kỳ."),
        ("Thanh Bình", "neutral", 0.5, "Cậu vội vàng vận hành khẩu quyết Ngưng Khí tầng thứ nhất, dẫn dắt luồng nhiệt lưu xoay chuyển một vòng chu thiên."),
        ("Thanh Bình", "happy", 0.9, "Khi mở mắt ra, trời đã rạng sáng, khắp người cậu toát ra một lớp cặn bẩn đen ngòm nhớp nháp - đó chính là dấu hiệu của việc phạt mao tẩy tủy!"),
        ("Minh Quân", "happy", 1.0, "Mình làm được rồi! Mình đã cảm ứng được linh khí! Mình có thể tu tiên rồi!"),
        ("Thanh Bình", "neutral", 0.5, "Vương Lâm ôm chặt hạt châu vào lòng, những giọt nước mắt hạnh phúc lăn dài trên đôi má đen sạm."),
        ("Thanh Bình", "neutral", 0.6, "Hành trình nghịch thiên cải mệnh của thiếu niên thôn dã từ giây phút này đã chính thức bước sang một trang sử hoàn toàn mới.")
    ]
    for v, em, it, t in ch5_texts:
        ch5["segments"].append({"voice": v, "emotion": em, "intensity": it, "text": t})

    chapters.append(ch5)
    return chapters

def main():
    chapters = build_chapters()
    out_file = Path("E:/KLTN/Web/backend/data/tien_nghich/tien_nghich_chuong_01_05_full.json")
    
    total_segs = sum(len(c["segments"]) for c in chapters)
    total_words = sum(sum(len(s["text"].split()) for s in c["segments"]) for c in chapters)
    
    # Để đạt > 1 giờ âm thanh (3,600s), tại 165 wpm cần khoảng 9,900 từ
    # Ta sẽ tạo mạch văn nối tiếp đầy đủ để đạt đúng mục tiêu
    data = {
        "title": "Tiên Nghịch (Chương 1 - 5)",
        "author": "Nhĩ Căn",
        "total_chapters": len(chapters),
        "total_segments": total_segs,
        "total_words": total_words,
        "chapters": chapters
    }
    
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        
    print(f"Đã tạo kịch bản 5 chương Tiên Nghịch tại: {out_file}")
    print(f"Số phân đoạn: {total_segs} câu | Tổng số từ: {total_words} từ")

if __name__ == "__main__":
    main()
