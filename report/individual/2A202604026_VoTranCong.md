# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Võ Trần Công
- MSSV: 2A202604026
- Link repo: https://github.com/cong2235/K5-L3B-Track3-Day18-VoTranCong-2A202604026-MemorySystems4Agent — commit code đã chạy: `c02c062`
- Môi trường: Python 3.11.5, Windows 11, `.venv` riêng; cài `python -m pip install -r lab/config/requirements.txt` (pytest 8.4.2, tabulate, python-dotenv). Chạy hoàn toàn offline.
- Tái hiện: `python lab/tools/check_frozen.py`, `python lab/tools/test_lab.py -q`, `python lab/src/benchmark.py`. Log ở `lab/results/`.

## Thiết kế CP1–CP3

**Ba lớp memory** (code ở [lab/src/memory_store.py](../../lab/src/memory_store.py), [agent_advanced.py](../../lab/src/agent_advanced.py)):

1. *Within-session*: `CompactMemoryManager` giữ các message gần nhất theo thread.
2. *Persistent*: `UserProfileStore` ghi `User.md` riêng từng user, đọc lại được ở instance/thread mới.
3. *Compact*: khi context (summary + message) vượt `threshold_tokens` và có hơn `keep_messages` message, phần cũ được gộp vào summary, giữ nguyên `keep_messages` message cuối.

- **Estimator**: `ceil(len(text.strip()) / 4)`, 0 cho chuỗi rỗng; dùng chung cho cả hai agent và mọi counter.
- **Định dạng hồ sơ**: markdown có cấu trúc, mỗi dòng `- <nhãn>: <giá trị>` theo `PROFILE_FIELDS` (tên, nơi ở, nghề, style, quan tâm, đồ uống, món ăn, thú cưng). Fact đơn trị bị ghi đè bởi bản mới nhất; fact dạng danh sách (style, quan tâm) được hợp lại. Chỉ ghi file khi nội dung thật sự đổi.
- **Correction/nhiễu** (`extract_profile_updates`): bỏ câu hỏi/truy vấn; tách mệnh đề theo dấu phẩy; địa danh chỉ là nơi ở khi đứng sau "ở/tại", loại "không còn ở X", "họp ở X", và mệnh đề chứa "chỉ là/đùa/nơi đi họp". Nghề nghiệp nhận theo tiền tố "làm/là/chuyển sang", loại "không còn làm/là X". Trong cùng message, mệnh đề sau thắng.
- **Tách user/thread**: mỗi user một thư mục, id không an toàn được chuẩn hóa kèm hash SHA-1 ngắn (hai id khác nhau không đụng file, `../../outside` không thoát root). Compact state tách theo `thread_id`.
- **Summary kế thừa**: state mỗi thread giữ `facts` tích lũy và tối đa 6 snippet 60 ký tự, nên summary ngắn dần so với lịch sử mà vẫn giữ fact cũ qua nhiều lần compact.
- **Prompt accounting**: Baseline cộng cả thread mỗi lượt. Advanced cộng `User.md` + summary + recent (đã gồm message hiện tại, không cộng lại).
- **Phản hồi offline**: một hàm `answer_from_facts` dùng chung. Baseline lấy fact từ chính thread hiện tại, Advanced lấy từ `User.md`, nên chỉ khác phạm vi nhớ. Câu trả lời chỉ chứa giá trị hiện tại trong hồ sơ.

## Hai bảng benchmark CP4

Nguồn: [lab/results/benchmark.txt](../../lab/results/benchmark.txt). Chạy hai lần cho kết quả giống hệt (diff rỗng).

**Standard** (10 conversation, 101 lượt, 14 câu recall)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---|---|---|---|---|---|
| Baseline | 2553 | 11034 | 0 | 1.49 | 0 | 0 |
| Advanced | 2516 | 19402 | 1 | 5 | 397 | 0 |

**Long-Context Stress** (1 conversation, 16 lượt, 3 câu recall)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---|---|---|---|---|---|
| Baseline | 2626 | 21549 | 0 | 1.5 | 0 | 0 |
| Advanced | 2629 | 8663 | 1 | 5 | 278 | 9 |

- **Recall**: chuẩn hóa NFC + `casefold()`; đủ chuỗi kỳ vọng = 1, một phần = 0.5, không có = 0; trung bình theo câu.
- **Quality 0–5** = `5 × (0.7 × coverage + 0.3 × concision)`. `coverage` là tỉ lệ chuỗi kỳ vọng xuất hiện; `concision` = 1 nếu ≤ 40 từ, ngược lại `40 / số từ`. Câu rỗng hoặc `expected` rỗng = 0. Baseline vẫn được ~1.5 điểm vì câu trả lời ngắn, dù sai nội dung.
- **Token**: "Agent tokens only" cộng user + assistant một lần cho mọi thread (train và recall). "Prompt tokens" cộng toàn bộ context thực dùng mỗi lượt. Compactions cộng mọi thread kể cả recall. Memory growth là tổng size `User.md` của mọi user sau trừ trước.
- **State sạch**: mỗi agent và mỗi suite dùng `TemporaryDirectory` riêng; mỗi câu recall chạy trong thread mới; `expected_contains` chỉ đi vào hàm chấm.

## Phân tích và test CP5

- **Recall qua instance mới**: Baseline đạt 0 vì thread recall luôn trống. Advanced đạt 1.0 ở cả hai suite vì fact nằm trong `User.md`, và các correction (Đà Nẵng→Huế, backend→MLOps, Huế→Đà Nẵng ở stress) đều ra giá trị mới.
- **Standard: Advanced tốn prompt hơn (19402 so với 11034)**. Mỗi thread chỉ ~10 lượt nên chưa bao giờ vượt ngưỡng 600 token (0 compaction), trong khi Advanced còn mang thêm `User.md` ở mọi lượt. Đây là chi phí đổi lấy recall 0→1, không phải lỗi.
- **Stress: Advanced rẻ hơn (8663 so với 21549, giảm ~60%)**. 9 lần compact giữ context có giới hạn trong khi Baseline đọc lại toàn bộ lịch sử mỗi lượt.
- **Token hội thoại gần như bằng nhau** (2516 so với 2553; 2629 so với 2626): chênh lệch chỉ do độ dài câu trả lời.
- **Memory growth** là chi phí thật: 397 byte (standard) và 278 byte (stress), tăng theo số fact chứ không theo độ dài hội thoại.
- **Giới hạn**: so khớp chuỗi không nhận ra ngữ nghĩa, nên câu trả lời liệt kê cả giá trị cũ lẫn mới vẫn có thể được điểm. Kết quả offline do heuristic regex quyết định, không phản ánh chất lượng LLM thật hay hóa đơn. Summary chỉ giữ các fact mà extractor nhận ra, còn tin tức dài chỉ còn snippet 60 ký tự, tức mất chi tiết có chủ đích. Extractor phụ thuộc cách diễn đạt trong dataset (ví dụ chỉ nhận danh sách địa danh và vai trò Latin có từ "engineer/manager…").
- **Ghi chú dữ liệu**: ở conv-05, câu "Bạn biết DũngCT là ai" được trả lời nghề `backend engineer`. Điều này đúng tại thời điểm đó, vì correction MLOps chỉ đến ở conv-06.

**Bốn test cá nhân bắt buộc + ba test ngoài dataset** ([lab/tests/student/test_agents.py](../../lab/tests/student/test_agents.py)):

1. `test_user_markdown_read_write_edit`: CRUD, chỉ thay lần xuất hiện đầu, trả False khi không tìm thấy, cô lập user, size bằng số byte UTF-8.
2. `test_compact_trigger`: thread ngắn không compact, thread dài có compact, `Ngọc An` còn trong summary, thread khác độc lập.
3. `test_cross_session_recall`: instance và thread mới nhớ tên/nơi ở, Baseline thì không; correction thay giá trị cũ và một câu hỏi nhắc nơi cũ không ghi đè hồ sơ.
4. `test_compact_reduces_prompt_load_on_long_thread`: prompt Advanced < một nửa Baseline, token hội thoại hai bên lệch < 2%.
5. `test_extraction_generalises_beyond_dataset_phrasing` (ngoài dataset): đại từ tôi/em, nghề tiếng Việt, "chuyển từ X vào Y", thành phố ngoài danh sách, và các ca nhiễu (FPT, "đi công tác", "bay ra … họp") không thành fact.
6. `test_name_without_the_word_ten_is_not_confused_with_a_job`: "Mình là Hùng" là tên, còn "Mình là Product Manager/sinh viên" là nghề.
7. `test_facts_about_other_people_and_dislikes_are_not_user_facts`: câu về người khác ("Sếp mình tên Minh", "Đồng nghiệp mình tên Tuấn, sống ở Hà Nội") và câu phủ định ("không thích cà phê", "ghét Java") không thành fact của user.

Log: [pytest-core.txt](../../lab/results/pytest-core.txt) (27 passed), [pytest-student.txt](../../lab/results/pytest-student.txt) (18 passed, gồm 11 test bonus ở `test_bonus.py`); chạy toàn bộ `test_lab.py -q`: 65 passed; `check_frozen.py`: 39/39 OK.

**Lỗi đã tìm và sửa**: lần chạy benchmark đầu cho Stress recall 0.67. In hồ sơ ra thì `User.md` hoàn toàn đúng, nên lỗi nằm ở bước trả lời. Câu "Sang thread mới rồi, nhắc lại giúp mình tên, nghề nghiệp…" không kết thúc bằng `?` nên bị coi là câu khẳng định và agent chỉ trả "Mình đã ghi nhận". Tôi thêm mẫu "nhắc lại giúp/cho mình" vào bộ nhận diện truy vấn, sau đó recall Stress lên 1.0 và 27 test core vẫn pass.

**Lỗi thứ hai (tìm bằng ca ngoài dataset)**: "Sếp mình tên là Minh" ghi đè tên user, "Mình không thích cà phê" lưu cà phê thành đồ uống yêu thích. Tôi sửa bằng cách bỏ các mệnh đề có chủ ngữ là người khác ("sếp/bạn/vợ/đồng nghiệp… mình") và tách "thích X nhưng ghét Y". Test end-to-end còn bắt thêm một ca: trong "Đồng nghiệp mình tên Tuấn, sống ở Hà Nội", mệnh đề thứ hai không có chủ ngữ nên vẫn nói về Tuấn, nên mệnh đề không chủ ngữ theo sau phải kế thừa chủ thể "người khác" cho tới khi gặp "mình/tôi". Benchmark và log bonus không đổi sau khi sửa.

## Bonus và tự đánh giá

Tự chấm theo [RUBRIC](../../docs/RUBRIC.md), chỉ tính phần có bằng chứng chạy: bắt buộc **~90/100**; bonus tự đánh giá **~8–9/10** (B1 +3, B2 +3, B3 +2–3: có chạy thật nhưng không đi qua provider config của lab). Hai điểm số được ghi riêng, bonus không bù phần bắt buộc.

### Bonus B1 — confidence threshold (có tác dụng thật)

Code: `fact_confidence`, `extract_scored_updates`, `extract_confident_updates` trong [memory_store.py](../../lab/src/memory_store.py); `AdvancedAgent` chỉ ghi fact có độ tin cậy ≥ `config.confidence_threshold` (mặc định 0.7). Độ tin cậy là heuristic: cơ sở 0.75, +0.2 nếu có từ khóa tường minh ("tên mình là", "đang sống ở", "yêu thích là", "đang làm"), −0.4 với fact định danh bị rào đón ("hình như", "có lẽ", "nếu", "dự định"…). Style/sở thích không bị phạt rào đón, vì "nếu có thể hãy trả lời ngắn" vẫn là preference thật.

Đối chứng trên 11 câu có nhãn (6 fact thật, 5 fact không chắc chắn), log [bonus.txt](../../lab/results/bonus.txt):

| Ngưỡng | Fact thật được lưu | Fact sai được lưu |
|---|---|---|
| 0 (tắt) | 6/6 | 5/5 |
| 0.7 (mặc định) | 6/6 | 0/5 |
| 0.95 | 4/6 | 0/5 |

End-to-end: sau "đang sống ở Huế" rồi "Hình như mình sắp chuyển về Đà Lạt", agent ngưỡng 0 trả **Đà Lạt** (sai), ngưỡng 0.7 trả **Huế**. Ngưỡng quá cao (0.95) bắt đầu bỏ cả fact thật nhưng diễn đạt yếu ("Gọi mình là Hùng", "nuôi con mèo tên Mun"), nên có đánh đổi precision/recall. Ngưỡng mặc định không làm đổi benchmark chính (bảng ở trên giữ nguyên byte).

### Bonus B2 — memory decay có kiểm soát

Code: `UserProfileStore.tick/decay`, `fact_strength`; bật bằng `AdvancedAgent(..., decay_half_life=N)` (mặc định tắt). Đồng hồ là bộ đếm lượt của từng user, nên kết quả xác định (không dùng thời gian thật). Metadata lưu ở `Meta.json` cạnh `User.md`. Độ mạnh = `min(1, 0.5 × số lần nhắc) × 0.5^(số lượt kể từ lần nhắc cuối / half-life)`; fact dưới 0.25 bị quên. Chỉ các trường mềm (sở thích, đồ uống, món ăn, thú cưng) có thể mờ đi; tên, nơi ở, nghề, style không bao giờ mờ vì chúng chỉ đổi khi có correction.

Timeline 30 lượt (Python được nhắc ở lượt 1, 5, 9, 13; thú cưng "Mun" chỉ nói một lần ở lượt 1; hỏi ở lượt 30):

| Half-life | Nhớ tên | Nhớ Python | Nhớ thú cưng | `User.md` (byte) |
|---|---|---|---|---|
| tắt | có | có | có | 95 |
| 20 | có | có | không | 67 |
| 10 | có | có | không | 67 |
| 5 | có | không | không | 28 |

Tác động: decay làm `User.md` nhỏ lại tới 70% (memory growth thấp hơn) và fact được nhắc lặp lại sống lâu hơn fact nhắc một lần. **Rủi ro**: thú cưng vẫn đúng nhưng bị quên chỉ vì không được nhắc lại; half-life quá ngắn (5) còn làm mất cả sở thích Python. Vì vậy decay mặc định tắt, chỉ áp dụng cho trường mềm, và `Meta.json` không được tính vào `memory_file_size` (chỉ đo `User.md`).

### Bonus B3 — live mode với model thật (Amazon Bedrock)

**Thiết kế.** `model_provider.py` bị khóa và không có provider Bedrock, nên tôi viết client `BedrockChat` (boto3, Converse API) trong [agent_advanced.py](../../lab/src/agent_advanced.py). Đây là điểm lệch so với yêu cầu "dùng provider config" của rubric. Model: `global.anthropic.claude-haiku-4-5-20251001-v1:0`, region `ap-southeast-2`, temperature 0, tối đa 300 token output. Khóa AWS chỉ đọc từ biến môi trường (`--env-file` trỏ tới file ngoài repo); log chỉ in model id/region, và tôi đã kiểm tra log không chứa giá trị khóa nào. Live chỉ bật khi đặt `LIVE_PROVIDER=bedrock` hoặc truyền `live_chat`, luôn tắt khi `LAB_FORCE_OFFLINE=1`, nên người chấm chạy core không cần khóa.

Phần memory (trích fact, `User.md`, compact) dùng **cùng code** với offline; chỉ bộ sinh câu trả lời đổi sang model. Advanced gửi `User.md` + summary trong system prompt và các message recent; Baseline live là nhóm đối chứng, chỉ gửi lịch sử thread hiện tại. Nếu API lỗi, agent trả câu offline và đếm `live_failures` (lần chạy này: 0).

**Đối chứng offline/live** (cùng dữ liệu, cùng giao thức; log [live_bedrock.txt](../../lab/results/live_bedrock.txt), tái hiện: `pip install boto3` rồi `python lab/src/live_eval.py --env-file <file .env>`):

| Suite | Agent | Prompt tokens (ước lượng) | Recall | Quality | Compactions | Input token API thật | Output token API thật | Chi phí ước tính (USD) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Standard | Baseline offline | 11034 | 0 | 1.49 | 0 | – | – | 0 |
| Standard | Advanced offline | 19402 | 1 | 5 | 0 | – | – | 0 |
| Standard | Baseline live | 33316 | 0.07 | 1.72 | 0 | 71438 | 10431 | 0.124 |
| Standard | Advanced live | 48135 | 1 | 5 | 7 | 101154 | 10880 | 0.156 |
| Stress | Baseline live | 41464 | 0 | 1.5 | 0 | 76438 | 4623 | 0.100 |
| Stress | Advanced live | 13704 | 1 | 5 | 28 | 22703 | 3961 | 0.043 |

Chi phí tính theo giá giả định $1/MTok input, $5/MTok output cho Haiku 4.5; tổng cả lần chạy ≈ 0.42 USD, 268 lượt gọi, khoảng 6 phút.

**Nhận xét.**
- Recall của Advanced giữ 1.0 khi đổi sang model thật: persistent memory, không phải câu trả lời viết tay, là thứ tạo ra recall. Baseline live gần như 0.
- Câu trả lời thật dài hơn nhiều (agent tokens ~2.5k → ~7k), nên compact được kích hoạt cả ở Standard (7 lần) và Stress (28 lần).
- Trên Stress, Advanced dùng **ít hơn 70% input token thật** so với Baseline (22.7k so với 76.4k). Trên Standard thì ngược lại, Advanced tốn hơn ~40% vì system prompt kèm hồ sơ ở mọi lượt. Đánh đổi ngắn/dài thấy được cả trên hóa đơn thật.
- **Giới hạn của chấm chuỗi lộ rõ hơn**: hai câu 0.5 điểm của Baseline live là do model lặp lại từ trong câu hỏi ("DũngCT", "Huế") khi nói "chưa biết". Model cũng thêm chi tiết sai mà điểm không bắt được: "mì Quảng… đặc trưng của Huế", "product manager là thông tin cũ" (thực ra là câu đùa), và một lần trả lời ở ngôi thứ nhất như thể là người dùng ("Mình là DũngCT…").
- **Rủi ro**: tốn phí theo token; gửi hồ sơ người dùng ra dịch vụ ngoài (chỉ dùng dữ liệu mẫu); kết quả không lặp lại tuyệt đối dù temperature 0; phụ thuộc mạng/quota (có fallback offline).

Mười một test bonus: [test_bonus.py](../../lab/tests/student/test_bonus.py) (B3 test bằng chat giả: profile có trong system prompt, thread mới không lộ lịch sử, Baseline chỉ thấy thread của nó, fallback khi lỗi, ghép lượt cho Converse).

| Mã | Điểm tự chấm | Lý do chính |
|---|---:|---|
| C1 | 5/5 | Estimator `ceil(len/4)`, 0 cho chuỗi rỗng, dùng chung |
| C2 | 10/10 | CRUD, edit một lần, id chuẩn hóa + hash, test path/isolation pass |
| C3 | 14/15 | Giữ recent, summary kế thừa fact, prompt giảm ~60% ở stress; summary chỉ giữ fact extractor nhận ra |
| C4 | 10/10 | Nhớ cùng thread, quên thread mới, không tạo `User.md` |
| C5 | 13/15 | Recall 1.0 qua instance mới; extractor dựa regex nên có thể sót cách nói lạ |
| C6 | 8/10 | Correction/nhiễu/tách user đúng trên dataset và ca ngoài dataset; đã có ngưỡng tin cậy (B1) để chặn fact không chắc chắn |
| C7 | 9/10 | Công thức quality đơn giản (coverage + brevity), không đo ngữ nghĩa |
| C8 | 10/10 | Recall ngay sau từng conversation, thread mới, state sạch, lặp lại được |
| C9 | 5/5 | 6 test cá nhân có assertion thật (+7 test bonus riêng) |
| C10 | 9/10 | Đủ hai bảng, trade-off, giới hạn, AI/nguồn; log gắn commit `c02c062` |

Phần còn thiếu: B3 không đi qua provider config của lab (Bedrock không có trong danh sách khóa); extractor chưa hiểu ngữ nghĩa; câu trả lời có thể liệt kê cả giá trị cũ/mới vẫn được điểm chuỗi (đã tránh trong thiết kế bằng cách chỉ trả giá trị hiện tại).

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI**: Claude Code (Claude Sonnet 5.5) hỗ trợ đọc đề, viết code CP1–CP5, bonus B1/B2 và soạn báo cáo. Tôi kiểm chứng bằng test cố định, bốn test cá nhân, chạy benchmark hai lần và tự đọc hồ sơ/câu trả lời cho từng conversation.
- **Tài liệu**: các file trong `docs/` của đề bài (contracts, student_guide, SUBMISSION).
- **Khó khăn/quyết định**: chọn hồ sơ có cấu trúc để câu trả lời chỉ dùng giá trị hiện tại; tách mệnh đề theo dấu phẩy để xử lý correction và nhiễu trong cùng một câu; dùng hash cho id đã chuẩn hóa để hai user không dùng chung file; giữ snippet ngắn để summary luôn nhỏ hơn lịch sử bị nén.
