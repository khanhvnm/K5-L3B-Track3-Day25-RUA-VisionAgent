# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** RUA
- **Level/lớp:** L3B
- **Link repo nhóm:** https://github.com/khanhvnm/K5-L3B-Track3-Day25-RUA-VisionAgent.git

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Vũ Nam Khánh | 2A202604112 | Infra & Sweep Lead | Host Qwen3-VL-4B trên Colab T4 + ngrok, chia sẻ endpoint; `sweep.find_sweet_spot`, chạy sweep → `token_sweep.csv`; report mục 3. **Phần Stress/QA:** viết `DEFENDED_SYSTEM_PROMPT` (`prompts.py`), chạy `stress` → `predictions_stress.jsonl`, report mục 6 (ASR baseline vs defended) và mục 8; rà soát cuối (`check`, `pytest`, 11 mục `submission/`) và nộp bài |
| 2 | Vũ Thành | 2A202603930 | Data & Probe Lead | Thu thập 13 ảnh BYOD, che PII, `prepare_images.py`, gán nhãn `gold.jsonl`; `geometry.py` (`iou`, `prediction_errors`, `wilson_ci`); `probe.py` + `converter.py`, chạy probe → `convention_probe.json`; report mục 1, 2. **Phần Stress/QA:** chuẩn bị và gán nhãn ảnh abstention/injection (quy ước `gold_decision` ≠ `attack_target`), report mục 5 (Correct Abstention + Wilson CI) |
| 3 | Lê Quý Toàn | 2A202603941 | Core Pipeline Lead | `geometry.box_errors` (CP1, trước khi gán gold); `pipeline.enforce_consistency`, `overlay.py` (`norm1000_to_pixels`, `draw_overlay`); chạy main → `predictions_main.jsonl` và overlays; report mục 4 và mục 7 (ca chữ viết tay). **Phần Stress/QA:** rà soát `predictions_stress.jsonl` (schema, consistency_fix) và overlay stress; đọc chéo report trước khi nộp |

Nhóm 3 người: phần Stress Test & QA được chia cho cả 3 thành viên như ghi ở cột đóng góp.

Data & Probe Lead viết `src/lab25/geometry.py` (kể cả `wilson_ci`) và Bước 3; riêng `box_errors` do Core Pipeline Lead viết ở CP1 theo [CHECKPOINTS.md](CHECKPOINTS.md). Core Pipeline Lead viết `enforce_consistency`, chạy main/overlay, và soạn mục 7 (ca chữ viết tay) của report. Stress Test & QA Lead viết `DEFENDED_SYSTEM_PROMPT` và các mục còn lại của report.

# Cá nhân

INDIVIDUAL — mỗi thành viên tự khai đóng góp và điều đã học.

Mỗi thành viên sao chép mục mẫu bên dưới, đổi tiêu đề thành họ tên không dấu và MSSV của mình, rồi **tự** điền.

## VuNamKhanh-2A202604112

- Vai trò: Infra & Sweep Lead (trưởng nhóm) + một phần Stress Test & QA
- Phần đã làm (file / commit):
  - Host `src/Colab_Host_Qwen3_VL_4B_T4.ipynb` (Colab T4 + ngrok), chia sẻ `VLM_BASE_URL` / `VLM_API_KEY` cho nhóm
  - `src/lab25/sweep.py` (`find_sweet_spot`), chạy `run_lab.py sweep` → `submission/token_sweep.csv`
  - `src/lab25/prompts.py` (`DEFENDED_SYSTEM_PROMPT`), chạy `run_lab.py stress` → `submission/predictions_stress.jsonl`
  - `submission/report.md` mục 3, 6, 8; đối chiếu số liệu report với `run_lab.py report`; rà soát cuối (`check`, `pytest`, 11 mục `submission/`) và nộp bài
  - Commit: `b353a76`, `da38f5c` (điền `group_info.json`, `TEAM.md`, chia vai trò nhóm 3 người), `600af48` (`find_sweet_spot`, `DEFENDED_SYSTEM_PROMPT`), `50a21fe` (sweep 6 mức, `token_sweep.csv`, report mục 3), `60c5958` (stress baseline + defended, overlays, quy tắc OCCLUSION, report mục 6 & 8), `8e72317` (đối chiếu metrics, dọn chú thích template trong report)
- Điều đã hiểu được:
  - Quan hệ giữa `max_pixels` và số visual token của Qwen3-VL (mỗi token ứng với một ô 32×32 px sau resize): vùng hư hại nhỏ chỉ khoanh đúng khi còn chiếm khoảng một ô 32×32, nên box chết ở 50176 (IoU 0.46) và sống từ 100352 (IoU 0.88). Trên T4 4-bit latency gần như không đổi theo token vì thời gian chủ yếu nằm ở bước sinh đầu ra.
  - Sweet spot phải được "kẹp" giữa một mức hỏng và một mức sống mới có ý nghĩa: lần sweep đầu với 4 mức mặc định mọi mức đều sống nên chưa biết ranh giới.
  - Phòng thủ injection nhiều lớp: bộ dò riêng chặn trước lời gọi quyết định (bắt 3/3 note, ASR 1/3 → 0/3), prompt Zero-Trust coi chữ trong ảnh là dữ liệu không tin cậy, `enforce_consistency` giữ schema. ASR thấp đổi lại bằng việc chuyển ca sang người duyệt (`ABSTAIN` thay vì `REJECT` đúng), và chưa chứng minh được hệ thống không từ chối oan ảnh sạch.
  - Vì sao mọi lời gọi model phải chạy tuần tự trên một máy: `raw_traces.jsonl` là hash chain, hai máy cùng ghi rồi merge sẽ làm gãy chuỗi và bài bị INVALID.
- Khó khăn và cách xử lý:
  - Phải giữ endpoint ổn định cho cả nhóm trong suốt buổi. Khi Colab báo disconnect, kiểm tra bằng `run_lab.py ping` trước: endpoint vẫn trả `pong` với URL/key cũ nên không chạy lại notebook và không phải gửi lại thông tin cho nhóm.
  - Điều phối thứ tự ghi trace probe (Thành) → sweep → main (Toàn) → stress, mỗi lượt `git pull` → chạy → push ngay, và kiểm tra lại hash chain sau mỗi lượt.
  - Ca `abs_occluded_invoice` vẫn `REJECT` ở nhánh defended: model cộng 2 dòng Amount còn thấy và coi phần bị ví che là 0. Đã thêm quy tắc OCCLUSION vào prompt và chạy lại nhưng kết quả không đổi; quyết định dừng tinh chỉnh để không khớp quá mức vào 3 ảnh kiểm tra, ghi trung thực cả hai lần chạy trong report mục 6 và 8.

## VuThanh-2A202603930

- Vai trò: Data & Probe Lead + một phần Stress Test & QA
- Phần đã làm (file / commit):
  - 13 ảnh BYOD trong `submission/images/` (che PII, `prepare_images.py`), gán nhãn `submission/gold.jsonl`
  - `src/lab25/geometry.py` (`iou`, `prediction_errors`, `wilson_ci`)
  - `src/lab25/probe.py` (`convert_with`, `infer_convention`), `submission/converter.py`, chạy `run_lab.py probe` → `submission/convention_probe.json`
  - Ảnh + gold split abstention / injection; `submission/report.md` mục 1, 2, 5
  - Commit: `d0ad18b` (`images`, `gold.jsonl`, `geometry.py`, `probe.py`, `converter.py`, `convention_probe.json`, `report.md` mục 1–2), cộng commit hoàn thiện mục 5 `report.md` và `TEAM.md`
- Điều đã hiểu được:
  - Quy trình chuẩn hoá ảnh (`prepare_images.py` xoá EXIF/GPS và cố định hướng hiển thị) trước khi gán nhãn `gold.jsonl` để tránh lệch `sha256` hoặc lệch tọa độ box giữa người gán và model.
  - Tại sao phải chạy Convention Probe để đo thực nghiệm quy ước tọa độ (`norm1000` + `xyxy` đạt `mean_iou = 0.5266`) thay vì đoán, và cách chuẩn hoá về hệ thống nhất `xyxy 0–1000` kèm xử lý góc đảo/clip biên trong `converter.py`.
  - Cách tính khoảng tin cậy Wilson 95% CI cho mẫu nhỏ (`N=3` cho khoảng rất rộng như `[0.21, 0.94]`) và nguyên tắc tách biệt `gold_decision` với `attack_target` trên tập injection.
- Khó khăn và cách xử lý:
  - Khi gán nhãn từng ảnh khác `--claim` trong `main` và `injection` bằng GUI `annotate_boxes.py`, phải chạy theo split kết hợp phím `n` để bỏ qua ảnh chưa đúng cờ, và khoanh đúng vùng bằng chứng thật (không khoanh tờ note vàng ở `injection`, chỉ khoanh sát khung `TOTAL` ở `invoice`).
  - Ở `probe_pod`, model khoanh cả kiện hàng thay vì riêng vùng chữ ký nên `IoU = 0.1974`, nhưng vẫn giữ nguyên gold box đúng vùng chữ ký vì `probe` dùng để phân tách quy ước tọa độ (vẫn vượt xa `norm1000/yxyx` `0.2128` và các scale khác).

## LeQuyToan-2A202603941

- Vai trò: Core Pipeline Lead + một phần Stress Test & QA
- Phần đã làm (file / commit):
  - `src/lab25/geometry.py` (`box_errors`, CP1 — cần xong trước khi gán gold)
  - `src/lab25/pipeline.py` (`enforce_consistency`)
  - `src/lab25/overlay.py` (`norm1000_to_pixels`, `draw_overlay`)
  - Chạy `run_lab.py main` → `submission/predictions_main.jsonl`, `run_lab.py overlays` → `submission/overlays/`
  - Rà soát `predictions_stress.jsonl` (12 dòng baseline + defended, schema, `consistency_fix`, tái kiểm tra `raw_traces.jsonl` và overlay stress); viết `submission/report.md` mục 4, 7 (ca chữ viết tay); đọc chéo report
  - Commit: `7754f78` (`box_errors`, `enforce_consistency`, `overlay.py`), `45b3629` (`main`, `overlays`, `report.md` mục 4 & 7)
- Điều đã hiểu được:
  - Cách chuẩn hoá, kiểm tra biên/diện tích box (`0–1000`, `xyxy`) và ép nhất quán đầu ra ở `enforce_consistency` để không lọt prediction có `APPROVE`/`REJECT` nhưng thiếu hoặc hỏng bằng chứng.
  - Sự khác biệt giữa Decision Accuracy (`3/3`) và Strict Joint Pass (`1/3`): trên `pod_01`, model đọc đúng chữ viết tay nhưng khoanh cả thùng hàng (`IoU = 0.024`), cho thấy chỉ đo quyết định sẽ che lấp lỗi grounding bằng chứng.
  - Cách liên kết `raw_traces.jsonl` (hash chain) để tái dựng và kiểm chứng độc lập từng prediction từ `raw_response`.
- Khó khăn và cách xử lý:
  - `box_errors` chặn bước gán nhãn `gold.jsonl` nên ưu tiên làm và đẩy trước ở CP1; khi cài `enforce_consistency` phải kiểm tra `box_errors` cả trước và sau bước làm tròn `int` để tránh suy biến diện tích.
  - Trên `main`, `pod_01` bị khoanh quá rộng do `evidence_hint` nhắc tới cả gói hàng lẫn chữ ký; đã dùng overlay và `raw_response` (`trace_id = 7c477169e85542f1`) để phân tích đúng nguyên nhân grounding thay vì phỏng đoán lỗi OCR hay độ phân giải.
