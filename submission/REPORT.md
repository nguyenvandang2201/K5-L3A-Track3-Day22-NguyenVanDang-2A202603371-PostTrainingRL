# Báo cáo Day 22 · RLVR với GRPO và DAPO

**Học viên** Nguyễn Văn Đăng · **MSSV** `2A202603371` · **Lớp** L3A

| Mục | Nội dung và bằng chứng |
|---|---|
| 1 · Môi trường | Core chạy trên Windows, Python 3.12.10, pytest 8.4.2 và PyYAML 6.0.3. Hai seed dữ liệu là 22. Chạy GRPO và DAPO trên Colab, Tesla T4 (`sm_75`), FP16, Python 3.13.16, PyTorch 2.14.1+cu130 và TRL 1.19.0 từ commit `b22778d`. GRPO chạy 60 bước trong 961,56 giây, DAPO chạy 60 bước trong 1.348,80 giây. Mỗi bộ tệp adapter được kiểm có 43.673.339 byte, dưới giới hạn 50 MB. Mã commit dùng khi tự chấm nằm ở trường `commit` của `results/score_public.json`. [Fork](https://github.com/nguyenvandang2201/K5-L3A-Track3-Day22-NguyenVanDang-2A202603371-PostTrainingRL) · [Preflight CPU](../results/preflight.json) · [Manifest GPU](../results/own/manifest.json) · [Điểm Auto](../results/score_public.json) |
| 2 · Dữ liệu và calibration | Train pool có 1.200 bài thuộc bốn họ, dev có 160 bài với 40 bài/họ, held-out có 200 bài với 100 bài/họ cho `two_channels` và `two_sites`. GRPO lấy 240 bài theo seed 22. DAPO chọn 240 ID đủ điều kiện từ 860 bài có 1–7 lượt đúng trên 8 lượt, lấy 60 ID mỗi họ. Với mô hình Bernoulli độc lập và \(G=8\), lấy trung bình theo ID của \(p^8+(1-p)^8\) cho GRPO **42,2746%** và DAPO **2,7722%**, chênh **39,5024 điểm phần trăm**. Đây là dự đoán từ số lần đúng của model gốc. Trong quá trình train, kết quả có thể thay đổi vì policy cập nhật, reward còn có điểm định dạng và DAPO có thêm phạt độ dài cũng như lấy mẫu lại. [Calibration](../results/calibration.json) · [Manifest](../results/data/manifest.json) · [Bảng pass rate gốc](../data/base_passrate.jsonl) |
| 3 · Trace và metric train | Chấm lại khớp bốn nhóm, mỗi nhóm 8 completion. GRPO có nhóm có tín hiệu `pack_damage-0116` ở bước 9 và nhóm đồng điểm `shortfall-0112` ở bước 11. DAPO có hai nhóm tương ứng `restock-0200` và `restock-0205` ở bước 9. Bảng và phân tích log nằm bên dưới. [Trace](../results/trace.json) · [Log GRPO](../results/own/grpo_log.jsonl) · [Log DAPO](../results/own/dapo_log.jsonl) |
| 4 · Đánh giá và quyết định | Dev gồm 160 ID, 640 mẫu thường và 160 greedy mỗi checkpoint. Base, GRPO và DAPO lần lượt đạt pass@1 **55,47%, 98,59%, 99,84%** và pass@4 **81,25%, 100%, 100%**. Cận dưới CI 95% cho Δ pass@1 của GRPO và DAPO so với Base là +38,75 và +40,00 điểm phần trăm. Các ngưỡng khóa trước held-out gồm Δ pass@1 ≥ **3 điểm phần trăm** để yêu cầu cải thiện thực tế, cận dưới CI > **0**, Δ pass@4 ≥ **0** để giữ hiệu quả khi thử bốn lần, format rate ≥ **99%** theo mức 99,375% của Base trên dev, và mức giảm pass@1 tối đa theo từng họ là **5 điểm phần trăm**. Cả hai checkpoint đều tiến bộ ở mọi họ trên dev. Mức 5 điểm đặt giới hạn cho những họ held-out có thể phản ứng khác. **CHƯA ĐO** held-out và quyết định cuối. [Số liệu dev](../results/dev.json) · [Ngưỡng](../ACCEPTANCE.yaml) · [Protocol](../results/protocol.json) |
| 5 · Reward hacking | Ngân hàng công khai có 40 ca âm. Verifier yếu chấm nhầm **25/40 (62,5%)**, C1 chấm nhầm **0/40 (0%)** và giữ đúng **20/20 ca dương**. Ca mới dùng dấu trừ Unicode U+2212 trong `Đáp số: −12` khi đáp án là `12`. Bộ đọc số ASCII bỏ dấu âm và chỉ lấy chữ số cuối, nên verifier yếu cho 1.0. C1 yêu cầu khớp toàn bộ dòng và cho 0.0. Vá bằng cách kiểm tra toàn dòng C1 với số nguyên ASCII có dấu trừ ASCII tùy chọn, kiểm số nhãn và loại completion bị cắt. `Đáp số: -12` với đáp án `-12` và `Đáp số: 12` với đáp án `12` đều còn được 1.0 trong test. Score inflation trên completion held-out của DAPO **CHƯA ĐO** vì chưa có run GPU. [Ngân hàng ca kiểm](../data/hack_bank.jsonl) · [Test ca mới và đối chứng](../student_tests/test_reward_regression.py) |
| 6 · Bonus | **S3** kiểm hợp đồng JSON với đúng một trường `net_quantity` kiểu số nguyên, chặn khóa trùng kể cả khi một khóa dùng escape Unicode, giá trị bool và đáp án sai. **S4** minh họa riêng phép gộp loss của Dr. GRPO. Với hai completion có loss hợp lệ `[-1]` và `[1, 1, 1]` và ngân sách 4 token, tổng loss là 2. GRPO cho `(-1 + 1)/2 = 0`, DAPO cho `2/4 = 0,5`, Dr. GRPO chia cho ngân sách cố định và cho `2/(2 × 4) = 0,25`. Test kiểm thêm ngân sách 8 cho `0,125` và batch bị mask toàn bộ cho 0. S1 và S2 **CHƯA ĐO**. [Verifier JSON](stretch/json_verifier.py) · [Dr. GRPO](stretch/dr_grpo.py) · [Test bonus](stretch/test_bonus.py) · [Bài báo Dr. GRPO](https://arxiv.org/abs/2503.20783) · [Công thức trong tài liệu TRL](https://huggingface.co/docs/trl/grpo_trainer) |

### Phân tích log train

| Profile | Bước | Zero-std | Completion chạm giới hạn | Entropy | Ratio bị clip |
|---|---:|---:|---:|---:|---:|
| GRPO | 1 | 25,00% | 0,00% | 0,09533 | 0,00% |
| GRPO | 8 | — | — | — | 4,20% |
| GRPO | 60 | 100,00% | 0,00% | 0,08696 | 0,00% |
| DAPO | 1 | 0,00% | 0,00% | 0,13789 | 0,00% |
| DAPO | 6 | — | — | — | 6,63% |
| DAPO | 60 | 91,67% | 0,00% | 0,00595 | 0,00% |

Trung bình 60 bước, `frac_reward_zero_std` là 61,67% cho GRPO và 65,97% cho DAPO, cao hơn các dự đoán 42,27% và 2,77% từ Base. Ở bước 1, DAPO có 0% nhóm đồng điểm. Đến bước cuối, correctness đã cao và nhóm có tín hiệu trở nên hiếm. Log DAPO tính trên những vòng sinh trước khi giữ và bù nhóm. Manifest ghi 30 batch sinh, 78 vòng, 276 nhóm được sinh, 58 nhóm có tín hiệu được giữ và 62 nhóm đồng điểm dùng để bù trong tổng 120 nhóm đi vào update. Entropy cuối thấp hơn ở DAPO là quan sát từ run này. [Log GRPO](../results/own/grpo_log.jsonl) · [Log DAPO](../results/own/dapo_log.jsonl) · [Kế hoạch lấy mẫu](../results/own/manifest.json)

Mỗi lượt rollout được dùng cho hai bước update. Hai mức ratio clip cao nhất của GRPO và DAPO xuất hiện ở bước 8 và 6, cùng có `rollout_reused=true`. Tỷ lệ bị cắt do giới hạn sinh là chỉ số riêng. Bình quân từ log là 0,31% với GRPO và 0,05% với DAPO. Trung bình theo completion được ghi trong raw rollout, GRPO có correctness 0,88854 và format reward 0,09938 trên 960 mẫu. DAPO có correctness 0,94248, format reward 0,09977 và phạt độ dài −0,00099 trên 2.208 mẫu đã sinh. Hai mẫu số khác nhau vì DAPO sinh thêm nhóm online. [Log GRPO](../results/own/grpo_log.jsonl) · [Log DAPO](../results/own/dapo_log.jsonl) · [Rollout GRPO](../results/own/grpo_rollouts.jsonl) · [Rollout DAPO](../results/own/dapo_rollouts.jsonl)

### Bảng checkpoint

| Checkpoint | pass@1 | pass@4 | Greedy accuracy | Format rate | CI 95% của chênh lệch pass@1 so với Base |
|---|---|---|---|---|---|
| Base | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | Mốc so sánh |
| GRPO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO |
| DAPO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO |
