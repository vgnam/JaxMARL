# Tổng hợp phản biện BCO-Q (2026-12-14)

Bản gốc tiếng Anh: `review_bcoq_theory.md` (lý thuyết) và `review_bcoq_method.md` (method, độ mới).

Script numpy nằm trong scratchpad: `bcoq_checks.py`, `bcoq_props.py`, `bcoq_colearn*.py`, `toy_bco_infovariant.py`. Không có lượt huấn luyện RL nào. Các số trong ví dụ đồ chơi của đề xuất được xác nhận đúng.

**Kết luận chung:** cả hai reviewer đều **từ chối bản hiện tại**. Độ mới thấp đến vừa, có hai lỗi chí mạng ở method, và không benchmark hiện có nào thoả các điều kiện mà method cần. Tuy vậy, có một lõi đáng giữ (§4).

## 1. Lỗi chí mạng

1. **Mệnh đề 1 sai: nhánh (1−κ) là QMDP chứ không phải IQL.**
   - Mỗi head theo mode bootstrap bằng hành động greedy *của mode đó*. Điểm bất động vì thế là giá trị của một agent được "nhìn thấy mode của đồng đội ở mọi bước tương lai", tức QMDP.
   - QMDP không chịu bỏ công thăm dò, nên còn **dễ bị relative overgeneralisation hơn IQL**. Lời hứa "κ = 0 thì rơi về IQL" vì thế sai.
   - Độ lạc quan ngầm trong climbing game với đồng đội chơi đều là γ·6.33 mỗi bước.
   - **Cách sửa:** bootstrap bằng chính hành động được thực thi, a* = argmax Q_act(τ', ·). Khi đó κ = 0 đúng bằng IQL.
   - Điểm này áp dụng chung: RAC, DAC và HC-RAC đều bootstrap theo kiểu greedy-theo-latent, nên đều mang lệch QMDP.
2. **Lỗi thời điểm.** b_t dùng o_{t+1} và r_t, mà lúc chọn hành động hai đại lượng này chưa có. Phải hành động bằng **belief dự báo** b_{t|t−1}.
3. **Cổng κ mở vì vận may.**
   - x_t chứa r_t, nên mode có thể hấp thụ nhiễu môi trường. Khi đó κ ≈ 1 và credible max đuổi theo vận may.
   - Mô phỏng: biến thể "mode = hành động đồng đội × đồng xu môi trường" kẹt ở (b, b), được 7.3 trên 11 có thể.
   - Không có gì đảm bảo "không tệ hơn IQL".
4. **Mode "coop" không tồn tại hoặc bị loại.**
   - Dưới ε-greedy self-play, khám phá ε là ngẫu nhiên độc lập ở mỗi bước, nên không có mode "phối hợp" dính trong episode. Sự hiếm của phối hợp đến từ drift qua quá trình training.
   - Sự hiếm đó chỉ đi vào qua prior học được. Mode coop chỉ còn trong tập khả tín khi δ ≤ b₀(coop)/b₀(max), ví dụ δ ≤ 0.11 khi coop chiếm 10% thời gian.
   - Đây đúng là điều kiện thoát từng làm hỏng CCQ-P.
5. **Nguy cơ collapse.** Emission có điều kiện theo GRU, cộng với switching phụ thuộc h, dễ sụp latent giống CCQ-P. Khi đó κ → 0 và method chỉ còn là QMDP.

## 2. Phát hiện quan trọng nhất từ mô phỏng (tabular, hai agent cùng học, 100 seed)

Phần thưởng greedy mỗi bước (tối ưu = 11):

| | climbing | ngẫu nhiên một phần | ngẫu nhiên hoàn toàn |
|---|---|---|---|
| IQL | 5.1 | 5.1 | 5.4 |
| hysteretic | 10.7 | 9.6 | 7.0 |
| BCO, κ=0 (QMDP) | 6.6 | 5.8 | 6.3 |
| **BCO, κ=1** (mode = hành động đồng đội quan sát được) | **11.0** | **11.0** | **11.0** |
| BCO "luck" (mode lẫn nhiễu môi trường) | 11.0 | 7.3 | 7.3 |

**Nhưng BCO-Q thắng vì những lý do khác với lý do đề xuất nêu:**
- Episode dài 1 bước (T = 1) vẫn đạt 11, nên **độ dính, SPRT và Mệnh đề 3 không đóng vai trò gì**.
- δ = 0 cho kết quả bằng δ = 0.2, nên **tập khả tín không đóng vai trò gì**.
- Nhánh belief-mean thất bại như IQL, nên **chính belief cũng không đóng vai trò gì**. Thứ có tác dụng là toán tử lạc quan.
- Thực chất BCO-Q là **optimistic joint-action learner**: JAL của Claus & Boutilier 1998 cộng lạc quan kiểu distributed-Q của Lauer & Riedmiller 2000.
- Nó bền với nhiễu môi trường vì **điều kiện theo hành động đồng đội quan sát được, không theo reward**.
- **Lịch ε chính là lịch leniency:** hành động không-greedy của đồng đội còn khả tín khi ε ≥ δ|A| / (1 + δ(|A|−1)), tức 0.43 với |A| = 3 và δ = 0.2. Vì vậy câu "không cần lịch leniency" là sai.

**Khi hành động đồng đội bị ẩn** và chỉ có reward (MPP với obs `dac`), bổ đề twin-games áp dụng. Không toán tử cục bộ nào, kể cả BCO-Q, đảm bảo được việc thoát relative overgeneralisation.

## 3. Các vấn đề khác

**Lý thuyết:**
- Mệnh đề 2 tầm thường và chỉ một chiều.
- Mệnh đề 3 sai dấu ở số hạng prior: với b₀(c⁺) = 0.9, công thức cho −1.73 bước, trong khi giá trị đúng là 11.2. Ngoài ra, với ρ > 0 chi phí vẫn tăng tuyến tính theo T: ở ρ = 0.2, mode lạc quan còn khả tín 121/200 bước.
- Mệnh đề 5 rỗng (cận 0.72 × span), và RAC cũng thoả cận này.
- Mệnh đề 6 là kết quả đã biết: cửa sổ được tinh chỉnh chỉ kém filter 1.15–1.22 lần.

**Theo môi trường** (đọc trực tiếp code env):

| Env | Mode đồng đội | Kết luận |
|---|---|---|
| MPP `dac` | Nhận dạng được chính xác từ reward | Thông tin này = IQL + r_{t−1}, vốn đã đạt 91.8 ở P=0.3 |
| LBF | Phần lớn đã nằm sẵn trong lịch sử GRU | Thừa |
| Pursuit | Không nhận dạng được: 8 agent vô danh, `catch` trông giống `stay`, reward cộng sự kiện trên cả bản đồ | Rủi ro cao |

**Không benchmark hiện có nào có đủ năm điều kiện:**
- (a) latent dính;
- (b) ẩn khỏi lịch sử lúc hành động;
- (c) nhận dạng được bằng bằng chứng quy về đồng đội;
- (d) quyết định relative overgeneralisation;
- (e) có nhiễu môi trường.

**Độ mới:**
- HMM dính cho context switch đã có (Ren et al., ICLR 2022, arXiv 2202.06557). Deep BPR+ (NeurIPS 2018) và MeLIBA cũng gần.
- Lạc quan trên tập khả tín là OFU kinh điển.
- Zhai et al. (IJCAI 2023) khác setting (thấy hành động đồng đội, dùng PPO) nhưng phải trích dẫn.
- BCO-Q thực chất là phiên bản 2 của CCQ-P.

**Baseline có thể giết paper:**
- IQL + r_{t−1};
- leniency/expectile;
- upper-CVaR của return;
- BQL/MMQ;
- DAC + tập khả tín (không HMM);
- HC-RAC 35.8 trên Pursuit p=−1;
- ablation K = 1 / κ = 0.

## 4. Phần đáng giữ

- **S1. Bổ đề hindsight-latent.** Nếu smoother là posterior đúng của một *trạng thái latent của đồng đội*, thì target hồi quy có trọng số smoother cho đúng E[y | τ, a, c], **không lệch vận may**.
  - Hindsight trên *kết quả* (return bin của RAC) thì lệch.
  - Bổ đề này cho một cách phân loại có nguyên tắc: hindsight trên trạng thái thì đúng, hindsight trên kết quả thì lệch.
- **Bổ đề lệch QMDP** cho dòng context-MARL: giá trị có điều kiện theo context hindsight phải bootstrap bằng chính sách thực thi. Có phản ví dụ bằng số.
- **S3. Cặp khả thi / bất khả** (làm context *bắt buộc* một cách chứng minh được):
  - *Bất khả:* nếu dữ liệu cục bộ chỉ có reward, mọi toán tử cục bộ hoặc bị relative overgeneralisation, hoặc đuổi theo vận may, trên một cặp game sinh đôi.
  - *Khả thi:* lạc quan trên một thống kê **quy về đồng đội** φ (độc lập với nhiễu môi trường), với lịch ε chuẩn, hội tụ về hành động chung tối ưu **với mọi phân phối nhiễu reward**. Hysteretic và lenient thì thất bại (7.0).
  - Nối hai nửa lại: context quy về đồng đội là **cần và đủ** để thoát relative overgeneralisation một cách bền với nhiễu.

**Biến thể được đề xuất: EB-DAC / TEB-Q.**
- Latent "đồng đội có đang tham gia vào mục tiêu của mình ở bước này không".
- Emission không phụ thuộc h, chỉ dùng đặc trưng quy về đồng đội.
- Hành động bằng belief dự báo, bootstrap bằng chính sách thực thi, prior b₀ phẳng cố định.
- δ → 0 cho lại đúng DAC.
- Cần một benchmark mới: MPP với obs thấy đồng đội cộng capture có xác suất trượt, hoặc LBF coop có phạt khi load hỏng và load nhiễu.
- Ước lượng sống sót: khoảng 35% trên benchmark dựng riêng, khoảng 15% trên benchmark chuẩn.

## 5. Đánh giá của mình

Phần **mạng belief Bayes theo timestep** là phần yếu nhất. Mô phỏng cho thấy nó không đóng góp gì khi hành động của đồng đội quan sát được. Thứ thực sự có tác dụng là **lạc quan có điều kiện theo bằng chứng quy về đồng đội**, và kết luận này trùng với hướng TF-CCRAC (`ccrac_eval_and_improvement.md` §3).

Belief chỉ có vai trò chính đáng khi φ **bị quan sát một phần** (đồng đội ra/vào tầm nhìn, `catch` trông giống `stay`, quan sát có trễ). Khi đó cần filter để ước lượng φ̂ rồi mới lấy max trên φ̂ khả tín. Baseline phải vượt qua là "max trên φ dự báo mà không có mạng belief".
