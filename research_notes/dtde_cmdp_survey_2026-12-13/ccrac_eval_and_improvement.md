# Đánh giá CC-RAC (CORRO) và hướng cải tiến (2026-12-14)

Không có lượt huấn luyện mới. Các số đều lấy từ log đã có:
- `approach-evaluation-25016f/results/own_ind_kaggle/own_ind_runs.csv`;
- `results/cac_kaggle/{lbf,nr}_adam_ind_table.csv`;
- audit `audit_ccrac.md`.

Cấu hình các run per-agent: `CCRAC_PER_AGENT=True`, `CCRAC_CORRO_NEG=cvae`, `KAPPA=0`, `ACT_MAX=False`, `PRIVATE_EPS=False`, ε chuẩn như IQL. Như vậy CC-RAC ở đây **không có lạc quan** và không có private ε.

## 1. Kết quả (per-agent; LBF/MPP: Adam, 3 seed; Pursuit: RAdam, 5 seed; giá trị cuối)

| Task | CC-RAC | HC-RAC | IQL | I2Q | CAC | RAC |
|---|---|---|---|---|---|---|
| LBF 8x8-2p-2f-coop sight 2 | 0.998 | 0.969 | 0.999 | 0.999 | 0.999 | 0.005 |
| LBF 8x8-2p-2f-coop full | **0.255** (0.46 / 0.29 / 0.01) | 0.685 | – | – | – | – |
| LBF 10x10-3p-3f sight 2 | 0.622 | 0.506 | **0.764** | 0.735 | 0.677 | 0.036 |
| LBF 10x10-3p-3f full | 0.165 | 0.192 | – | – | – | – |
| LBF 15x15-4p-3f | 0.025 | 0.018 | 0.028 | 0.020 | 0.025 | 0.018 |
| MPP no-respawn P=0 | 91.1 | 86.8 | 80.7 | 87.1 | **94.2** | 82.8 |
| MPP P=0.3 | −0.32 | −0.35 | −0.30 | −0.28 | **91.3** | 5.8 |
| MPP P=0.5 | −0.52 | −0.52 | −0.49 | −0.48 | **89.5** | −2.4 |
| MPP P=1 | −1.03 | −1.03 | −1.00 | −0.96 | −0.87 (leniency 0.5: 90.4) | −1.34 |
| Pursuit p=−0.5 | 36.6 | **37.2** | 33.7 | 27.6 | 0 | 35.8 |
| Pursuit p=−1 | 9.6 (1/5 seed học) | **35.8** (5/5) | 0 | 0 | 0 | 22.9 |
| Pursuit p=−2 | 0 | 0 | 0 | 0 | 0 | −0.12 |

Đối chứng cùng code (shared, LBF 10x10 sight 2, 5M): **tắt context 0.848 > CORRO 0.744**.

**Đọc bảng:**
- Không task nào CC-RAC thắng rõ ràng nhờ context.
  - Task dễ (8x8 sight 2, Pursuit p=−0.5): mọi phương pháp đều hoà.
  - LBF 10x10 sight 2: thua IQL 0.14.
  - Task có relative overgeneralisation (MPP P ≥ 0.3, Pursuit p ≤ −1): sụp giống IQL.
- MPP P=0 là điểm sáng duy nhất (91.1 so với IQL 80.7), nhưng **chưa có đối chứng tắt context**. Context lại đang bị collapse (§2), nên nhiều khả năng lợi thế đến từ khác biệt kiến trúc: target clamp, cách init head. CAC cũng từng thắng trên MPP mà context không đóng góp gì.
- HC-RAC thắng CC-RAC ở Pursuit p=−1 (35.8 so với 9.6). Khác biệt chính là HC-RAC có **lạc quan** (teacher max qua bank return của RAC), còn CC-RAC không có.

## 2. Vì sao context của CC-RAC không giúp

**(a) Lý thuyết (K1, Mệnh đề 4 của SCQ).**
- c_t = attention-pool trên **tiền tố của chính episode hiện tại**, tức c_t = f(h_t). Khi đó E[y | h, c, a] = E[y | h, a], nên context không thể đổi điểm bất động của TD. GRU đã đọc chính h_t đó.
- Thông tin duy nhất c có mà Q không có là **reward quá khứ**, vì input của Q chỉ gồm obs và last action. Đây cũng là nguồn khả dĩ của lợi thế trên MPP, giống phát hiện ở CAC.
- CORRO gốc dùng context cho chính sách *Markov* π(a | s, z), nên ở đó z là bộ nhớ duy nhất. Khi đã có GRU, vai trò đó thừa.

**(b) Cài đặt (audit, đã xác nhận bằng log).**
- InfoNCE có nghiệm không mang thông tin: positive luôn thật, negative luôn do CVAE sinh. Encoder chỉ cần học phân biệt "thật hay giả".
  - ||c|| ≈ 0.82–0.96 và cosine giữa các episode ≈ 0.95+, tức là collapse.
  - Độ chính xác NCE bám theo chất lượng CVAE, không bám theo thông tin về đồng đội.
- Negative không bao giờ mang reward khác (`neg_r_std` ≈ 0), nên kênh reward chung, tín hiệu đồng đội chính, bị loại khỏi phép tương phản.
- Phần lớn anchor trong LBF có kết quả tất định (không có đồng đội gần), nên mọi negative của chúng là transition không thể xảy ra.

**(c) Không có toán tử nào trên context.** Không có lạc quan nên CC-RAC không thể chữa relative overgeneralisation. Trước đây KAPPA và ACT_MAX thất bại vì lấy max trên một context nhiễu (audit F10): max trên nhiễu chỉ gây overestimation.

**Kết luận:** sửa riêng loss CORRO (negative thật từ episode khác, input chỉ gồm đặc trưng đồng đội) sẽ làm c *có thông tin*. Nhưng theo (a), một context nhân quả trong episode vẫn không đổi được điểm bất động. Mức trần thực tế là ≈ bằng lúc tắt context, cộng thêm lợi ích biểu diễn. Muốn context **cần thiết** thì phải đổi *vai trò* của context, không chỉ chất lượng của nó.

## 3. Hướng cải tiến: TF-CCRAC (Teammate-Factored CC-RAC)

### 3.1 Động lực
- Lạc quan là cách duy nhất mà context của RAC/HC-RAC đổi được điểm bất động (K2). Nhưng RAC lạc quan theo **return**, mà return trộn hai nguồn:
  1. **đồng đội** (khám phá, chưa phối hợp): *nên* lạc quan, giống ý tưởng của distributed/lenient Q;
  2. **môi trường ngẫu nhiên** (reward/transition nhiễu): *không nên* lạc quan, vì làm vậy là đuổi theo vận may, gây lệch upper-CVaR, và lệch này không giảm khi có thêm dữ liệu.
- Đây là bài toán mở kinh điển: distributed Q (Lauer & Riedmiller 2000) và lenient/hysteretic thất bại trong môi trường ngẫu nhiên vì **không tách được** hai nguồn này (Wei & Luke 2016; Palmer et al. 2018).
- Ý tưởng gốc của CC-RAC/CORRO là context chỉ mã hoá *phần do đồng đội gây ra*, nên nó chính là công cụ để tách hai nguồn đó. Cái còn thiếu chỉ là **dùng nó cho lạc quan**.

### 3.2 Phương pháp (giữ khung CC-RAC: transition encoder, aggregator, twin hypernet, bank, ACT_MAX/KAPPA đều đã có)
1. **Input của encoder chỉ gồm đặc trưng đồng đội** (đúng tinh thần CORRO), lấy từ obs của chính agent:
   - độ dời và level của các teammate slot thấy được ở cả o và o';
   - cờ xuất hiện/biến mất ở mép cửa sổ;
   - cờ "food biến mất mà mình không load".
   Bỏ vị trí tuyệt đối, level của mình, food level và **bỏ reward**, để context không chứa nhiễu môi trường.
2. **Context hindsight cấp episode:** c_e = pool qua *cả episode* (giống HC-RAC, khác CC-RAC hiện tại vốn là tiền tố). Huấn luyện bằng InfoNCE với **negative thật từ episode khác**, positive là các cửa sổ rời nhau của cùng episode, không dùng CVAE.
3. **TD:** Q(τ, c_e, a), bootstrap với cùng c_e (nhất quán theo episode).
4. **Lạc quan chỉ trên đồng đội:** hành động và bootstrap với Q⁺(τ, a) = max_{c ∈ B} Q(τ, c, a), trong đó B là bank các c_e **thật đã gặp**, không có bin rỗng. Có thể dùng KAPPA hoặc ACT_BETA để trộn với giá trị trung bình.
5. Exploration giữ ε-greedy như IQL. Không đụng RAC.

### 3.3 Mệnh đề cần chứng minh (phác thảo)
- **P1 (tách lạc quan).** Giả sử c_e là hàm của quỹ đạo hành động đồng đội và độc lập có điều kiện với nhiễu môi trường. Khi đó Q⁺ = max_{hành vi đồng đội} E_env[...]: lạc quan trên đồng đội, kỳ vọng trên môi trường.
  - Trong môi trường tất định nó trùng distributed Q, nên hội tụ về tối ưu chung trong game hợp tác tất định.
  - Trong môi trường ngẫu nhiên, nó không có lệch "giá trị thông tin hoàn hảo" mà RAC mắc phải (K2).
- **P2 (lệch còn lại).** Hành vi đồng đội phản ứng với trạng thái mà nhiễu môi trường tạo ra, nên c_e rò một phần nhiễu. Lệch bị chặn bởi I(c_e; nhiễu môi trường | τ, a), tức đúng lượng thông tin môi trường lọt vào context.
- **P3 (context cần thiết).** Bỏ context thì max trở thành rỗng và phương pháp rơi về IQL. Thay context bằng return thì rơi về RAC, có lệch vận may. Cả hai đều thay đổi điểm bất động, nên context là thành phần cần thiết chứ không phải phụ kiện.

### 3.4 Giới hạn trung thực
- Cần đồng đội **quan sát được**. MPP với obs `dac` ẩn đồng đội nên không áp dụng được, trừ khi dùng reward, mà reward lại kéo nhiễu môi trường vào.
- Max trên bank thật vẫn chịu winner's curse khi bank lớn và Q nhiễu. Cần ACT_BETA/KAPPA < 1 hoặc dùng double-Q trên bank.
- Task trình diễn cần có **nhiễu môi trường thật** (reward nhiễu, slip) cùng với relative overgeneralisation. Trên game tất định, TF-CCRAC sẽ chỉ ≈ RAC/HC-RAC.

## 4. Việc rẻ nên làm trước (không train cục bộ; chạy Kaggle khi bạn đồng ý)
1. Đối chứng `CCRAC_USE_CONTEXT=False` trên MPP P=0 per-agent, để biết 91.1 có phải nhờ context không.
2. IQL + previous reward trên MPP, để tách nguồn lợi thế (dùng chung cho cả CAC).
3. Collapse check (std của c giữa các episode / ||mean c||) trên checkpoint per-agent sẵn có.
