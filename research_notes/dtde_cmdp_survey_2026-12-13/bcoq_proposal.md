# BCO-Q: Belief-Credible Optimistic Q-learning (bản nháp 2026-12-14)

**Mục tiêu:** xử lý việc context thay đổi **qua từng timestep** trong episode. Một mạng belief Bayes sâu cập nhật context ở mỗi bước, và context này **được dùng lúc inference**.

**Ràng buộc:**
- DTDE: mỗi agent có mạng riêng và chỉ dùng thông tin cục bộ.
- Exploration là ε-greedy chuẩn như IQL.
- Không sửa RAC.
- Không bàn đến thí nghiệm.

## 0. Bối cảnh: DAC/RAC xử lý context theo timestep thế nào

DAC (Li et al., arXiv 2509.15519, cùng nhóm với RAC):
- Coi context là đại lượng "thay đổi ở mỗi bước hoặc trong các khoảng ngắn" (§4.1).
- Suy context từ **cửa sổ trượt k bước cố định**, q(c_t | τ_{t−k+1:t}) (§4.2).
- Lúc thực thi **không dùng context** mà lấy max_c Q(s, a, c) (Eq. 11).
- Phần hạn chế của paper thừa nhận cửa sổ cố định làm chậm việc bắt thay đổi và đặt hướng tương lai là cửa sổ thích nghi. (Chi tiết phần hạn chế lấy từ bản tóm tắt, chưa kiểm tra nguyên văn.)

Từ đó có hai lỗ hổng:
1. Cửa sổ cố định không thích nghi. Cửa sổ nhỏ thì nhiễu, cửa sổ lớn thì trễ.
2. Max trên **mọi** context bỏ qua bằng chứng đã có. Ngay cả khi đồng đội đã cho thấy họ không phối hợp, agent vẫn hành động như thể họ sẽ phối hợp.

## 1. Bài học phải tôn trọng (từ các thứ đã làm)

**B1. Belief chỉ làm input thì không giúp.**
- Một belief b_t tính từ lịch sử cục bộ là hàm của h_t, và GRU cũng đọc h_t.
- Vì vậy E[y | h, b, a] = E[y | h, a]: TD không đổi điểm bất động. CAC đã gặp đúng điều này (ablation trên MPP: context và copula đóng góp 0).
- Mức chính sách cũng vậy. Trong ví dụ đồ chơi ở §4, hành động theo kỳ vọng của belief (bản IQL có nhớ lịch sử) đạt 66.4/69.7 so với oracle.
- ⇒ Context chỉ trở nên cần thiết khi được dùng qua một **toán tử** (lạc quan có kiểm soát), không phải như một input thêm.

**B2. CCQ-P thất bại** (HMM partner + upper-CVaR, Pursuit 2026-12-13) vì ba lý do:
- (i) emission là lớp reward, mà lớp reward đoán được từ transition của chính agent, nên các mode không tách ra và belief thành uniform;
- (ii) lạc quan trên một belief uniform gây ra các đợt miscapture;
- (iii) exploration persistent z-greedy.

⇒ BCO-Q phải:
- dùng emission **lấy đồng đội làm trung tâm** và có điều kiện theo h, a của chính agent;
- **tự rơi về IQL** khi các mode không tách được;
- giữ ε-greedy chuẩn.

## 2. Phương pháp (cho mỗi agent i; mọi mạng riêng, mọi input cục bộ)

### 2.1 Mạng belief Bayes sâu (deep switching HMM, cập nhật Bayes chính xác)
- **Latent rời rạc** c_t ∈ {1..K}: "mode hiện tại của đồng đội như agent i cảm nhận", ví dụ đồng đội đang nhắm cùng mục tiêu, đang làm việc khác, hay đang khám phá.
- **Quan sát cục bộ** x_t = φ(o_t, o_{t+1}) ⊕ r_t, với φ là đặc trưng đồng đội thấy được trong obs của i:
  - độ dời của teammate slot;
  - xuất hiện/biến mất ở mép cửa sổ;
  - food/prey biến mất mà i không tác động.
- **Chuyển trạng thái dính:** T_ψ(c_t | c_{t−1}, h_{t−1}) = (1 − ρ_ψ(h)) 1[c_t = c_{t−1}] + ρ_ψ(h) π_ψ(c_t | h).
  - ρ là tốc độ đổi mode, học được và phụ thuộc lịch sử.
  - Đây là thứ làm cho bộ nhớ **thích nghi**, thay cho cửa sổ k cố định của DAC.
- **Emission:** p_ψ(x_t | c_t, h_t, a_t), một bộ dự đoán thần kinh.
  - Có điều kiện theo h_t, a_t của chính agent, nên mode chỉ phải giải thích phần **không** đoán được từ hành vi của i. Theo Bổ đề 2 của SCQ, kernel cục bộ bất biến với chính sách của i.
  - Đây là cách sửa lỗi B2(i).
- **Filter (nhân quả; dùng khi train lẫn inference):** b_t(c) ∝ p_ψ(x_t | c, h_t, a_t) · Σ_{c'} T_ψ(c | c', h_{t−1}) b_{t−1}(c'). Đây là forward algorithm chính xác, khả vi.
- **Smoother (chỉ dùng khi train):** forward–backward cho γ_t(c) = p(c_t | x_{1:T}) và ξ_t(c, c') = p(c_t, c_{t+1} | x_{1:T}).
- **Học ψ:** cực đại log p(x_{1:T}) chính xác bằng forward algorithm, cộng một prior Dirichlet nhẹ lên tần suất dùng mode để chống sụp. Không cần VAE.

### 2.2 Q theo mode, huấn luyện bằng hindsight cấp timestep
- Q_θ(τ_t, c, a): twin hypernetwork head (như CC-RAC), không chia sẻ tham số.
- TD có trọng số theo smoother, bootstrap nhất quán theo mode:

  L_TD = Σ_c γ_t(c) [Q_θ(τ_t, c, a_t) − y_t(c)]²
  y_t(c) = r_t + γ Σ_{c'} ξ_t(c' | c) Q_θ̄(τ_{t+1}, c', argmax_{a'} Q_θ(τ_{t+1}, c', a'))

- Smoother dùng tương lai của episode, nên đây là **hindsight như RAC nhưng ở mức từng timestep**. Q(·, c, ·) trả lời câu hỏi "nếu lúc này đồng đội đang ở mode c thì hành động a đáng bao nhiêu".

### 2.3 Hành động: lạc quan trên tập belief khả tín
- Tập khả tín: C_δ(b_t) = {c : b_t(c) ≥ δ · max_{c'} b_t(c')}. Ngưỡng tương đối nên tập không bao giờ rỗng.
- Q_opt(τ_t, a) = max_{c ∈ C_δ(b_t)} Q_θ(τ_t, c, a).
- **Cổng tách mode** κ ∈ [0, 1] = Î(c; x) / log K: thông tin tương hỗ giữa mode và quan sát, ước lượng trên dữ liệu held-out.
- Hành động với:

  Q_act(τ_t, a) = (1 − κ) Σ_c b_t(c) Q_θ(τ_t, c, a) + κ Q_opt(τ_t, a)

  - Khi các mode không tách được (κ ≈ 0), phương pháp **rơi về IQL** theo B1, không lạc quan mù. Đây là cách sửa lỗi B2(ii).
  - Khi train thì cộng ε-greedy chuẩn. Khi inference thì dùng b_t của filter cục bộ, nên **context được dùng lúc inference** mà không cần giao tiếp.

## 3. Phân tích lý thuyết

**Mệnh đề 1 (belief-mean ≡ IQL).** Giả sử Q được học đúng trên mode smoothed, b_t là filter chính xác, và c_t ⟂ a_t | τ_t (hành động hiện tại của i không đổi mode hiện tại của đồng đội). Khi đó Σ_c b_t(c) Q(τ_t, c, a) = E[G | τ_t, a] = Q_IQL(τ_t, a).
- *Chứng minh:* tính chất tháp của kỳ vọng.
- ⇒ Thành phần (1 − κ) đúng là IQL. Mọi khác biệt so với IQL đến từ toán tử lạc quan. Đây là phát biểu chính thức của B1, và giải thích vì sao CAC không hưởng lợi từ belief.

**Mệnh đề 2 (kẹp độ lạc quan).** Gọi span_c Q = max_c Q − min_c Q. Khi đó:
- Q_opt − E_b Q ≤ (1 − δ · b_max) · span_c Q, với b_max = max_c b_t(c).
- *Chứng minh:* c* ∈ C_δ có b(c*) ≥ δ b_max, nên E_b Q ≥ b(c*) Q(c*) + (1 − b(c*)) min Q.
- Hệ quả:
  - δ → 0 cho max trên mọi context (DAC/RAC);
  - khi bằng chứng làm belief tập trung (b_max → 1) và δ → 1, độ lạc quan về 0.
- **Độ lạc quan tự co lại theo timestep khi bằng chứng tích luỹ.** Đây là cách BCO-Q xử lý context thay đổi trong episode.

**Mệnh đề 3 (chi phí lạc quan trong một episode bị chặn, so với tuyến tính của DAC).**
- Giả sử mode thật c⁰ khác mode lạc quan c⁺ với KL emission mỗi bước ≥ D, và mode dính trong khoảng thời gian đang xét.
- Khi đó số bước mà c⁺ còn nằm trong C_δ có kỳ vọng ≤ (log(1/δ) + log(b_0(c⁰)/b_0(c⁺))) / D. Đây là thời gian dừng của SPRT (Wald).
- Regret mỗi episode so với chính sách belief-mean ≤ span · log(1/δ) / D + O(1).
- Max của DAC không dùng bằng chứng nên regret tăng tuyến tính theo T.
- *Cần chứng minh chặt:* emission có điều kiện theo h (không i.i.d.), dùng supermartingale log-likelihood ratio.

**Mệnh đề 4 (thoát relative overgeneralisation khi cùng học, cần chứng minh).**
- Xét climbing game lặp trong episode, với đồng đội có hai mode dính: "phối hợp" (tần suất ở đầu training thấp do ε) và "khác".
- Belief-mean (IQL) đánh giá hành động phối hợp theo tần suất thấp của mode phối hợp, nên tránh nó, và đồng đội cũng tránh theo. Đó là relative overgeneralisation.
- Với BCO-Q, Q(·, phối hợp, a) học được giá trị thật của phối hợp (hindsight theo mode), và toán tử lạc quan chọn nó mỗi khi mode này còn khả tín. Agent vì thế tiếp tục thử phối hợp, và theo Mệnh đề 3 mỗi lần thử bị phạt chỉ O(log(1/δ)/D) bước.
- Phỏng đoán: với hai agent BCO-Q, động học hội tụ về cân bằng tối ưu như lenient learners (Panait et al. 2008), nhưng **không cần** lịch leniency theo thời gian.

**Mệnh đề 5 (lệch theo vận may môi trường bị chặn bởi độ dính).**
- Chuỗi mode có entropy rate H_ρ = h(ρ) + ρ log(K − 1) bit mỗi bước, nên I(c_{1:T}; nhiễu môi trường) ≤ log K + (T − 1) H_ρ.
- Phần lạc quan đến từ vận may môi trường bị chặn bởi span · √(2 I / T) (Pinsker).
- Ý nghĩa: mode dính (ρ nhỏ) không thể bám nhiễu i.i.d. mỗi bước. Đặc trưng lấy đồng đội làm trung tâm làm giảm I thêm nữa.
- So sánh: return bin của RAC mã hoá trực tiếp tổng nhiễu.

**Mệnh đề 6 (bộ nhớ thích nghi so với cửa sổ cố định).**
- Với HMM dính tốc độ ρ, filter là posterior Bayes nên rủi ro ≤ mọi ước lượng cửa sổ k.
- Cửa sổ k có lệch trễ ~ ρk và phương sai ~ 1/(kD).
- Filter tự đạt "cửa sổ hiệu dụng" ~ 1/ρ(h), và thay đổi theo ngữ cảnh vì ρ phụ thuộc h. Điều này trả lời trực tiếp hạn chế mà DAC nêu ra.

## 4. Ví dụ đồ chơi (tính chính xác, `scratchpad/toy_bco.py`)

Thiết lập:
- Episode dài 10 bước. Agent chọn a hoặc c (c an toàn, luôn được 5).
- (a, a) = 11, (a, b) = −30.
- Đồng đội ở mode "coop" (chơi a với xác suất 0.95) hoặc "other" (chơi b với xác suất 0.95), prior 0.5/0.5, mode giữ nguyên trong episode.
- Agent thấy hành động của đồng đội sau mỗi bước. δ = 0.2.

| Quy tắc hành động | coop | other | trung bình |
|---|---|---|---|
| IQL không nhớ (prior) | 50 | 50 | 50 |
| belief-mean (IQL có nhớ = Mệnh đề 1) | 84.9 | 48.0 | 66.4 |
| max mọi context (DAC/RAC) | 89.5 | **−279.5** | −95.0 |
| **credible max (BCO-Q, κ = 1)** | 89.3 | 11.4 | 50.3 |
| oracle biết mode | 89.5 | 50 | 69.7 |

**Cách đọc trung thực:**
- Khi giá trị đã học đúng, belief-mean là tốt nhất (B1). Credible max trả một "phí thử" bị chặn (11.4 so với 48), còn max của DAC trả phí không giới hạn (−279.5).
- Lợi ích của BCO-Q **không nằm ở một episode tĩnh** mà ở **động học cùng học** (Mệnh đề 4). Ở đầu training, belief-mean đánh giá thấp mode phối hợp, nên agent không bao giờ thử, và mode đó không bao giờ hình thành.
- κ và δ điều chỉnh đánh đổi này. Lịch giảm κ về 0 cuối training sẽ thu hồi được hiệu năng của belief-mean khi thực thi.

## 5. Giới hạn và rủi ro
1. **Cần mode đồng đội dính trong episode và quan sát được** (đặc trưng φ). Khám phá ε của đồng đội là i.i.d. mỗi bước nên **không** tạo mode dính. Mode dính phải đến từ ý định của chính sách greedy (mục tiêu food/prey, vai trò).
   - LBF và Pursuit có thể có loại mode này.
   - MPP với obs `dac` thì ẩn đồng đội, chỉ còn reward, nên rủi ro lặp lại CCQ-P.
2. Nếu mode không tách được thì κ → 0 và phương pháp ≡ IQL: an toàn nhưng không thắng. Phải báo cáo κ như một chẩn đoán.
3. Mệnh đề 4 mới là phỏng đoán. Mệnh đề 3 và 5 cần làm chặt (emission phụ thuộc h; bỏ i.i.d.).
4. Định vị độ mới:
   - DAC: cửa sổ cố định, max không dùng bằng chứng.
   - RAC/HC-RAC: context cấp episode.
   - CAC: belief chỉ là input.
   - CCQ-P: CVaR trên belief, emission là reward.
   - Lenient/hysteretic: lạc quan không có context.
   - BCO-Q là "lạc quan Bayes có kiểm soát bằng bằng chứng, theo từng timestep", cộng với một cổng đảm bảo không tệ hơn IQL.
