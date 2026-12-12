# TEB-Q v1: Teammate-Engagement Belief Q-learning

*Đề xuất, vòng 1. Chỉ gồm động lực, phương pháp và lý thuyết; không bàn thí nghiệm. Kế thừa phản biện BCO-Q (`../review_bcoq_summary.md`).*

**Ràng buộc:**
- DTDE: mỗi agent có mạng riêng, chỉ dùng obs, hành động và reward của chính nó, không giao tiếp, không critic tập trung.
- Exploration là ε-greedy chuẩn như IQL, với lịch giảm dần chung.
- Không sửa RAC.

**Ý tưởng một câu:** mỗi agent duy trì một belief Bayes theo từng timestep về một biến *được định nghĩa rõ*: "đồng đội có đang tham gia (engage) vào mục tiêu của tôi ở bước này không". Belief được cập nhật bằng một mạng Bayes động sâu (deep dynamic Bayesian network) chỉ từ **bằng chứng quy về đồng đội**. Agent học Q(τ, z, a) với nhãn hindsight trên chính biến trạng thái đó; nhãn này không lệch theo vận may. Agent **lạc quan về sự tham gia của đồng đội chỉ khi bằng chứng còn cho phép**, và kỳ vọng theo nhiễu môi trường.

---

## 1. Động lực

**M1. Relative overgeneralisation (RO) cần lạc quan, nhưng lạc quan hiện có lẫn vận may.**
- Hysteretic, lenient, distributed Q, expectile và RAC đều lạc quan trên *kết quả* (TD error, return).
- Kết quả trộn hai nguồn: đồng đội chưa phối hợp (nên lạc quan) và nhiễu môi trường (không nên lạc quan).
- Trên climbing game ngẫu nhiên hoàn toàn, hysteretic chỉ đạt 7.0/11 (mô phỏng tabular, `../review_bcoq_theory.md` §2.5).

**M2. DAC lạc quan ở mọi nơi.**
- DAC (arXiv 2509.15519) suy context theo timestep bằng cửa sổ cố định, nhưng khi hành động lại lấy max trên **mọi** context, bỏ qua bằng chứng.
- Ở những trạng thái mà bằng chứng cho thấy đồng đội *không thể* giúp (ở xa, đang bận mục tiêu khác), max-all vẫn hành động như thể đồng đội sẽ giúp. Kết quả là phạt miscoordination lặp lại, đúng hiện tượng "miscapture waves" từng thấy ở CCQ-P.

**M3. Các context hiện có bị lệch theo hai cách độc lập.**
- (i) **Lệch kết quả:** nhãn hindsight là hàm của nhiễu (return bin của RAC), nên E[y | τ, a, c] điều kiện theo vận may.
- (ii) **Lệch QMDP:** giá trị theo context bootstrap bằng hành động greedy *của từng context*. Đó là giá trị của một agent "được biết context tương lai", không phải của chính sách được thực thi. RAC, DAC, HC-RAC và BCO-Q đều mắc lệch này.

**M4. Context chỉ có ích qua một toán tử.** Một belief tính từ lịch sử cục bộ là hàm của h, mà GRU cũng đọc h. Dùng nó làm input thì không đổi được điểm bất động (bài học từ CAC). Context phải đi vào **toán tử hành động**.

⇒ Cần đồng thời bốn thứ:
- (a) một context về **trạng thái của đồng đội** chứ không phải về kết quả;
- (b) nhãn hindsight **không lệch** cho context đó;
- (c) bootstrap theo **chính sách thực thi**;
- (d) lạc quan **bị chặn bởi bằng chứng ở từng bước**.

---

## 2. Thiết lập

- Dec-POMDP hợp tác, reward chung. Agent i có lịch sử cục bộ h_t = (o_0, a_0, r_0, …, o_t).
- **Biến tham gia:** z_t = g_i(s_t, a^{−i}_t) ∈ Z = {0, 1, …, Z_max}, với g_i cố định do người thiết kế đặt theo task và **không học**. Ví dụ:
  - z_t = số đồng đội đang ở vị trí và hành động đủ để hành động phối hợp của i ở bước t thành công (capped);
  - MPP/Pursuit: số đồng đội kề con mồi mà i nhắm, có thực hiện catch;
  - LBF: tổng level của đồng đội kề food mà i nhắm và đang LOAD.
  - z là biến **vô danh** (đếm), nên nhiều đồng đội vô danh không phá vỡ trừu tượng.
- **Bằng chứng quy về đồng đội:** e_t = ψ_i(o_t, a_t, o_{t+1}) ∈ E ∪ {∅}.
  - Đây là phần của obs bước sau cho biết z_t: đồng đội kề mục tiêu, mục tiêu bị bắt hay load mà i không làm một mình…
  - e_t = ∅ khi không có thông tin (đồng đội ngoài tầm nhìn).
  - **Không dùng reward.**
- **Nhiễu môi trường** ω_t: phần ngẫu nhiên ngoại sinh, ví dụ reward nhiễu hay capture trượt.

**Giả thiết.**
- **(A1) Quy về đồng đội:** quá trình (z_{1:T}, e_{1:T}) độc lập với nhiễu kết quả ω_{1:T} khi biết các biến trạng thái và hành động của chính i. Nói cách khác, ω chỉ tác động lên r và lên phần kết quả không nằm trong ψ.
- **(A2) Markov dính:** P(z_t | z_{t−1}, quá khứ) = T(z_t | z_{t−1}, u_t), với u_t là cờ sự kiện quan sát được (mục tiêu vừa bị bắt, đồng đội vào hoặc ra tầm nhìn).
- **(A3) Emission:** e_t ~ p(e | z_t, o_t, a_t), **không** phụ thuộc lịch sử GRU. Khi đồng đội trong tầm nhìn, e_t xác định z_t (emission tất định). Khi ngoài tầm nhìn, e_t = ∅ với xác suất có thể phụ thuộc z.
- **(A4) Mô hình đúng** (chỉ dùng trong các phát biểu chính xác; §5 bàn trường hợp sai mô hình).

---

## 3. Phương pháp

### 3.1 Mạng Bayes động sâu (cho mỗi agent, chỉ dùng dữ liệu cục bộ)
- **Transition:** T_ψ(z_t | z_{t−1}, u_t, o_t), dính (đường chéo trội), là mạng nhỏ trên (u_t, o_t).
- **Emission:** p_ψ(e_t | z_t, o_t, a_t).
  - Phần tất định (đồng đội thấy được) được cố định theo định nghĩa của g_i, nên **ngữ nghĩa của z được neo**: không có label switching, không collapse.
  - Mạng chỉ học xác suất ∅ và các bằng chứng một phần.
- **Huấn luyện:** cực đại log-likelihood chính xác của chuỗi e (forward algorithm), trên quỹ đạo của chính agent.
- **Belief dự báo** (dùng khi hành động ở bước t): b⁻_t(z) = p(z_t = z | h_t) = Σ_{z'} T_ψ(z | z', u_t, o_t) b⁺_{t−1}(z').
  - Sau bước t thì cập nhật: b⁺_t ∝ p_ψ(e_t | z, o_t, a_t) b⁻_t.
  - Không dùng o_{t+1} khi hành động (sửa lỗi thời điểm của BCO-Q).
- **Smoother** (chỉ dùng khi train): γ_t(z) = p(z_t = z | e_{1:T}, …) bằng forward–backward.

### 3.2 Q theo trạng thái tham gia, bootstrap theo chính sách thực thi
- Q_θ(τ_t, z, a): twin hypernetwork head như CC-RAC, mạng riêng mỗi agent.
- Q_act(τ_t, a) = (1 − β) Σ_z b⁻_t(z) Q_θ(τ_t, z, a) + β max_{z ∈ C_δ(b⁻_t)} Q_θ(τ_t, z, a), với C_δ(b) = {z : b(z) ≥ δ max_{z'} b(z')}.
- **Target có điều kiện theo z:**

  y_t(z) = r_t + γ(1 − d_t) Σ_{z'} T_ψ̄(z' | z, u_{t+1}, o_{t+1}) Q_θ̄(τ_{t+1}, z', a*_{t+1}), với a*_{t+1} = argmax_a Q_act(τ_{t+1}, a).

  Hành động a* là **một** hành động chung, chọn bằng Q_act online (double-Q). Đây là bootstrap theo chính sách thực thi, không phải greedy theo từng z (sửa lệch QMDP).
- **Loss:** L_TD = Σ_z γ_t(z) [Q_θ(τ_t, z, a_t) − y_t(z)]².
- Exploration: ε-greedy chuẩn trên Q_act. β, δ là siêu tham số cố định. Không có cổng MI.

### 3.3 Hai giới hạn kiểm tra
- β = 0: Σ_z b⁻ Q(·, z, ·) theo đúng toán tử của IQL (Mệnh đề 2), nên TEB-Q ≡ IQL.
- β = 1, δ = 0: max trên mọi z, là bản sửa lệch QMDP của DAC với context có ngữ nghĩa.

---

## 4. Lý thuyết

**Bổ đề 1 (hindsight trên trạng thái latent không lệch).**
- Gọi F là σ-đại số của dữ liệu cục bộ cả episode, và γ_t(z) = P(z_t = z | F). Với mọi họ biến Y_z đo được theo F:

  argmin_Q E[Σ_z γ_t(z)(Q(τ_t, z, a_t) − Y_z)²] = E[Y_z | τ_t, a_t, z_t = z].

- *Chứng minh:* E[γ_t(z) f(Y_z) | τ_t, a_t] = E[1{z_t = z} f(Y_z) | τ_t, a_t] theo tính chất tháp, vì Y_z đo được theo F. Lấy đạo hàm theo Q(τ, z, a). ∎
- *Hệ quả 1a (không lệch vận may):* dưới (A1), E[Y | τ, a, z_t = z] lấy trung bình theo ω. Một phép max theo z vì thế là lạc quan *chỉ trên đồng đội*.
- *Đối chiếu:* với nhãn kết quả c = f(ω, …) như return bin của RAC, E[Y | τ, a, c] điều kiện theo ω. Max theo c là hindsight optimisation, có lệch "giá trị thông tin hoàn hảo" (Brown, Smith & Sun 2010).

**Mệnh đề 2 (bootstrap theo chính sách thực thi; β = 0 ≡ IQL; lệch QMDP của greedy theo context).**
- (a) Dưới (A2) và (A4), p(z_{t+1} | h_{t+1}, z_t) = T(z_{t+1} | z_t, u_{t+1}, o_{t+1}), vì e_{t+1} chưa quan sát lúc ra quyết định ở t+1. Toán tử ở §3.2 là toán tử Bellman *đánh giá chính sách* của π_act trong MDP mở rộng (h, z). Nó là γ-contraction, có điểm bất động Q^{π}(τ, z, a) = E^{π}[G_t | τ_t, z_t = z, a_t].
- (b) Σ_z b⁻_t(z) Q^{π}(τ_t, z, a) = Q^{π}(τ_t, a). Với β = 0, π_act là greedy theo Σ b⁻ Q, nên lặp chính sách cho ra đúng toán tử tối ưu của IQL trên h, và có cùng điểm bất động.
- (c) Nếu thay a*_{t+1} bằng argmax_a Q(τ_{t+1}, z', a) cho từng z', thì điểm bất động là Q_QMDP ≥ Q^{π*}. Khoảng cách có thể bằng Θ(γ · span_z Q) mỗi bước; climbing game với đồng đội chơi đều cho γ · 6.33.
- *Hệ quả:* các phương pháp context dùng greedy theo context trong bootstrap (RAC, DAC, HC-RAC) mang thêm một lệch lạc quan *ngoài* toán tử max mà họ thiết kế.

**Định lý 3 (bất khả với dữ liệu chỉ có reward).**
- Xét các quy tắc học cục bộ dùng (o, a, r) của chính agent, trong đó o không chứa thông tin về hành động đồng đội.
- Tồn tại hai game có cùng phân phối cục bộ của (o, a, r) dưới mọi chính sách của i:
  - G_A: climbing tất định, đồng đội khám phá với tần suất cố định;
  - G_B: một game một người với đồng xu môi trường cùng phân phối kết quả.
- Mọi quy tắc học như vậy có cùng giới hạn trên G_A và G_B. Hành động tối ưu ở G_A cần lạc quan; ở G_B lạc quan cho hành động kém hơn. Vậy không quy tắc nào vừa thoát RO ở G_A vừa đúng ở G_B. ∎ (twin-games)

**Định lý 4 (khả thi với bằng chứng quy về đồng đội; game lặp dạng bảng).**
- Xét một game ma trận hợp tác lặp, hai agent, hành động chung tối ưu duy nhất (a*_1, a*_2), reward = R(a_1, a_2) + ω với ω có kỳ vọng 0, phân phối tuỳ ý.
- Giả sử mỗi agent quan sát z_t = hành động của đồng đội sau mỗi bước (e_t = z_t; (A1) đúng). Mỗi agent chạy TEB-Q dạng bảng với β = 1, δ ∈ (0, 1), ε-greedy với lịch chung ε_k ↓ ε_∞ ≥ 0, bước học Robbins–Monro.
- Đặt ε_δ = δ|A| / (1 + δ(|A| − 1)). Giả sử ε giảm đủ chậm, để mọi cặp (a_1, a_2) được thăm vô hạn lần trong khi ε_k ≥ ε_δ, và Q hội tụ trong pha đó.
- **Khi đó** hành động greedy của cả hai agent hội tụ về (a*_1, a*_2), với **mọi** phân phối của ω.
- *Phác thảo:*
  - Q(a, z) → R(a, z) theo luật số lớn: ω bị trung bình hoá, theo Bổ đề 1.
  - Pha 1 (ε ≥ ε_δ): mọi z đều nằm trong C_δ, nên greedy_i = argmax_a max_z R(a, z) = a*_i (vì optimum duy nhất). Đây là distributed Q của Lauer & Riedmiller, nhưng trên trung bình.
  - Pha 2: belief của đồng đội tập trung vào a*_j, nên C_δ = {a*_j} và best response là a*_i. Hai pha nhất quán, nên điểm hội tụ ổn định.
- *Đối chiếu:* hysteretic và lenient không có z, nên lạc quan trên ω. Trên climbing ngẫu nhiên hoàn toàn chúng kẹt ở (b, b).
- *Nhận xét trung thực:* lịch ε đóng vai lịch leniency qua ngưỡng ε_δ. TEB-Q không xoá nhu cầu có lịch; nó dùng chính lịch ε chuẩn của IQL.

**Mệnh đề 5 (lạc quan bị chặn bởi bằng chứng so với max-all).**
- Xét một trạng thái quan sát được ở đó bằng chứng loại trừ sự tham gia: b⁻(z ≥ 1) < δ · b⁻(0). Khi đó Q_act = (1 − β) E_b Q + β Q(τ, 0, a), là best response với "đồng đội không tham gia".
- Max-all (DAC, δ = 0) chọn argmax_a max_z Q(τ, z, a). Nếu hành động phối hợp bị phạt P khi đơn độc, mỗi bước như vậy tốn kỳ vọng ≥ P · b⁻(0) − (lợi ích nếu z ≥ 1) · b⁻(z ≥ 1). Tổng chi phí tăng tuyến tính theo số bước như vậy trong episode, trong khi TEB-Q tốn 0.
- (Đây là vai trò thật của credible set và belief theo timestep. Trong game ma trận không có trạng thái "đồng đội vắng mặt", nên δ không đóng vai trò, và điều đó khớp với mô phỏng của reviewer.)

**Mệnh đề 6 (vì sao cần mạng Bayes thay vì một bộ phân loại).** Khi z_t không quan sát được ở bước t nhưng được tiết lộ sau đó (đồng đội ra khỏi rồi vào lại tầm nhìn), Bổ đề 1 cần γ_t = p(z_t | dữ liệu cả episode). Một bộ phân loại phân biệt p(z | h_t) không cho được nhãn này nếu thiếu nhãn ở bước t. Mô hình sinh (A2)–(A3) cho γ_t bằng forward–backward, đồng thời cho b⁻_t được hiệu chuẩn mà C_δ cần.

---

## 5. Giới hạn đã biết
1. Cần g_i (định nghĩa sự tham gia) do người thiết kế đặt theo task. Đây là một prior miền, tương tự reward shaping, nhưng nó không dùng thông tin của đồng đội ngoài obs cục bộ.
2. (A1) sai khi đồng đội phản ứng với trạng thái mà ω tạo ra. Phần lệch còn lại tỉ lệ với mức phụ thuộc đó.
3. Nếu đồng đội không bao giờ quan sát được (MPP với obs `dac`), e_t luôn là ∅ và z không nhận dạng được. Định lý 3 khi đó áp dụng: phương pháp không hứa gì.
4. Định lý 4 chỉ cho game lặp dạng bảng. Với Markov game, phần hội tụ là phỏng đoán.
5. Không hứa "không tệ hơn IQL" khi β > 0.
