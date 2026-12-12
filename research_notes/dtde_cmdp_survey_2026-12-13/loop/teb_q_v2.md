# TEB-Q v2: Teammate-Engagement Belief Q-learning

*Vòng 2. Chỉ gồm động lực, phương pháp và lý thuyết; không có kết quả thí nghiệm. §7 trả lời từng điểm của `review_r1_theory.md` và `review_r1_method.md`.*

**Ràng buộc:**
- DTDE: mạng riêng mỗi agent, chỉ dùng obs, hành động và reward cục bộ; không giao tiếp, không chia sẻ tham số, không critic tập trung.
- Exploration là ε-greedy chuẩn của IQL, với lịch giảm dần chung.
- Không sửa RAC.

**Thay đổi chính so với v1:**
1. **Lạc quan được đưa vào TD target**, trên một tập *không phụ thuộc Q* là các mức tham gia khả thi. Toán tử thành γ-contraction, nội suy giữa IQL (β = 0) và Friend-Q / distributed-Q không lệch vận may (β = 1).
2. Nhãn z là **quan sát trước kết quả** (hành động hoặc tư thế nhìn thấy được của đồng đội), được tiết lộ ở o_{t+1}. Chỉ huấn luyện trên các bước z đã được tiết lộ, nên không còn soft label sai mô hình.
3. Bỏ credible threshold δ, thay bằng **support**. Mạng Bayes động giờ có một việc cụ thể: theo dõi support của sự tham gia khi đồng đội ra khỏi tầm nhìn.
4. Định lý khả thi cho **Markov game nhiều bước**, có định vị rõ là tổng quát hoá Friend-Q (Littman 2001) sang DTDE với bằng chứng cục bộ.

---

## 1. Động lực

**M1. RO cần lạc quan, nhưng lạc quan hiện có lẫn vận may.**
- Hysteretic, lenient, distributed Q, expectile và RAC lạc quan trên *kết quả* (TD error, return), mà kết quả trộn hai nguồn: đồng đội chưa phối hợp và nhiễu môi trường.
- Wei & Luke (JMLR 2016) và Palmer et al. (2018) gọi đây là thế lưỡng nan "stochasticity vs miscoordination", nhưng chỉ ở mức kinh nghiệm.
- Ví dụ: trên climbing game ngẫu nhiên hoàn toàn, hysteretic đạt 7.0/11.

**M2. Phân loại hindsight: trên trạng thái thì đúng, trên kết quả thì lệch.**
- Một context có ích khi nó điều kiện hoá Q theo **trạng thái hoặc hành động của đồng đội đã xác định trước nhiễu** (non-anticipative). Khi đó max theo context là lạc quan *chỉ trên đồng đội*.
- RAC dùng return bin, là kết quả. DAC suy c_t từ transition gồm cả kết quả bước t (paper nói context "chỉ có khi transition hiện tại kết thúc"). Cả hai đều điều kiện theo một phần của nhiễu.
- Bootstrap greedy theo từng context *không* phải là lỗi khi context là biến của đồng đội: đó chính là cơ chế lan truyền lạc quan qua thời gian. Nó chỉ sai khi context là kết quả.
- *Đính chính v1:* M3(ii) cũ ("lệch QMDP là lỗi") bị rút lại. Phản ví dụ hai bước của cả hai reviewer cho thấy bootstrap theo chính sách thực thi cộng với lạc quan chỉ lúc hành động kém hơn IQL: 5.0 so với 9.4.

**M3. Lạc quan phải bị chặn bởi tính khả thi.**
- DAC lấy max trên mọi context cả khi hành động lẫn trong target (Eq. 10–11), nên định giá cao cả những trạng thái mà đồng đội *không thể* tham gia (ở xa, ngoài tầm với).
- Lạc quan đúng là "giả sử đồng đội làm điều tốt nhất **trong những gì họ có thể làm**".

**M4. Context chỉ có ích qua toán tử.** Belief dùng làm input chỉ là hàm của h (bài học từ CAC). Ở đây context đi vào **toán tử Bellman**, và theo Định lý 4 nó làm target không còn phụ thuộc chính sách đồng đội.

---

## 2. Thiết lập và giả thiết

- Dec-POMDP hợp tác, reward chung. Agent i có lịch sử cục bộ h_t.
- **Hành động tương tác** A^int_i ⊂ A_i: các hành động mà thành công của chúng cần đồng đội (catch, LOAD).
- **Biến tham gia** z_t = g_i(s_t, a^{−i}_t) ∈ Z (nhỏ, đếm vô danh, có thể nhị phân). g_i là prior miền được định nghĩa theo một **template chung**:

  > z_t = 1 nếu các đồng đội đang hiện diện và hành động sao cho yêu cầu phối hợp của hành động tương tác của i lên mục tiêu của i được đáp ứng ở bước t (nhị phân khi chỉ ngưỡng nhận dạng được).

  Ví dụ: Pursuit/MPP là 1{≥ 1 đồng đội tự do kề con mồi mục tiêu của i và chọn catch}; LBF là 1{tổng level của đồng đội kề food mục tiêu và chọn LOAD ≥ f − l_i}.
- **Bằng chứng:** e_t = ψ_i(o_t, o_{t+1}) gồm vị trí và hành động-vừa-thực-hiện của các đồng đội trong tầm nhìn, đọc từ o_{t+1}. Không dùng reward, không dùng kết quả (bắt hay load có thành công không).
- **Tập khả thi** F(s_t) = {z : ∃ a^{−i} với g_i(s_t, a^{−i}) = z}: những mức tham gia mà đồng đội *có thể* tạo ra ở trạng thái này. Ví dụ, không có đồng đội nào trong tầm 1 bước của mục tiêu thì F = {0}.

**Giả thiết.**
- **(B1) Đủ:** với agent i, R(s, a) = R^loc(s, a_i, z) + R^rest(s, a^{rest}). Kernel P(s' | s, a) phụ thuộc a^{−i} chỉ qua z và qua những thành phần mà phân phối của chúng không phụ thuộc (a_i, z) khi biết s.
  - Nghĩa là đồng đội không tham gia vào mục tiêu của i được xem là một phần môi trường và được lấy trung bình.
- **(B2) Không biết trước:** z_t được xác định trước nhiễu ngoại sinh ω_t (ω tác động lên kết quả: capture trượt, reward nhiễu).
- **(B3) Bằng chứng trước kết quả:**
  - Nếu z_t ≥ 1 khả thi thì đồng đội liên quan nằm trong tầm nhìn của i (bán kính nhìn ≥ khoảng cách đến mục tiêu + 1, đúng với LBF sight 2 và Pursuit 5×5).
  - Hành động của đồng đội trong tầm nhìn được hiển thị trong o_{t+1}, nên e_t xác định z_t, và e_t ⟂ ω_t | (s_t, a_t). Đây là điều kiện về **benchmark**: hiển thị hành động vừa thực hiện của đồng đội trong tầm nhìn, giống giả định của Zhai et al. (IJCAI 2023).
  - Định lý 3 cho thấy **không thể bỏ** điều kiện này.
- **(B4)** (chỉ dùng cho nhánh β < 1): belief dự báo b⁻_t(z) = P(z_t = z | h_t) đúng, và z_t ⟂ a_t | h_t (hai bên chọn hành động đồng thời).

---

## 3. Phương pháp (mỗi agent, chỉ dùng thông tin cục bộ)

### 3.1 Mạng Bayes động sâu: theo dõi đồng đội và support của sự tham gia
- **Latent:** x_t = trạng thái đồng đội tương đối với i và mục tiêu của i, gồm vị trí rời rạc (vô danh, dạng bản đồ chiếm chỗ cục bộ) cộng cờ "tự do / đã đóng băng".
- **Transition:** P_ψ(x_t | x_{t−1}, a^self_{t−1}, o^self_t). Support được cố định bởi động học (đồng đội đi tối đa 1 ô mỗi bước, không xuyên tường). Mạng chỉ học phân phối di chuyển *bên trong* support.
- **Emission:**
  - p_ψ(o^mate_t | x_t, o^self_t): tất định trong tầm nhìn; "không thấy" ngoài tầm nhìn.
  - Tách o = (o^self, o^mate), không dùng o_{t+1} hai lần. u không chứa bằng chứng về đồng đội.
- **Mô hình hành động của đồng đội:** π_ψ(a^tm | x, o^self), học từ các hành động nhìn thấy được.
- **Đầu ra cho bước t:**
  - Belief dự báo b⁻_t(z) = Σ_x P_ψ(x_t = x | h_t) Σ_{a^tm} π_ψ(a^tm | x, ·) 1{g(x, a^tm) = z}.
  - **Support** S_t = {z : P_ψ(z_t = z | h_t) > 0}. Support được tính theo động học, nên **không phụ thuộc** vào việc ước lượng xác suất của π_ψ có chính xác hay không.
- **Việc mà mạng này làm:** khi đồng đội vừa ra khỏi tầm nhìn, S_t vẫn chứa z = 1 trong số bước mà động học còn cho phép đồng đội quay lại kịp, rồi co về {0}. Ba lựa chọn khác đều sai:
  - "chỉ dùng đồng đội đang thấy" (S = {0} khi ngoài tầm): bi quan;
  - "max-all" (S = Z, như DAC): lạc quan cả khi bất khả thi;
  - một bộ phân loại không có động học: không cho support chắc chắn.

### 3.2 Q theo mức tham gia, với target lạc quan có giới hạn bởi tính khả thi
- Q_θ(τ_t, z, a): twin hypernetwork head (như CC-RAC), mạng riêng mỗi agent. Hai head: online và target.
- **Nhãn:** z_t đọc từ e_t ở o_{t+1}, chỉ trên các bước mà z_t được tiết lộ.
  - Theo (B3), mọi bước có z_t ≥ 1 khả thi đều được tiết lộ.
  - Các bước không khả thi có z_t = 0 chắc chắn. Không có soft label.
- **Target:**

  y_t = r_t + γ(1 − d_t) V_β(h_{t+1})

  V_β(h) = (1 − β) max_a Σ_z b⁻(z | h) Q_θ̄(τ, z, a) + β max_a max_{z ∈ S(h)} Q_θ̄(τ, z, a)

  L_TD = (Q_θ(τ_t, z_t, a_t) − y_t)².
- **Hành động:** Q_act(τ_t, a) = (1 − β) Σ_z b⁻_t(z) Q_θ(τ_t, z, a) + β max_{z ∈ S_t} Q_θ(τ_t, z, a). Cộng ε-greedy chuẩn khi train.
- **Chống winner's curse:** trong phép max theo z, dùng min của hai head (online, target), và chỉ cho z vào phép max khi (h, a, z) đã có ít nhất n_min nhãn (đếm theo cụm trạng thái); nếu chưa đủ thì dùng nhánh trung bình.
- **Pursuit:** agent đã đóng băng thì không cập nhật (mask).

### 3.3 Các giới hạn kiểm tra
- β = 0: Σ_z b⁻ Q đúng bằng IQL (Mệnh đề 2b).
- β = 1, S ≡ Z: DAC với context có ngữ nghĩa và không lệch vận may.
- β = 1, S = F: Friend-Q trên mức tham gia khả thi (Định lý 4).

---

## 4. Lý thuyết

**Mệnh đề 1 (hindsight trên biến không biết trước thì không lệch vận may; phân loại).**
- (a) Dưới (B2), với mọi Y: E[Y | τ_t, a_t, z_t] = ∫ E[Y | τ_t, a_t, z_t, ω_{≥t}] dP(ω_{≥t}), tức là lấy tích phân theo nhiễu tương lai. Do đó max_z E[Y | τ, a, z] là lạc quan chỉ trên đồng đội.
- (b) Nếu context c là hàm của ω_t (return bin, hay transition chứa kết quả bước t), max_c E[Y | τ, a, c] ≥ E[max …] − …, và có lệch "giá trị thông tin hoàn hảo" (Brown, Smith & Sun 2010). Lệch này không giảm khi có thêm dữ liệu.
- (c) **Bootstrap greedy theo context lan truyền lạc quan qua thời gian.** Với (a) thì lạc quan này đúng loại (về đồng đội); với (b) thì là đuổi theo vận may.
- *Ghi chú:* khi nhãn chỉ được ước lượng (soft label γ̂), sai lệch thoả |Q̂ − Q| ≤ ‖Y − Q‖_∞ · E|γ̂ − γ| / E[γ̂] (phản biện r1, F2). Lỗi bị khuếch đại ở các trạng thái hiếm, nên v2 tránh soft label bằng cách dùng (B3).

**Mệnh đề 2 (toán tử TEB-Q).** Định nghĩa (𝒯_β Q)(h, z, a) = E[r + γ V_β(h') | h, z, a] với V_β như §3.2, trong đó b⁻ và S là hàm của h' và **không phụ thuộc Q**.
- (a) 𝒯_β là γ-contraction theo ‖·‖_∞, nên có điểm bất động duy nhất Q_β.
  - *Chứng minh:* Q ↦ max_a Σ_z b(z) Q(z, a) và Q ↦ max_a max_{z∈S} Q(z, a) đều là không giãn (max của tổ hợp lồi; max trên tập cố định). Tổ hợp lồi của các ánh xạ không giãn vẫn không giãn. ∎
  - (Khác v1: không còn hành động a* phụ thuộc Q bên trong target, nên không có trường hợp không tồn tại điểm bất động.)
- (b) β = 0: dưới (B4), Q̄(h, a) := Σ_z b⁻(z | h) Q_0(h, z, a) thoả phương trình tối ưu Bellman của IQL trên h, nên Q̄ = Q_IQL.
  - *Chứng minh:* lấy trung bình 𝒯_0 Q theo b⁻(· | h); dùng z ⟂ a | h và tính chất tháp. ∎
- (c) Đơn điệu: với S ⊇ supp b⁻ thì Q_0 ≤ Q_β ≤ Q_1 theo từng điểm, và Q_β đơn điệu tăng theo β.
- (d) Khi tập hợp càng rộng thì Q càng lớn: S ⊆ S' ⇒ Q_1^S ≤ Q_1^{S'}. Max-all (S ≡ Z) định giá cao nhất. Khoảng chênh ở trạng thái h có F(h) = {0} bằng ít nhất β(max_a max_z Q(h, z, a) − max_a Q(h, 0, a)): **giá trị của những trạng thái mà agent sẽ cần một đồng đội không thể tới**. Đây là cơ chế làm max-all bị hút vào các tình huống miscoordination.

**Định lý 3 (bất khả ở mức toán tử, khi dữ liệu cục bộ chỉ có reward).**
- Gọi Φ là một ánh xạ từ luật cục bộ hiện tại P_i(o, a, r) (o không chứa thông tin về hành động đồng đội) sang hành động.
- Tồn tại hai game có cùng P_i:
  - G_A: climbing game tất định, đồng đội khám phá với tần suất p;
  - G_B: một người chơi với đồng xu môi trường có cùng phân phối kết quả.
- Mục tiêu được chỉ định là a*_A = argmax_a max_{a_j} R (hành động chung tối ưu) và a*_B = argmax_a E[r | a]. Hai mục tiêu khác nhau, vì vậy Φ sai ở ít nhất một game. ∎
- *Phạm vi (nói rõ những gì không được bao phủ):* các quy tắc khai thác drift giữa các thời kỳ; các quy tắc điều kiện theo lịch ε_k đã biết (G_B khi đó phải biết ε_k); thống kê nhiều cửa sổ. Đây là một bổ đề nhận dạng ngắn, gần với folklore. Vai trò của nó là chứng minh (B3) là cần thiết.

**Định lý 4 (khả thi: Markov game nhiều bước, dạng bảng).**
- Xét một Markov game hợp tác hữu hạn (γ < 1 hoặc horizon hữu hạn), n agent, mọi agent quan sát s. Reward là R(s, a) + ω với ω có kỳ vọng 0 và phương sai hữu hạn, phân phối tuỳ ý (có thể phụ thuộc (s, a)).
- Giả sử (B1)–(B3) với z_t = g_i(s_t, a^{−i}_t) quan sát được sau mỗi bước, và mỗi (s, a_i, z) với z ∈ F(s) có một a^{−i} thực hiện nó.
- Mỗi agent chạy TEB-Q dạng bảng với β = 1 và S = F(s). Exploration là ε-greedy với lịch GLIE (ε_k → 0, Σ ε_k = ∞, hay ε giảm đủ chậm để mọi (s, a_i, z) khả thi được thăm vô hạn lần), bước học Robbins–Monro.
- **Khi đó** với xác suất 1:
  - (i) Q_i → Q^F_i(s, a_i, z) = R^loc + γ E[max_{a'_i} max_{z' ∈ F(s')} Q^F_i(s', a'_i, z')]. Đây là Q* của **MDP đội** (tối đa theo hành động chung), chiếu qua z.
  - (ii) Nếu mỗi trạng thái có hành động chung tối ưu duy nhất (hoặc mọi agent dùng cùng một quy ước phá hoà cố định theo thứ tự hành động), chính sách greedy chung hội tụ về chính sách tối ưu của đội.
  - (iii) Q^F không phụ thuộc phân phối của ω (chỉ qua kỳ vọng), cũng không phụ thuộc chính sách của đồng đội.
- *Chứng minh (phác thảo):*
  - Theo (B1) và (B3), mỗi agent có một MDP đầy đủ trên (s, a_i, z) với reward kỳ vọng R^loc(s, a_i, z), và 𝒯_1 là toán tử tối ưu Bellman của MDP đó với tập "hành động đối tác" F(s').
  - Q-learning off-policy hội tụ (Watkins & Dayan 1992; Tsitsiklis 1994), vì target không phụ thuộc chính sách hành vi. ε-greedy của *mọi* agent bảo đảm thăm đủ: P(z) ≥ (ε/|A|)^{n−1} > 0 trên F(s).
  - (ii): argmax_{a_i} max_z Q^F_i(s, a_i, z) là thành phần của hành động chung tối ưu. Mọi agent học cùng giá trị đội (reward chung), nên greedy nhất quán.
  - (iii): Q-learning chỉ thấy ω qua kỳ vọng có điều kiện, và (B2)+(B3) bảo đảm nhãn z độc lập ω. ∎
- *Phạm vi chính xác:*
  - Phát biểu (i)–(iii) chặt cho **n = 2** với z là thống kê đủ của hành động đồng đội (R^rest ≡ 0).
  - Với n > 2, E[R^rest] và phần chuyển trạng thái do các đồng đội *không* tham gia vẫn phụ thuộc chính sách của họ, nên (iii) chỉ đúng cho phần do đồng đội tham gia. (ii) cần thêm điều kiện các mục tiêu không tương tác. Ta nêu đây là hệ quả xấp xỉ, không phải định lý.
- *Định vị:* với n = 2, z = hành động đồng đội và state quan sát được, đây là **Friend-Q** (Littman 2001) / JAL lạc quan (Lauer & Riedmiller 2000). Phần mới gồm:
  - (1) DTDE: z được *suy* từ bằng chứng cục bộ, là thống kê đủ, vô danh, không cần thấy toàn bộ hành động chung;
  - (2) tập khả thi thay cho toàn bộ không gian hành động;
  - (3) bất biến với nhiễu nhờ (B2)–(B3), điều mà lenient/hysteretic/FMQ không có (Định lý 3 cho thấy chúng không thể có);
  - (4) hệ quả: **target không còn non-stationarity do đồng đội học** (iii). Ngược lại, fixed point của IQL phụ thuộc π_{−i}.

**Hệ quả 5 (nhiều bước, so với lạc quan chỉ lúc hành động).** Trong game hai giai đoạn "tiếp cận rồi bắt" (phản biện r1, M-F1 và T-F1), TEB-Q (β = 1) có fixed point bằng giá trị đội tối ưu 11, vì lạc quan lan truyền về giai đoạn tiếp cận qua target. Biến thể chỉ lạc quan lúc hành động có fixed point bằng giá trị của chính sách thực thi khi đồng đội còn khám phá, và kẹt ở 5.

**Nhận xét 6 (vai trò của mạng Bayes động: support khi đồng đội ngoài tầm nhìn).** Khi quan sát s không đầy đủ, F(s) được thay bằng S_t = supp P(z_t | h_t). Gọi k là số bước đồng đội vắng mặt kể từ lần cuối thấy ở khoảng cách d:
- S chứa 1 cho tới khi d + k > (bán kính cần), theo động học;
- chỉ-dùng-đang-thấy co về {0} ngay, nên bi quan và mất phối hợp khi đồng đội quay lại;
- max-all giữ 1 mãi, nên lạc quan bất khả thi (Mệnh đề 2d).
- Vì S là tập hợp chứ không phải xác suất, sai số của π_ψ không ảnh hưởng tới nhánh β = 1, chỉ ảnh hưởng tới nhánh trung bình.

---

## 5. Giới hạn
1. g_i và ψ_i là prior miền theo template chung. Mọi baseline phải nhận cùng đặc trưng e (đầu vào) để so sánh công bằng.
2. (B3) đòi hỏi benchmark hiển thị hành động vừa thực hiện của đồng đội trong tầm nhìn. LBF, Pursuit, MPP gốc không có điều này: catch trông giống stay, LOAD trông giống NONE. Định lý 3 cho thấy đây là điều kiện cần, không phải tiện lợi.
3. Các benchmark chuẩn không có nhiễu trong kết quả phối hợp. Ở đó lenient/hysteretic dự kiến hoà. Lợi thế lý thuyết chỉ xuất hiện khi kết quả phối hợp có nhiễu (capture/load thành công với xác suất q < 1).
4. Định lý 4 dạng bảng, với state quan sát được (hoặc S chính xác). Với xấp xỉ hàm và POMDP, đó là phỏng đoán.
5. Nhiều tối ưu: cần quy ước phá hoà cố định. Phá hoà độc lập khi hoà chính xác là vấn đề mở.
6. (B1) bỏ qua tương tác giữa các mục tiêu (hai agent cùng nhắm hai con mồi kề nhau). Khi đó z là thống kê đủ chỉ một cách xấp xỉ.

## 6. Đóng góp (xếp theo độ mạnh)
1. **Cặp cần/đủ** (Định lý 3 + 4): bằng chứng quy về đồng đội và không biết trước là điều kiện cần và đủ để thoát RO bền với nhiễu trong DTDE. Đây là phát biểu hình thức của thế lưỡng nan stochasticity-vs-miscoordination.
2. **Phân loại hindsight trạng thái/kết quả** (Mệnh đề 1). Nó giải thích vì sao RAC và DAC lệch vận may, và vì sao bootstrap greedy theo context là đúng khi context là biến của đồng đội.
3. **TEB-Q:** toán tử có cổng khả thi, là contraction, nội suy IQL ↔ Friend-Q, với support tính bằng mạng Bayes động cục bộ.

## 7. Trả lời phản biện vòng 1

| Điểm | Xử lý ở v2 |
|---|---|
| T-F1 / M-F1: lạc quan chỉ lúc hành động thì hỏng ở nhiều bước | Lạc quan đưa vào target, trên tập không phụ thuộc Q (§3.2, Mệnh đề 2, Hệ quả 5). M3(ii) cũ được rút lại và đổi thành M2(c) |
| T-F2: smoother bỏ reward làm Bổ đề 1 sai | Không dùng soft label. Nhãn trước kết quả được tiết lộ theo (B3); bước không khả thi thì z = 0 chắc chắn. Cận cho soft label sai mô hình được đưa vào ghi chú |
| T-F3: không có điểm bất động khi β > 0 | Target không còn a* phụ thuộc Q, nên là contraction (Mệnh đề 2a) |
| T-F4: (A1) không chặt; kết quả dùng làm bằng chứng mang vận may | Thay bằng (B2) không biết trước + (B3) bằng chứng trước kết quả, độc lập ω. Loại thành công/thất bại khỏi ψ |
| T-F5: Định lý 3 ill-posed | Phát biểu ở mức toán tử trên luật cục bộ, có mục tiêu tường minh và phạm vi loại trừ |
| T-F6: Định lý 4 tầm thường, một bước, thiếu giả thiết | Mở rộng sang Markov game nhiều bước; định vị là tổng quát hoá Friend-Q; GLIE, phương sai hữu hạn; không cần δ, bỏ ε_δ |
| T-F7 / M-F5: credible set chỉ là support; δ > 0 làm hẹp cửa sổ | Bỏ δ, dùng support. Mệnh đề 5 cũ thành Mệnh đề 2(d) |
| T-F8 / M-F3: DBN không cần thiết | DBN chỉ còn việc theo dõi support theo động học khi đồng đội ngoài tầm (Nhận xét 6), là một nhận xét chứ không phải đóng góp chính. Ablation: DBN / bộ phân loại / chỉ-đang-thấy / max-all |
| T-F9: factorization DBN lỗi | Tách o^self / o^mate; transition có a_{t−1}; u không chứa bằng chứng; nêu z ⟂ a \| h |
| T-F10: mô tả DAC sai | Sửa: điểm yếu thật của DAC là context chứa kết quả bước t, cộng với max-all |
| M-F2: z là hành động từng bước, A2 dính sai | Bỏ giả thiết dính trên z. Latent của DBN là *trạng thái* đồng đội (vị trí), có động học thật; z = g(x, a^tm) được suy ra |
| M-F4 / M-F7: A3 sai; bỏ reward | (B3) là điều kiện benchmark (hiển thị hành động đồng đội), có Định lý 3 chứng minh tính cần thiết. Reward bị loại có chủ đích, vì nó mang ω khi kết quả có nhiễu |
| M-F6: z thiết kế tay | Template chung (§2); mọi baseline nhận cùng e; control dùng z học được (DAC, TF-CCRAC) |
| M-F8: winner's curse, đóng băng | Min-of-two-heads + ngưỡng n_min trong max; mask agent đóng băng |
| M-§1: định vị độ mới | §6 và Định lý 4: Friend-Q, JAL, MF-Q, FMQ, distributed Q, DAC, Zhai et al., Deep BPR+, Ren et al. |
