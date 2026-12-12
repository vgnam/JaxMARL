# v4: Lạc quan nên đặt trên biến nào? Phân loại hindsight và TFQ (Friend-Q trên lớp tác động) cho MARL phi tập trung

*Vòng 4 (vòng cuối). Chỉ gồm động lực, phương pháp, lý thuyết và giao thức đánh giá dự kiến, không có kết quả. §9 trả lời phản biện vòng 3.*

**Ràng buộc:**
- DTDE: mạng riêng mỗi agent, thông tin cục bộ, không giao tiếp, không chia sẻ tham số.
- ε-greedy chuẩn của IQL, lịch giảm dần chung.
- Không sửa RAC.

## 0. Định vị

Đây là **paper phân tích kèm một bản sửa tối thiểu**. Trọng tâm là câu hỏi *phép lạc quan nên lấy max trên biến nào*.

- **Đóng góp chính** gồm ba phần:
  1. Phân loại hindsight (Mệnh đề 1), tách hai loại lệch: lệch EVPI và lệch support-premium.
  2. Định lý tách biệt (Định lý 6): mọi toán tử lạc quan trên kết quả đều thua trên một họ game có vận may, gồm hysteretic/lenient/expectile, I2Q/MMQ, RAC/DAC teacher và BQL bản neural.
  3. Định lý 4: lạc quan trên tác động không biết trước của đồng đội thì đúng.
- **TFQ** là phương pháp tối thiểu hiện thực hoá điều này. Nó là **Friend-Q trên các lớp tác động** (effect classes). Khi ánh xạ hành động → tác động là một-một và không va chạm, TFQ trùng với Friend-Q trên hành động suy ra từ thay đổi vị trí. Phần mới so với Friend-Q nằm ở ba chỗ:
  - (i) ánh xạ nhiều-một (va chạm, tường), nơi suy ngược hành động là bài toán đặt sai;
  - (ii) occupancy vô danh cùng quy ước chọn cân bằng tính được cục bộ (Mệnh đề 5);
  - (iii) phân tích lệch khi kinematics của đồng đội có nhiễu (Định lý 4(iv)).

---

## 1. Động lực

**M1. Thế lưỡng nan stochasticity–miscoordination** (Wei & Luke 2016; Palmer et al. 2018).
- Lạc quan để thoát RO thì đuổi theo vận may khi kết quả có nhiễu.
- Trong DTDE, các toán tử lạc quan đều nằm trên kết quả:
  - I2Q lấy max trên s' và cần môi trường tất định;
  - MMQ lấy max trên các ứng viên s';
  - hysteretic/lenient dùng expectile của TD;
  - RAC (teacher max_c) và DAC (Eq. 11) lấy max trên context chứa kết quả;
  - BQL bản neural dùng kéo bất đối xứng λ.
- BQL bản lý thuyết thì không lệch vận may, nhưng nhận dạng bằng *phân đoạn chính sách* (Mệnh đề 7).

**M2.** Lạc quan đúng loại là lạc quan trên biến (a) được xác định trước nhiễu và (b) chỉ do đồng đội tạo ra.

**M3.** Trong các task phối hợp theo vị trí, tác động của đồng đội là vị trí kế tiếp của họ. Biến này nằm trong obs, không cần thấy hành động.

---

## 2. Thiết lập

- **Game:** Markov game hợp tác, n agent, reward chung, γ < 1. Mọi agent quan sát s (setting MPP-state). §4.9 xét x ẩn.
- **Phân tích nhân tử:** s = (x, y), với x là trạng thái các đồng đội của i (vị trí; occupancy vô danh khi n > 2) và y là phần còn lại.
- **(F1) Lumpability chính xác, có tính va chạm:**
  - P(x' | s, a) = P_x(x' | s, a_i, a^{−i}). Có a_i trong điều kiện vì i có thể chặn đồng đội.
  - P(y' | s, a, x') = P_y(y' | s, a_i, x').
  - R = R(s, a_i, x', y').
- **(F2) Kinematics của đồng đội tất định khi biết hành động chung:** x' = f(s, a_i, a^{−i}). Nhiễu (con mồi, capture trượt, xổ số, reward) chỉ nằm ở y'.
- **Tập khả thi phụ thuộc a_i:** F(s, a_i) = {f(s, a_i, a^{−i}) : a^{−i}}.
- **Biến thể benchmark MPP-D:**
  - MPP chuẩn vi phạm (F2): trong `_move_all`, predator nhắm ô của con mồi phải chờ con mồi đi trước, nên x' phụ thuộc bước đi ngẫu nhiên của con mồi.
  - MPP-D sửa đúng một quy tắc: bước đi vào ô con mồi đang đứng *luôn bị chặn*. Khi đó (F2) đúng.
  - Với MPP chuẩn, phần lệch được chặn bởi Định lý 4(iv), và tỷ lệ bước vi phạm được báo cáo (§7).
- **(D) Kinematics của chính i tất định khi biết (a_i, x'):** p'_i = g(s, a_i, x'). Giả thiết này chỉ dùng cho Mệnh đề 5.

### Phạm vi của (F1) trên các môi trường chuẩn (kiểm từ code, theo phản biện)

| Môi trường | (F1) | (F2) | Vai trò |
|---|---|---|---|
| **MPP-state** | Có (capture = kề cận sau di chuyển) | Vi phạm ở bước tiến vào ô con mồi; MPP-D sửa | **Benchmark chính**. Con mồi đi ngẫu nhiên là nguồn vận may tự nhiên, cộng thêm capture q < 1 và xổ số |
| **StagHunt `capture_action=False`** | Có (bao vây theo occupancy) | Một phần (thứ tự di chuyển ngẫu nhiên) | Kiểm tra nhiều agent và phép chiếu cục bộ. Cần thêm chi phí thời gian hoặc va chạm để có RO |
| Pursuit / StagHunt có catch, LBF, SMAX | Không (hành động vô hình) | – | Loại khỏi phạm vi (§4.9 là trường hợp ẩn) |
| MPE | Xấp xỉ (x' liên tục) | Có | Ngoài phạm vi: max trên F trở thành tối ưu liên tục |
| Overcooked | Một phần (vật dùng chung) | – | Ngoài phạm vi: cách tách x'/y' không rõ |

---

## 3. Phương pháp TFQ (mỗi agent, chỉ dùng thông tin cục bộ)

**Q và target**
- Q_θ(o, a, x'), với x' là patch occupancy của đồng đội trong vòng tầm với của mục tiêu của i.
- Target:

  y_t = r_t + γ(1 − d_t) · max_{(a', x'') ∈ G(o_{t+1})} min_{k=1,2} Q_θ̄k(o_{t+1}, a', x'')

  Trong đó G(o) ⊆ {(a, x'') : x'' ∈ F(o, a)} là tập **cặp khả thi chung** sau khi qua count gate.
- Nhãn x'_t đọc trực tiếp từ o_{t+1}, luôn quan sát được.

**Count gate**
- (a, x'') ∈ G(o) khi pseudo-count N(o, a, x'') ≥ n_min. Pseudo-count lấy từ một mô hình mật độ trên (o, a, x'') huấn luyện bằng dữ liệu.
- Gate là hàm của số đếm, không phụ thuộc Q, nên toán tử vẫn là contraction với gate cố định.
- Dưới giả thiết thăm vô hạn lần, gate hội tụ về F: mọi cặp khả thi rồi cũng đủ đếm.
- **Fallback:** nếu không cặp nào qua gate, dùng max trên F không gate. Trên MPP, dùng số đếm chính xác thay cho pseudo-count. Lưu ý: cặp phối hợp rất hiếm (q = 0.6: khoảng 9 lần thăm trong 6k episode), nên n_min phải nhỏ.
- Gate đếm **tuyệt đối**, không phải xác suất hành vi tương đối. Vì vậy nó không loại vĩnh viễn mode phối hợp hiếm. Đây là bài học từ lỗi escape của CCQ-P.

**Hành động** (thay quán tính argmax kiểu Lauer–Riedmiller)
- Tính tập gần tối ưu O_η(o) = {(a, x'') ∈ G(o) : Q(o, a, x'') ≥ max_G Q − η}.
- Mỗi cặp (a, x'') ánh xạ sang một **cấu hình chung kế tiếp**: vị trí kế tiếp của mọi agent, theo (D).
- Chỉ áp dụng quy ước khi các cấu hình **hoà về thống kê**, tức chênh lệch nhỏ hơn độ lệch chuẩn ước lượng lấy từ hai head. Nếu không, dùng argmax thuần. Lý do: reviewer vòng 4 cho thấy quy ước áp lên các cấu hình không thật sự hoà làm return giảm từ 10.98 xuống 9.90 khi η = 1, và xuống 8.85 khi η = 3. Quy ước là một ablation; argmax thuần là mặc định.
- Trong số đó, chọn cấu hình **nhỏ nhất theo thứ tự từ điển**, với mọi agent gán nhãn bằng *ô hiện tại* của họ. Nhãn này ai cũng tính được từ s.
- Agent i thực hiện hành động của chính mình trong cấu hình đó.
- Khám phá: ε-greedy chuẩn trên luật này.

**Kiến trúc**
- Hypernetwork: o → trọng số của một MLP nhỏ. Mã hoá của (a, x'') là *input* của MLP sinh ra.
- Như vậy chỉ cần một forward hypernet cho mỗi mẫu, rồi đánh giá theo batch trên |G| ≤ 5·25 ứng viên.
- Chặn k_loc ≤ 2 đồng đội trong vùng tầm với, nên |F(o, a)| ≤ 25.

**Bảng so sánh "lạc quan trên biến nào"** (s' = (x', y'))

| Phương pháp | Toán tử | Lạc quan trên | Loại (MĐ1) | Cần gì |
|---|---|---|---|---|
| IQL | E_{s'} max_{a'} Q | không | – | – |
| hysteretic / lenient / expectile | expectile τ > ½ của TD | toàn bộ kết quả | (b2)-dạng expectile | – |
| I2Q / MMQ | max_{s'} / max trên ứng viên s' | x' và y' | (b2) | môi trường tất định (I2Q) |
| DAC Eq. 10 / Eq. 11 | E_c max_a Q(·, c) / max_c max_a Q | context chứa (r_t, s_{t+1}) | (b1) / (b2) | – |
| RAC twin / teacher | per-bin greedy / max trên return bin | return bin | (b1) / (b2) | – |
| BQL (lý thuyết) | max trên P_i(· \| s, a_i; π_{−i} tất định) | chính sách đồng đội | (a) | **phân đoạn chính sách** theo epoch (MĐ7) |
| BQL (neural) | kéo bất đối xứng λ | toàn bộ kết quả | (b2)-dạng expectile | – |
| Friend-Q | max_{a', a^{−i}'} Q | hành động đồng đội | (a) | **thấy hành động** |
| Friend-Q trên hành động suy ra | như trên, a^{−i} suy từ Δvị trí | hành động suy ra | (a) | ánh xạ ngược một-một |
| **TFQ** | E_{y'}[max_{(a', x'') ∈ G} Q] | **chỉ x'** | (a) | (F1)–(F2), thấy vị trí |

---

## 4. Lý thuyết

### 4.1 Mệnh đề 1 (phân loại hindsight; sửa vòng 3)
Cho Y là return, c là một biến context.
- **(a) c không biết trước** (xác định trước ω_t, chỉ do đồng đội): E[Y | s, a, c] lấy tích phân theo ω. Lạc quan theo c chỉ là lạc quan về đồng đội.
- **(b1) Greedy theo từng context rồi lấy trung bình**, với c = f(ω, …): E_c[max_a E[Y | s, a, c]] − max_a E[Y | s, a] = EVPI(ω) ≥ 0. Thuộc loại này: DAC Eq. 10, twin target của RAC.
- **(b2) Max theo context**, với c = f(ω, …): max_c max_a E[Y | s, a, c] − max_a E[Y | s, a] =: Δ_sup ≥ EVPI. Đây là **support premium**, và nó không giảm theo dữ liệu. Thuộc loại này: DAC Eq. 11, teacher của RAC, I2Q, MMQ.
- **(b3) Expectile τ > ½ trên kết quả** (hysteretic, lenient, BQL-neural): độ lệch là e_τ(Y) − E[Y]. Độ lệch này tăng không bị chặn theo độ trải của phân phối kết quả (xem chứng minh Định lý 6).

### 4.2 Mệnh đề 2 (toán tử TFQ)
Định nghĩa (𝒯Q)(s, a_i, x') = E_{y', ω}[R + γ max_{a'} max_{x'' ∈ F(s', a')} Q(s', a', x'')].
- **(a)** 𝒯 là γ-contraction (max trên tập không phụ thuộc Q là không giãn). Điểm bất động Q^TF là duy nhất.
- **(b) Dưới (F1) và (F2):** Q^TF(s, a_i, x') = G(s, a_i, x'), trong đó G(s, a_i, x') := E[R + γV*(s') | s, a_i, x'] và V* là giá trị tối ưu của đội.
  - Hệ quả: max_{x' ∈ F(s, a_i)} Q^TF(s, a_i, x') = max_{a^{−i}} Q*_team(s, a_i, a^{−i}).
  - *Chứng minh:*
    1. Theo (F1) và (F2), Q*_team(s, a_i, a^{−i}) = G(s, a_i, f(s, a_i, a^{−i})).
    2. Do đó max_{a^{−i}} Q*_team = max_{x' ∈ F(s, a_i)} G(s, a_i, x').
    3. V*(s') = max_{a'} max_{x'' ∈ F(s', a')} G(s', a', x''). Thay vào, G thoả phương trình của 𝒯.
    4. Theo tính duy nhất, Q^TF = G. ∎
- **(c)** Q^TF không chứa π_{−i}, và chỉ phụ thuộc ω qua kỳ vọng.
- **Ghi chú:** cặp (a', x'') với x'' ∉ F(s', a') không được 𝒯 định nghĩa. Mệnh đề 9 xử lý chuyện này khi xấp xỉ hàm.

### 4.3 Định lý 3 (chỉ reward thì không đủ)
- Tồn tại hai game có cùng luật dòng dữ liệu cục bộ (o không chứa thông tin đồng đội) nhưng có mục tiêu khác nhau. Đó là climbing tất định với đồng đội khám phá, so với một đồng xu môi trường cùng phân phối kết quả.
- Đây là bổ đề nhận dạng (folklore). Nó cho thấy cần *một* bằng chứng quy về đồng đội, không cho thấy cần hành động.
- Phiên bản tổng quát nằm ở Định lý 10(c).

### 4.4 Định lý 4 (đủ; Markov game, dạng bảng)
**Giả thiết:**
- (F1), (F2), s quan sát được, Robbins–Monro, ω có phương sai hữu hạn.
- **Mọi (s, a_i, x') với x' ∈ F(s, a_i) được thăm vô hạn lần.**
  - Điều kiện đủ: ε_k ≥ c·k^{−1/(nL)}, trong đó hằng c gộp p_min^L (xác suất chuyển trạng thái môi trường dọc đường đi, ví dụ con mồi) và xác suất trạng thái đầu.
  - Đây là đảm bảo *định tính*: với nL = 30, ε chỉ được giảm khoảng 0.63 lần sau 10⁶ episode.

**Khi đó:**
- **(i)** Q_i → Q^TF với xác suất 1. Lý do: kernel cục bộ trên (s, a_i, x') là P_y(· | s, a_i, x') kèm reward kỳ vọng, đều dừng và không phụ thuộc π_{−i}. 𝒯 là toán tử tối ưu Bellman của MDP có tập hành động mở rộng {(a_i, x') : x' ∈ F(s, a_i)}. Áp dụng Watkins & Dayan (1992) và Tsitsiklis (1994).
- **(ii)** Nếu hành động chung tối ưu (lumped theo cấu hình kế tiếp) là **duy nhất** ở mọi trạng thái, greedy chung hội tụ về chính sách tối ưu của đội. Với nhiều tối ưu, xem Mệnh đề 5. Quán tính Lauer–Riedmiller đã bị bỏ, vì nó không chuyển sang được cập nhật trung bình có nhiễu (phản biện vòng 3).
- **(iii) Với n > 2 và occupancy vô danh:** đúng khi thế giới chỉ phụ thuộc đồng đội qua occupancy (MPP, StagHunt không có catch). F không nhỏ đi (|F| ≤ 5^{n−1}). Khả năng mở rộng đến từ phép chiếu cục bộ (Mệnh đề 8), nằm ngoài định lý này.
- **(iv) Khi (F2) bị vi phạm** (x' = f(s, a, ν) với nhiễu ν, như MPP chuẩn):
  - Định nghĩa Δ_sup(s, a_i) = max_{a^{−i}} max_{ν ∈ supp} G(f(s, a, ν)) − max_{a^{−i}} E_ν G(f(s, a, ν)).
  - Khi đó 0 ≤ Q^TF − Q^*_team,lumped ≤ γ·sup Δ_sup/(1 − γ).
  - Phần lệch chỉ đến từ nhiễu trên x', không từ y'. Ngược lại, I2Q và MMQ chịu Δ_sup trên cả (x', y').
  - Δ_sup được tính với continuation G của toán tử *tham chiếu*, tức toán tử dùng E_ν.
  - *Chứng minh:* so sánh 𝒯 với toán tử dùng E_ν; hiệu từng bước ≤ Δ_sup; sau đó dùng contraction. ∎
  - *Mất mát chính sách:* chính sách greedy theo Q^TF mất không quá 2γ·sup Δ_sup/(1 − γ)² so với tối ưu đội, theo chặn chuẩn từ sai số Q sang sai số chính sách.

**Quan hệ với tài liệu.** Trường hợp n = 2, một-một, không va chạm chính là Friend-Q (Littman 2001) trên hành động suy ra. Định lý 4 là phiên bản trên lớp tác động có va chạm và occupancy vô danh, cộng thêm phần (iv).

### 4.5 Mệnh đề 5 (chọn cân bằng bằng quy ước tính cục bộ)
**Giả thiết:**
- Điều kiện của Định lý 4, cộng thêm (D).
- Thế giới chỉ phụ thuộc vào predator qua cấu hình kế tiếp (occupancy).
- Ở mỗi trạng thái, có khoảng cách Δ(s) > 0 giữa giá trị cấu hình tối ưu và cấu hình tốt nhì.
- Ngưỡng η < inf_s Δ(s)/2.

**Kết luận:** với xác suất 1, tồn tại K sao cho với mọi k ≥ K, mọi agent chọn *cùng* một cấu hình tối ưu. Do đó hành động chung là tối ưu, kể cả khi có nhiều tối ưu và khi các vai trò đối xứng.

**Chứng minh:**
1. Theo Mệnh đề 2(b), mọi agent có Q^TF_i(s, a_i, x') = G(s, cấu hình(a_i, x')). Đây là *cùng một* hàm của cấu hình kế tiếp, vì reward là chung.
2. Khi Q_i → Q^TF, sẽ có lúc sup|Q_i − Q^TF| < η/2. Từ đó O_η của mọi agent đều ánh xạ đúng về tập cấu hình tối ưu O*(s).
3. Thứ tự từ điển trên cấu hình, với agent gán nhãn bằng ô hiện tại, chỉ phụ thuộc s. Vì vậy mọi agent chọn cùng phần tử c*(s).
4. Theo (D), agent i có một a_i đạt được thành phần của mình trong c*(s). ∎

**Ghi chú:**
- Mệnh đề này xử lý ví dụ lumping bất đối xứng ở vòng 3, khi hai hành động của một agent cho cùng tác động. Quy ước chọn *cấu hình*, nên hành động nào đạt cấu hình cũng được, và không cần đồng bộ hoá các sự kiện tăng giá trị.
- **Chỉ đúng tiệm cận:** cần nhiễu ước lượng ≪ η < Δ/2.
  - Kiểm tra của reviewer vòng 4: với bước học 1/n, miscoordination là 0.000, so với 0.130 khi dùng argmax.
  - Với bước học hằng (thường dùng khi xấp xỉ hàm) và η = 0.5, con số là 0.485, so với 0.052 khi dùng argmax. Tức là quy ước có thể **tệ hơn** argmax khi nhiễu lớn hơn η.
  - Vì vậy η phải chọn theo độ lệch chuẩn ước lượng (ví dụ từ hai head), miscoordination phải được đo (§7), và argmax thuần là ablation bắt buộc.
- **n > 2:** occupancy vô danh không xác định đồng đội nào đi ô nào. Quy ước vì thế được định nghĩa trên **phép gán có nhãn**: mỗi agent mang nhãn là ô hiện tại, và cấu hình là ánh xạ từ ô hiện tại sang ô kế tiếp. Việc chọn phép gán từ điển nhỏ nhất trong số các phép gán khả thi đòi hỏi kinematics đã biết.
- Với quan sát một phần hoặc phép chiếu cục bộ, các agent có thể thấy những s khác nhau, nên mệnh đề không áp dụng. Đây là bài toán mở.

### 4.6 Định lý 6 (tách biệt: lạc quan trên kết quả thất bại, TFQ thì không)
**Họ game 𝒢(q, C, m, H, K, P), positional, n = 2**, gồm hai bước:
- **Bước 1:** mỗi agent chọn tiến tới con mồi hoặc lùi.
  - Nếu chỉ một agent tiến, agent đó chịu −P.
  - Agent i còn có hành động *xổ số*: được +H với xác suất p, −K với xác suất 1 − p, và kỳ vọng m = pH − (1 − p)K.
- **Bước 2:** nếu cả hai cùng kề con mồi, capture thành công với xác suất q và được +C. Khi đó giá trị phối hợp là V_coord = qC.
- Chọn tham số sao cho m < qC (xổ số kém hơn phối hợp về kỳ vọng).

**Kết luận** (với ε-greedy chuẩn, ε cố định > 0, hoặc trong giới hạn GLIE):
- **(a) TFQ** hội tụ về phối hợp, là tối ưu (Định lý 4: xổ số là nhiễu trên y', được lấy kỳ vọng thành m; còn x' được lạc quan thành qC).
- **(b) Mọi toán tử loại (b2)** (I2Q/MMQ lấy max trên s', DAC Eq. 11, teacher của RAC với context hoặc bin chứa kết quả xổ số) định giá xổ số ở mức H. Nếu H > C, chúng chọn xổ số. Khoảng cách tối ưu là qC − m.
- **(c) Mọi toán tử expectile τ > ½ trên kết quả** (hysteretic với tỷ lệ β cố định, lenient ở giới hạn, RDO/upper-CVaR theo cùng lập luận, BQL-neural nếu bổ đề ở Mệnh đề 7(b) đúng): với mỗi τ > ½, tồn tại (H, K, p), giữ m cố định, sao cho e_τ(xổ số) > C ≥ e_τ(phối hợp).
  - *Chứng minh:* e_τ của phân phối hai điểm là e = (τpH − (1 − τ)(1 − p)K)/(τp + (1 − τ)(1 − p)).
  - Giữ m cố định và tăng độ trải theo **cả hai phía** (H → ∞ và K → ∞, với p cố định trong (0,1)), thì e − m = (2τ − 1)p(1 − p)(H + K)/(τp + (1 − τ)(1 − p)) → +∞ khi τ > ½. (Sửa vòng 4: nếu giữ K cố định và cho p → 0 thì e bị chặn.)
  - Hysteretic với tỷ lệ β cố định là expectile τ = 1/(1 + β) khi target cố định. Khi có bootstrap, nó là expectile lồng nhau từng bước; Định lý 6 chỉ cần dạng một bước vì xổ số kết thúc episode.
  - Trong khi đó e_τ(phối hợp) ≤ C. ∎
- **(d) IQL** định giá tiến bằng trung bình theo ε của đồng đội: ≈ qC·P(đồng đội tiến) − P·P(đồng đội lùi). Với P đủ lớn, IQL chọn lùi hoặc xổ số (RO).

Như vậy không có toán tử nào trong (b)–(d) đúng trên toàn họ 𝒢, còn TFQ đúng trên toàn họ.

**Phạm vi:** (c) là một phát biểu tồn tại. Với độ trải nhỏ, hysteretic vẫn có thể chọn đúng (vòng 4: 11.86/12).

**Kiểm chứng số:** hai reviewer vòng 3 đã chạy độc lập các thể hiện của họ này. TFQ đạt 11.2 (100% seed) hoặc 12.0/12. Hysteretic, I2Q và BQL rút gọn rơi vào xổ số (9.2–9.6, hoặc 0–1).

### 4.7 Mệnh đề 7 (BQL: nhận dạng bằng phân đoạn so với bằng nhãn)
- **Toán tử lý thuyết của BQL:** max_{P ∈ 𝒫(s, a_i)} E_{s' ~ P}[r + γ max Q], với 𝒫 = {P_i(· | s, a_i; a^{−i}) : a^{−i}} là các phân phối do hành động tất định của đồng đội sinh ra.
- **(a) Dưới ε-greedy dừng của đồng đội, tần suất μ_{−i}:** mọi mẫu tại (s, a_i) đến từ hỗn hợp Σ_{a^{−i}} μ(a^{−i}) P(· | s, a_i, a^{−i}). Khi không thấy a^{−i}, tập phân phối nhận dạng được từ dữ liệu chỉ gồm *một phần tử* là hỗn hợp đó. Vì vậy max trên 𝒫 suy biến thành IQL (RO).
  - BQL tránh được điều này bằng cách giữ chính sách đồng đội tất định theo epoch, để mỗi đoạn buffer ứng với một a^{−i}. Cách này vi phạm ràng buộc ε-greedy chuẩn và cần phủ không gian chính sách.
- **(b)** BQL-neural thay bằng cập nhật bất đối xứng λ, áp lên một giá trị trung bình đã được hồi quy. Sự trôi của đồng đội trong buffer cũng phân đoạn dữ liệu một phần. Để Định lý 6(c) áp dụng được cho trường hợp này, cần một bổ đề riêng: expectile của trung bình hồi quy theo đoạn. Bổ đề này **chưa được chứng minh**, nên BQL-neural là baseline thực nghiệm bắt buộc.
- **Phạm vi của (a):** chỉ đúng khi môi trường có nhiễu. Trong môi trường tất định, support của hỗn hợp tự tách các thành phần, và đó chính là cơ chế max trên s' của I2Q. Mô tả BQL thực tế ở đây (epoch tất định, λ bất đối xứng) phải được đối chiếu lại với paper trước khi nộp.
- **(c) TFQ:** mỗi mẫu được gắn nhãn x' quan sát được, nên E[· | s, a_i, x'] ước lượng được trực tiếp từ dữ liệu hỗn hợp, không cần phân đoạn. Đổi lại TFQ cần (F1)–(F2).
- **Kết luận về đánh đổi:** BQL dùng quan sát yếu hơn nhưng giả thiết khám phá mạnh hơn. TFQ dùng quan sát mạnh hơn (vị trí) nhưng khám phá chuẩn.

### 4.8 Mệnh đề 8 (phép chiếu cục bộ, có số hạng ghép nối chuyển trạng thái)
- Định nghĩa x'_loc trên **vòng tầm với** R_loc + 1 quanh mục tiêu của i, để đồng đội có thể bước vào vùng R_loc cũng được tính.
- Gọi:
  - ε_R = sup|E[R | s, a_i, x'] − E[R | s, a_i, x'_loc]|;
  - ε_P = sup TV(P(s'_loc | s, a_i, x') , P(s'_loc | s, a_i, x'_loc)).
- Khi đó |Q^TF_loc − Q^TF| ≤ (ε_R + γ·span(V)·ε_P)/(1 − γ), với span(V) ≤ R_max/(1 − γ).
- Lưu ý: sau phép chiếu, kernel trên x'_loc phụ thuộc chính sách của các đồng đội ngoài vùng, nên mất tính dừng. Định lý 4(i) không áp dụng cho bản chiếu.
- *Chứng minh:* simulation lemma cho hai toán tử contraction có cùng tập max. ∎
- Đây là chặn cho thiết kế. Chọn R_loc sao cho ε_P nhỏ, và đo ε_P (§7).

### 4.9 Mệnh đề 9 (count gate khi xấp xỉ hàm)
- Gọi δ_fit = sup_{(o, a, x'') : N ≥ n_min}|Q̂ − Q^TF| là sai số trên các cặp đủ dữ liệu.
- Khi đó overestimation trong target bị chặn: |max_G Q̂ − max_G Q^TF| ≤ δ_fit.
- Max-all, hoặc F không có gate, thay δ_fit bằng sai số *ngoại suy* lớn nhất trên các cặp chưa huấn luyện. Sai số này không bị dữ liệu kiểm soát. Teacher max_c trên các bin rỗng của RAC là cùng hiện tượng.
- Chặn này hiển nhiên về mặt toán; giá trị của nó nằm ở chỗ nó chỉ rõ đại lượng cần đo (§7).

### 4.10 Định lý 10 (x' ẩn, bằng chứng nhiễu; sửa vòng 3)
**Setting:** x không quan sát được. Agent nhận e_t ~ C(e | x'_t, s_t, a_t).
- **(a) Critic đặc quyền.**
  - Với hậu nghiệm đúng γ_t(x_t, x'_t) = P(x_t, x'_t | toàn bộ dữ liệu cục bộ, gồm reward), hồi quy nhãn mềm cho E[Y | y, a, x, x'], tức Q^TF trên trạng thái đầy đủ.
  - Phát biểu này không cần C đơn ánh; tính đơn ánh chỉ cần khi phải *học* C.
  - Nhưng đây là critic dùng trong huấn luyện, **không phải chính sách chạy được**: agent hành động trên h, không biết x.
  - Luật hành động trên h, ví dụ max trên tập x tương thích với lịch sử (bộ lọc support khi kinematics tất định), cùng quan hệ giữa nó với Q^TF là **bài toán mở**.
- **(b) Nhận xét** (đã hạ từ định lý xuống): (x, e) là một HMM.
  - Điều kiện nhận dạng của Allman–Matias–Rhodes (2009) cần ma trận phát xạ có hạng cột đủ, tức |E| ≥ |X|.
  - Reward-only ở MPP-dac (|E| = 3, |X'| = 25–49) **không thoả**. Cần phát xạ theo khối nhiều bước (siêu ký hiệu) với điều kiện kiểu Kruskal, cùng một đồng đội dừng.
  - Trong lúc cùng học, đồng đội không dừng. Vì vậy đây chỉ là gợi ý cho vai trò của mô hình Bayes động, không phải bảo đảm.
- **(c) Bất khả:** nếu hai giả thuyết có mục tiêu khác nhau nhưng sinh *cùng luật của toàn bộ dòng dữ liệu cục bộ*, thì không quy tắc cục bộ nào phân biệt được chúng.
  - Tính không đơn ánh của C ở một bước *không* đủ để suy ra bất khả, vì động học có thể nhận dạng x' từ bằng chứng về sau.
  - Định lý 3 là trường hợp riêng của (c).
- **(d) Sai mô hình:** |Q̂ − Q| ≤ (1/(1 − γ))·‖Y − Q‖_∞·sup E|γ̂ − γ| / inf E[γ̂], cần inf E[γ̂] > 0.
- **Trạng thái:** (c) và (d) là các phát biểu chặt. (a) chặt cho critic, phần chính sách là mở. (b) chỉ là nhận xét.

### 4.11 Nhận xét 11 (β)
- Tổ hợp lồi giữa nhánh trung bình và nhánh max (v2) mất độ tin cậy khi phạt tăng. Ở vòng 2, với k = −100, chỉ 38–40% seed tối ưu.
- Vì vậy β bị bỏ.

---

## 5. Giới hạn
1. (F1) chỉ phủ các task phối hợp theo vị trí (bảng §2). Hành động vô hình rơi vào §4.10, nơi chính sách vẫn là bài toán mở.
2. Lợi thế lý thuyết chỉ xuất hiện khi có nhiễu kết quả *và* có nguồn vận may. Khi không có vận may, I2Q và hysteretic hoà TFQ (mô phỏng vòng 3).
3. **Chi phí mẫu:** giá trị điều kiện theo x' được lấy trung bình qua nhiễu. Với capture q = 0.8, mô phỏng vòng 3 cho TFQ 84–88% seed tối ưu ở 4k episode và 100% ở 12k.
4. Mệnh đề 5 cần quan sát đầy đủ. Phép chiếu cục bộ chỉ có chặn thiết kế (Mệnh đề 8).
5. Ở MPP chuẩn, (F2) bị vi phạm đúng ở bước tiến vào con mồi. Lệch bị chặn bởi Định lý 4(iv); MPP-D loại bỏ vi phạm này.

## 6. Đóng góp
1. **Phân loại hindsight** với ba loại lệch: EVPI (b1), support premium (b2), expectile (b3). Kèm theo là cách xếp loại RAC, DAC, I2Q, MMQ, hysteretic và BQL.
2. **Định lý tách biệt** (Định lý 6), có chứng minh kiến tạo: lạc quan trên kết quả không thể đúng đồng đều trên họ game có vận may, còn lạc quan trên tác động không biết trước của đồng đội thì đúng.
3. **Kết quả đủ/không đủ**: Định lý 3, Định lý 4 (gồm phần chặn lệch (iv)) và Định lý 10(c).
4. **Cặp đối chiếu với BQL** (Mệnh đề 7): nhận dạng bằng nhãn so với bằng phân đoạn chính sách.
5. **TFQ:** Friend-Q trên lớp tác động, cùng count gate, quy ước chọn cân bằng tính cục bộ (Mệnh đề 5) và phép chiếu có chặn (Mệnh đề 8).

## 7. Giao thức đánh giá dự kiến (chưa chạy)
**Benchmark:**
- **Đứng đầu là MPP-state không sửa đổi**: bước đi của con mồi đã là nguồn vận may tự nhiên. Sau đó là đường liều–đáp ứng theo mức nhiễu (q, độ trải của xổ số).
- **Hiệu quả mẫu là metric chính.**
- MPP-state và MPP-D, cả hai đều có capture q ∈ {1, 0.8, 0.6}, có và không có hành động xổ số, với P ∈ {0.5, 1}.
- StagHunt `capture_action=False` có thêm chi phí thời gian, với 4 và 8 agent.
- Thang bảng dạng bảng của Định lý 6.

**Baseline** (cùng đặc trưng; mọi arm đều thấy vị trí đồng đội):
- Friend-Q trên hành động suy ra (Δvị trí, bước bị chặn coi là đứng yên);
- I2Q, MMQ, BQL (code gốc);
- hysteretic, lenient, expectile, RDO;
- DAC với context gốc và với c = x';
- RAC và HC-RAC;
- IQL.

**Ablation:** gate so với F không gate so với max-all; quy ước so với argmax thuần; k_loc ∈ {1, 2}; R_loc.

**Đo lường:**
- Tỷ lệ bước vi phạm (F2) ở MPP chuẩn.
- Overestimation (Q tại x'' được chọn trừ return thực) theo |G|.
- ε_P của phép chiếu.
- Tỷ lệ miscoordination tại các trạng thái có hoà.
- Hiệu quả mẫu.

**Kiểm chứng phân loại** (cho mức ≥ 7): đổi context của DAC/RAC/I2Q từ kết quả sang x' *ngay trong code gốc của chúng*. Kỳ vọng là độ lệch vận may biến mất.

**Điều kiện huỷ:**
- Friend-Q trên hành động suy ra nằm trong khoảng 2 SE so với TFQ trên MPP-D. Khi đó phần va chạm, gate và quy ước không đóng góp gì; paper vẫn đứng được nhờ phân tích, nhưng TFQ chỉ còn là Friend-Q.
- TFQ không thắng hysteretic, BQL và RDO quá 2 SE khi có xổ số.

## 8. Những gì đã bỏ qua các vòng (để minh bạch)
- **Mạng belief/DBN:** không còn trong phương pháp. Chỉ còn trong §4.10, ở vai trò gợi ý cho trường hợp x ẩn, kèm điều kiện hạng chưa được thoả trên MPP-dac.
- **β và b⁻:** đã bỏ.
- **(B3) thấy hành động:** đã bỏ.
- **Quán tính Lauer–Riedmiller:** đã bỏ, thay bằng quy ước cấu hình.

## 9. Trả lời phản biện vòng 3

| Điểm | Xử lý |
|---|---|
| T-N1: va chạm, F phải phụ thuộc a_i; (F2) sai ở MPP | (F1) có a_i; F(s, a_i); target và luật hành động lấy max trên cặp khả thi chung; chứng minh lại 2(b) dưới (F2) tất định; thêm biến thể MPP-D; MPP chuẩn được chặn bởi Định lý 4(iv) |
| T-N2: chặn EVPI sai | Thay bằng support premium Δ_sup (Định lý 4(iv), kèm chứng minh); tách Mệnh đề 1 thành (b1) EVPI, (b2) support premium, (b3) expectile, và xếp loại lại các phương pháp |
| T-N3: Lauer–Riedmiller không chuyển sang được | Định lý 4(ii) chỉ cho tối ưu duy nhất; Mệnh đề 5 là quy ước cấu hình từ điển tính cục bộ, có chứng minh, phủ cả trường hợp vai trò đối xứng khi quan sát đầy đủ |
| T-N4: Định lý 5 sai | (a) thành critic đặc quyền, chính sách là mở; (c) thành bất khả theo luật toàn dòng dữ liệu; (b) hạ thành nhận xét với điều kiện hạng khối; sửa dòng trạng thái |
| T-N5: điều kiện thăm | Thêm p_min^L và phân phối đầu; nói rõ đây là đảm bảo định tính |
| T-N6: lỗi nhỏ | Sửa trích dẫn β (Nhận xét 11); (iii) nói rõ |F| không nhỏ đi; lumping phụ thuộc thứ tự xử lý được bao gồm trong (F1) |
| M-F1: BQL | Có hàng trong bảng; Mệnh đề 7 (phân đoạn so với nhãn); BQL-neural thuộc (b3), nên Định lý 6(c) áp dụng; BQL code gốc nằm trong baseline |
| M-F2: Friend-Q trên hành động suy ra | Định vị lại thành Friend-Q trên lớp tác động; dùng làm baseline và điều kiện huỷ; trọng tâm chuyển sang phân tích |
| M-F3: phạm vi (F1) | Bảng phạm vi §2; MPP-state là benchmark chính, StagHunt không có catch kèm chi phí; đo tỷ lệ vi phạm (F2) |
| M-F4: mở rộng | k_loc ≤ 2, |F| ≤ 25; count gate tuyệt đối; bố trí hypernet (x'' là input, một forward); đo overestimation theo |G| |
| M-F5: chặn phép chiếu | Mệnh đề 8 có số hạng TV chuyển trạng thái và vòng tầm với |
| M-F6: quán tính khi xấp xỉ hàm | Thay bằng quy ước cấu hình tính từ Q mỗi bước (không cần policy head); có ablation và đo miscoordination |
| M-F7: (iii) và 5(b) nói quá | (iii) có phạm vi rõ; 5(b) hạ thành nhận xét |
| M-F8: baseline | §7 |
| M ≥ 7: định lý tách biệt | Định lý 6, có chứng minh kiến tạo |
