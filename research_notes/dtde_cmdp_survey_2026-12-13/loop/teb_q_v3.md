# v3: TFQ, Teammate-Factored optimistic Q-learning (kế thừa TEB-Q)

*Vòng 3. Chỉ gồm động lực, phương pháp và lý thuyết, không có kết quả. §8 trả lời các phản biện vòng 2.*

**Ràng buộc:**
- DTDE: mạng riêng mỗi agent, thông tin cục bộ, không giao tiếp, không chia sẻ tham số.
- ε-greedy chuẩn của IQL, lịch giảm dần chung.
- Không sửa RAC.

**Định vị lại (theo phản biện vòng 2).** Đây là **paper phân tích kèm một bản sửa tối thiểu**:
1. Mọi dạng lạc quan "trên context" hay "trên trạng thái kế tiếp" trong DTDE (RAC, DAC, I2Q, MMQ, hysteretic) đều lệch theo vận may, vì chúng lạc quan trên một biến **chứa nhiễu môi trường**.
2. Lạc quan **chỉ trên phần trạng thái kế tiếp do đồng đội tạo ra**, và lấy kỳ vọng trên phần còn lại, thì không lệch vận may. Phiên bản này hội tụ về giá trị tối ưu của đội *mà không cần quan sát hành động đồng đội*.
3. Chỉ dùng reward thì không đủ; quan sát được tác động của đồng đội thì đủ. Ở giữa là một kết quả phân bậc theo độ nhiễu của bằng chứng.

**Thay đổi chính so với v2:**
- Bỏ (B3) "thấy hành động đồng đội". Setting giờ là DTDE chuẩn, trong đó đồng đội hiện trong obs như trong MPP-state: z được tiết lộ **bằng vị trí**.
- z là **toàn bộ tác động của đồng đội lên trạng thái kế tiếp** (vị trí kế tiếp của đồng đội), không còn là cờ nhị phân "tham gia". Vì thế pha tiếp cận cũng được lạc quan.
- Bỏ β, b⁻ và mạng Bayes động khỏi phương pháp chính. Mạng Bayes chỉ xuất hiện trong kết quả phân bậc (§4.5), nơi tác động của đồng đội bị ẩn và chỉ có bằng chứng nhiễu.

---

## 1. Động lực

**M1. Thế lưỡng nan stochasticity–miscoordination** (Wei & Luke 2016; Palmer et al. 2018).
- Lạc quan để thoát RO (hysteretic, lenient, distributed Q) đuổi theo vận may khi kết quả có nhiễu.
- Trong DTDE, các phương pháp lạc quan dựa trên trạng thái kế tiếp thừa hưởng đúng lỗi này. Theo bản khảo sát `lit_dtde.md`: I2Q lấy max trên s' (cần môi trường tất định), MMQ lấy max trên các ứng viên s' trong hộp quantile, BQL và MMQ đều chỉ ra I2Q suy thoái khi có nhiễu.

**M2. Phân loại hindsight: biến không biết trước so với kết quả** (Mệnh đề 1).
- Lạc quan trên một biến c là đúng loại khi c được xác định trước nhiễu và chỉ do đồng đội tạo ra.
- Return bin (RAC), context chứa transition bước t (DAC), và toàn bộ s' (I2Q, MMQ) đều chứa nhiễu, nên max theo chúng là hindsight optimisation.

**M3. Tác động của đồng đội thường quan sát được mà không cần thấy hành động.** Trong các task phối hợp theo vị trí (predator-prey, gặp nhau, đẩy vật), đồng đội tác động lên thế giới chủ yếu qua *vị trí* của họ, và vị trí nằm trong obs. Tách s' = (x', y'), với x' là phần do đồng đội và y' là phần môi trường/chính mình, là đủ để lạc quan đúng chỗ.

---

## 2. Thiết lập (cho định lý chính)

- Markov game hợp tác, n agent, reward chung, γ < 1. Mọi agent quan sát s (setting MPP-state). §4.5 xét trường hợp quan sát một phần.
- **Phân tích nhân tử** s = (x, y): x = trạng thái của các đồng đội của i (vị trí, cờ), y = phần còn lại (vị trí của i, con mồi, vật).
- **(F1) Đồng đội tác động qua x' (lumpability chính xác):**
  - P(x' | s, a) = P_x(x' | s, a^{−i}): bước kế tiếp của đồng đội phụ thuộc hành động của họ. Nó có thể bị ảnh hưởng bởi a_i (va chạm), khi đó thêm a_i vào điều kiện.
  - P(y' | s, a, x') = P_y(y' | s, a_i, x'): phần còn lại chỉ phụ thuộc hành động đồng đội qua x'.
  - R(s, a, s') = R(s, a_i, x', y').
  - Điều này đúng trong predator-prey theo vị trí: capture xác định bởi kề cận sau khi di chuyển. Nó sai khi đồng đội có hành động "vô hình" như catch hay LOAD (§6).
- **(F2) Không biết trước:** x'_t được xác định trước nhiễu kết quả ω_t (capture trượt, reward nhiễu, con mồi đi ngẫu nhiên tác động lên y').
  - Đồng đội đi theo động học tất định khi biết hành động: nhiễu, nếu có, nằm ở y'.
  - Nếu chính bước đi của đồng đội có trượt, (F2) bị vi phạm, và §4.4 chặn phần lệch.
- **Tập khả thi** F(s) = {x' : ∃ a^{−i}, P_x(x' | s, a^{−i}) > 0}: các bước kế tiếp mà động học cho phép, ví dụ mỗi đồng đội đi tối đa 1 ô.
  - Tập này **không tầm thường**: kích thước ≤ 5^{n−1} và phụ thuộc tường hay vật cản. Nó **không** phải tập hành động.

---

## 3. Phương pháp TFQ (mỗi agent, chỉ dùng thông tin cục bộ)

- **Q theo tác động của đồng đội:** Q_θ(o_t, a, x') với x' là phần đồng đội của o_{t+1}. Thực tế là bản đồ chiếm chỗ vô danh của đồng đội *quanh mục tiêu của i*; §5 bàn phép chiếu cục bộ.
- **Target:**

  y_t = r_t + γ(1 − d_t) max_{a'} max_{x'' ∈ F(o_{t+1})} Q_θ̄(o_{t+1}, a', x'')

  L = (Q_θ(o_t, a_t, x'_t) − y_t)². Nhãn x'_t được đọc trực tiếp từ o_{t+1}, luôn quan sát được, nên không có soft label hay bước bị bỏ.
- **Hành động:** a_t = argmax_a max_{x' ∈ F(o_t)} Q_θ(o_t, a, x').
  - Khám phá: ε-greedy chuẩn.
  - **Quy tắc chọn cân bằng** (Lauer & Riedmiller 2000): chỉ đổi hành động greedy khi giá trị lạc quan tăng ngặt quá một ngưỡng η > 0. Đây là quán tính argmax, và hoàn toàn cục bộ.
- **Tính max:** F(o) được liệt kê theo động học, chỉ cho các đồng đội trong bán kính R_loc quanh mục tiêu của i. Hypernetwork head cho phép đánh giá Q cho mọi x'' trong một lần forward (như CC-RAC).
- **Chống winner's curse khi xấp xỉ hàm:** trong max theo x'', dùng min của hai head độc lập (clipped double-Q). Đây là heuristic nằm ngoài toán tử được phân tích.

**So sánh trực tiếp các toán tử** (cùng ký hiệu; s' = (x', y')):

| Phương pháp | Target bootstrap | Lạc quan trên |
|---|---|---|
| IQL | E_{s'}[max_{a'} Q(s', a')] | không |
| I2Q / MMQ | max_{s'} [Q_ss(s, s')] / max trên ứng viên s' | **cả x' lẫn y'** (vận may) |
| DAC | max_c Q(s, a, c), với c suy từ transition gồm kết quả | đồng đội + kết quả |
| RAC | max_c Q_twin(τ, c, a), với c = return bin | đồng đội + kết quả |
| Friend-Q | max_{a', a^{−i}'} Q(s', a', a^{−i}') | hành động đồng đội (cần thấy hành động) |
| **TFQ** | E_{y'}[max_{a'} max_{x''∈F(s')} Q(s', a', x'')], lấy kỳ vọng qua mẫu | **chỉ x'** (không cần thấy hành động) |

---

## 4. Lý thuyết

### 4.1 Mệnh đề 1 (phân loại hindsight)
- (a) Nếu c được xác định trước ω_t (non-anticipative), thì E[Y | s, a, c] lấy tích phân theo ω_{≥t}. Max theo c là lạc quan chỉ trên những gì sinh ra c.
- (b) Nếu c = f(ω_t, …), thì E_c[max_a E[Y | s, a, c]] − max_a E[Y | s, a] = EVPI(ω_t) ≥ 0. Đây là giá trị thông tin hoàn hảo về nhiễu (Brown, Smith & Sun 2010). Một phép max theo c chọn c may mắn nhất, nên lệch này không giảm theo dữ liệu.
- (c) Áp dụng: return bin (RAC), context gồm (r_t, s_{t+1}) (DAC) và s' đầy đủ (I2Q, MMQ) đều thuộc (b). x' dưới (F2) thuộc (a).

### 4.2 Mệnh đề 2 (toán tử TFQ)
Định nghĩa (𝒯Q)(s, a_i, x') = E_{y' ~ P_y(·|s, a_i, x'), ω}[R + γ max_{a'} max_{x'' ∈ F(s')} Q(s', a', x'')].
- (a) 𝒯 là γ-contraction: max trên tập F(s') không phụ thuộc Q là không giãn. Điểm bất động Q^TF là duy nhất.
- (b) Dưới (F1): Q^TF(s, a_i, x') = max_{a^{−i} : x' khả thi} Q*_team(s, a_i, a^{−i}) theo nghĩa lumped. Do đó max_{x'} Q^TF(s, a_i, x') = max_{a^{−i}} Q*_team(s, a_i, a^{−i}).
  - *Chứng minh:* thay Q*_team vào; theo (F1), R và P_y phụ thuộc a^{−i} chỉ qua x'. Max theo a^{−i} của một hàm của x' bằng max theo x' ∈ F(s). Kết luận theo tính duy nhất của điểm bất động. ∎
- (c) Q^TF không phụ thuộc chính sách của đồng đội (target không chứa π_{−i}) và chỉ phụ thuộc ω qua kỳ vọng.
- *Ghi chú:* với x'' ∉ F(s'), Q(s', ·, x'') không được định nghĩa bởi 𝒯 (điều kiện hoá trên biến cố xác suất 0). "Max-all so với F" vì thế là một phát biểu về *ngoại suy khi xấp xỉ hàm*, xem Nhận xét 7. (Sửa v2: Mệnh đề 2(d) cũ không phải tính chất của toán tử.)

### 4.3 Định lý 3 (chỉ có reward thì không đủ: bất khả ở mức toán tử)
- Gọi Φ là một ánh xạ từ luật cục bộ hiện tại P_i(o, a, r) sang hành động, trong đó o không chứa thông tin về đồng đội.
- Tồn tại hai game có cùng P_i:
  - G_A: climbing tất định, đồng đội khám phá với tần suất p;
  - G_B: đồng xu môi trường có cùng phân phối kết quả.
- Mục tiêu được chỉ định là a*_A = argmax_a max_{a_j} R và a*_B = argmax_a E[r | a]. Chúng khác nhau. ∎
- *Phạm vi:* không bao phủ các quy tắc khai thác drift, lịch ε_k đã biết, hay thống kê nhiều cửa sổ. Đây là bổ đề nhận dạng (folklore). Nó cho thấy cần *một* bằng chứng quy về đồng đội; nó không cho thấy cần *hành động*.

### 4.4 Định lý 4 (đủ: tác động của đồng đội quan sát được; Markov game, dạng bảng)
**Giả thiết:** (F1), (F2), s quan sát được, Robbins–Monro, ω có kỳ vọng 0 và phương sai hữu hạn (có thể phụ thuộc (s, a)), và **mọi (s, a_i, x') với x' ∈ F(s) được thăm vô hạn lần**. Điều kiện đủ cho giả thiết cuối là ε_k ≥ c·k^{−1/(nL)}, với L là độ dài đường tối đa tới trạng thái cần thăm, vì xác suất thăm một bộ cụ thể ≳ (ε/|A|)^{nL}.

**Khi đó:**
- (i) Q_i → Q^TF với xác suất 1, với mọi phân phối ω thoả giả thiết.
- (ii) Nếu hành động chung tối ưu (lumped theo x') là duy nhất ở mỗi trạng thái, greedy chung hội tụ về chính sách tối ưu của đội. Với nhiều tối ưu, áp dụng quy tắc quán tính argmax: sau khi Q đã ở trong biên η/2 của Q^TF, lập luận phối hợp của Lauer & Riedmiller (2000) áp dụng *trên Q^TF*, vì đó là bảng tất định về kỳ vọng.
- (iii) Với **n tuỳ ý**: x' là trạng thái chung (vô danh) của mọi đồng đội. (F1) ở dạng vô danh đúng khi thế giới phụ thuộc đồng đội chỉ qua bản đồ chiếm chỗ.

**Chứng minh (phác thảo):**
- Theo (F1), agent i có một MDP *dừng* trên (s, a_i, x'), với kernel P_y và reward kỳ vọng không phụ thuộc π_{−i}.
- 𝒯 là toán tử tối ưu Bellman của MDP đó, với "đối tác" chọn x' ∈ F. Đây là một MDP với tập hành động mở rộng {(a_i, x')} và chuyển trạng thái P_y.
- Q-learning off-policy hội tụ (Watkins & Dayan 1992; Tsitsiklis 1994), vì kernel dừng không phụ thuộc chính sách hành vi. Điều này khác với IQL, mà kernel cục bộ trôi theo π_{−i}.
- (ii) Theo Mệnh đề 2(b), greedy theo max_{x'} Q^TF là thành phần của hành động chung tối ưu.
- (iii) Như trên, với x' là occupancy vô danh. ∎

**Khác với Friend-Q** (Littman 2001):
- (1) Không cần quan sát hành động: chỉ cần quan sát tác động (vị trí kế tiếp).
- (2) Tập đối tác là F(s) theo động học, không phải A^{n−1}. Nhiều hành động có thể gộp về cùng x' (va chạm, tường).
- (3) Vô danh với n tuỳ ý.
- (4) Không lệch vận may *có* điều kiện (F2): Friend-Q dùng hành động nên tự động thoả; còn I2Q dùng s' nên vi phạm.

**Phần lệch khi (F2) bị vi phạm** (bước đi của đồng đội có trượt ν): Q^TF − Q^*_team ≤ γ/(1−γ) · EVPI(ν), tính trên x'. Phần lệch chỉ đến từ nhiễu *trên x'*, không đến từ nhiễu trên y'. So với I2Q, lệch của I2Q gồm cả EVPI(ω) trên y'.

### 4.5 Định lý 5 (phân bậc: tác động của đồng đội bị ẩn, chỉ có bằng chứng nhiễu; vai trò của mô hình Bayes)
**Setting:** x' không quan sát trực tiếp. Agent nhận bằng chứng e_t ~ C(e | x'_t, s_t, a_t), ví dụ reward ở MPP-dac. C độc lập với ω khi biết x', hoặc là một mô hình gộp mà nhiễu ω đã nằm trong C.
- **(a) Khả thi khi C nhận dạng được.**
  - Nếu C đã biết (hoặc nhận dạng được) và đơn ánh (ma trận nhầm lẫn có hạng đủ theo x'), dùng nhãn mềm γ_t(x') = P(x'_t | toàn bộ dữ liệu cục bộ của episode, **gồm cả reward**) từ mô hình Bayes đúng.
  - Theo bổ đề nhãn mềm: argmin E[Σ_{x'} γ_t(x')(Q − Y)²] = E[Y | s, a, x'_t], cần Y đo được theo σ-đại số của dữ liệu cục bộ.
  - Khi đó TFQ với nhãn mềm có cùng điểm bất động Q^TF.
- **(b) Nhận dạng qua thời gian.**
  - Giả sử x có động học Markov với support đã biết, ví dụ vị trí đồng đội đổi tối đa 1 ô mỗi bước, còn nhiễu kết quả là i.i.d. mỗi bước.
  - Khi đó (x, e) là một HMM, và tham số của C cùng động học nhận dạng được từ phân phối của ba quan sát liên tiếp dưới điều kiện hạng (Allman, Matias & Rhodes 2009).
  - **Đây chính là vai trò hợp lệ của mạng Bayes động:** tách *trạng thái đồng đội dai dẳng* khỏi *nhiễu kết quả i.i.d.* nhờ cấu trúc thời gian. Điều này một quan sát đơn lẻ (cặp game sinh đôi ở Định lý 3) không làm được.
- **(c) Bất khả khi C không đơn ánh.** Nếu hai giá trị x' có cùng C(· | x') và khác Q^TF, không quy tắc cục bộ nào phân biệt được chúng. Định lý 3 là trường hợp cực đoan, khi C không mang thông tin.
- **(d) Sai mô hình:** |Q̂ − Q^TF| ≤ (1/(1−γ)) · ‖Y − Q‖_∞ · sup E|γ̂ − γ| / inf E[γ̂]. Lỗi lớn nhất ở các x' hiếm.
- *Trạng thái:* (a), (c) và (d) là các phát biểu chặt. (b) dựa vào kết quả nhận dạng HMM đã biết; ước lượng nhất quán trong lúc cùng học (động học x trôi theo π_{−i}) chưa được chứng minh.

### 4.6 Nhận xét 6 (β và belief-mean)
- Mọi tổ hợp lồi giữa nhánh trung bình (IQL) và nhánh max trong target đều đưa RO trở lại. Mô phỏng vòng 2: β = 0.5 cho kết quả ngang IQL.
- Vì vậy TFQ dùng nhánh max thuần, còn IQL chỉ là mốc so sánh. Không có kết quả tích cực nào cho β ∈ (0, 1).

### 4.7 Nhận xét 7 (F so với max-all khi xấp xỉ hàm)
Khi dùng mạng, Q(s', a', x'') với x'' ∉ F(s') là *ngoại suy* chưa từng được huấn luyện. Max-all lấy max cả trên các giá trị ngoại suy, nên overestimation bị chặn bởi sai số ngoại suy lớn nhất. Đây cùng hiện tượng với việc teacher của RAC lấy max trên các return bin chưa bao giờ được thăm. Dùng F loại bỏ nguồn lệch này. Đây là một giả thuyết thực nghiệm, không phải định lý.

---

## 5. Phép chiếu cục bộ cho n lớn (heuristic, nằm ngoài định lý)
- Thay x' toàn cục bằng x'_loc = bản đồ chiếm chỗ của đồng đội trong bán kính R_loc quanh mục tiêu của i.
- Phép chiếu đúng khi các mục tiêu không tương tác ngoài R_loc. Sai số chiếu bị chặn bởi γ/(1−γ) · sup|R phụ thuộc vào đồng đội ngoài R_loc|. Đồng đội ngoài R_loc được lấy trung bình như môi trường.

## 6. Giới hạn
1. (F1) loại các task có hành động vô hình của đồng đội (catch trong Pursuit, LOAD trong LBF). Ở đó tác động chỉ lộ ra qua kết quả, nên ta rơi vào Định lý 5 với C phụ thuộc kết quả. Những task này không phải benchmark chính.
2. Lợi thế lý thuyết so với hysteretic/lenient chỉ xuất hiện khi **kết quả phối hợp có nhiễu**. Các benchmark chuẩn không có điều này, nên cần biến thể có capture xác suất q < 1 cộng một nguồn vận may (hành động xổ số).
3. Max trên F tăng theo |F|, nên cần phép chiếu cục bộ (§5).
4. Định lý 4 dạng bảng. Phần xấp xỉ hàm dựa vào các heuristic ở §3 và Nhận xét 7.
5. Trong MPP, bước đi ngẫu nhiên của con mồi có thể chặn bước đi của predator, nên x' phụ thuộc nhẹ vào nhiễu và (F2) bị vi phạm nhẹ. Phần lệch bị chặn bởi EVPI trên x' (§4.4).

## 7. Đóng góp
1. **Phân loại hindsight** (Mệnh đề 1) và hệ quả kiểm chứng được: RAC, DAC, I2Q và MMQ lệch vận may dưới nhiễu kết quả, còn các phiên bản điều kiện hoá theo biến không biết trước của chúng thì không.
2. **Cặp đủ/không đủ, cộng kết quả phân bậc** (Định lý 3, 4, 5): reward-only không đủ; tác động quan sát được thì đủ, *không cần thấy hành động*; bằng chứng nhiễu dùng được khi kênh nhận dạng được, kể cả nhận dạng qua tính dai dẳng theo thời gian, đây là chỗ mạng Bayes động là cần thiết.
3. **TFQ:** một bản sửa tối thiểu cho dòng I2Q/MMQ. Toán tử là contraction, kernel dừng, hội tụ về tối ưu đội với n tuỳ ý trong setting (F1)–(F2).

## 8. Trả lời phản biện vòng 2

| Điểm | Xử lý |
|---|---|
| T-N1 / M-F4: z nhị phân không phủ pha tiếp cận; (B1) không chính xác | z = toàn bộ tác động x' của đồng đội; (F1) là lumpability chính xác, không còn mệnh đề "thành phần khác"; F(s) không tầm thường |
| T-N2 / M-F1: (B3) làm DBN thừa | Bỏ (B3) và DBN khỏi phương pháp chính. DBN chỉ còn trong Định lý 5 (tác động ẩn + bằng chứng nhiễu), với vai trò nhận dạng qua thời gian |
| T-N3: "cần và đủ" nói quá | Đổi thành "reward-only không đủ, quan sát tác động thì đủ, phân bậc ở giữa" (Định lý 5) |
| T-N4: GLIE sai, phá hoà sai, độ mới | Giả thiết thăm vô hạn lần, kèm điều kiện đủ ε_k ≥ c·k^{−1/(nL)}; quán tính argmax kiểu Lauer–Riedmiller thay quy ước theo thứ tự; nêu rõ khác biệt với Friend-Q |
| T-N5: MAR | Trong setting chính x' luôn quan sát được, không có bước bị bỏ. Trong Định lý 5, γ dùng toàn bộ dữ liệu cục bộ gồm cả reward |
| T-N6: lỗi nhỏ | Mệnh đề 1(b) viết lại bằng EVPI; 2(d) chuyển thành Nhận xét 7; nói rõ toán tử là joint max; heuristic đánh dấu nằm ngoài phân tích; mục tiêu = hàm của s qua phép chiếu cục bộ |
| M-F2: β vô dụng | Bỏ β (Nhận xét 6) |
| M-F3: F so với max-all chỉ là chuyện xấp xỉ hàm | Nhận xét 7, là giả thuyết thực nghiệm |
| M-F5: (B3) đổi lớp bài toán | Bỏ (B3); setting DTDE chuẩn với đồng đội hiện trong obs (MPP-state) |
| M-F6: Pursuit ép catch thừa, chọn cân bằng | Pursuit ra khỏi benchmark chính (catch vô hình, §6.1); quán tính argmax cho chọn cân bằng; x' là occupancy nên không còn "số người catch" nhị phân |
| M-F7: độ mới | Định vị lại thành paper phân tích + bản sửa cho dòng I2Q/MMQ (§7) |
| M-§4: baseline cùng đặc trưng | Cần (không có kết quả ở đây): Friend-Q sâu trên biến thể thấy hành động; hysteretic/lenient/expectile với x' làm input; MF-Q; DAC (context gốc và context = x'); I2Q; MMQ; BQL; RDO; RAC; HC-RAC; IQL. Ablation: F so với max-all; có/không quán tính; nhiễu kết quả có/không |
