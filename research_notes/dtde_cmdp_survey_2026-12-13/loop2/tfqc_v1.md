# TFQ-C v1: lạc quan khả tín trên tác động của đồng đội

> **Đã bỏ (2026-12-14).** Hai động lực của bản này bị chính các phép đo của tôi bác: (O2) dịch reward làm sập cả IQL và hysteretic, không riêng họ Friend; (C3) kế hoạch chung của agent 0 cho cùng return với chính sách phi tập trung, nên không có phối hợp lệch do bảng khác nhau. Bản này chưa từng gửi phản biện. Hướng thay thế: `atfq_v1.md`.

*Vòng 1 của vòng lặp đề xuất – phản biện thứ hai. Người đề xuất: Claude. Mục tiêu của vòng lặp: một phương pháp hơn Friend-Q **về mặt phương pháp**, không chỉ về điều kiện quan sát.*

**Ràng buộc (của người dùng, không đổi):** DTDE, mỗi agent chỉ dùng thông tin cục bộ; ε-greedy chuẩn như IQL, lịch chung; không sửa RAC.

**Quy ước trong tài liệu:** "đã đo" là số từ `baselines/QLearning/tabular/tabular_mpp.py` (MPP-D 4×4, P = 1, 16 seed, 20k episode, tối ưu của đội 34.22). "Dự đoán" là chưa chạy.

---

## 1. Vấn đề: TFQ v4 chưa hơn Friend-Q

**O1 (đã đo). TFQ hoà Friend-Q.**

| | return greedy cuối | săn một mình / episode |
|---|---|---|
| Friend-Q, hành động thật | 28.72 ± 0.36 | 5.6 |
| Friend-Q, hành động suy ra từ Δvị trí | 28.17 ± 0.23 | 5.1 |
| TFQ (count gate) | 28.76 ± 0.25 | 5.2 |
| TFQ + quy ước cấu hình (η = 0.05) | 14.05 ± 0.41 | 2.6 |
| hysteretic β = 0.01 (baseline tốt nhất) | 25.33 ± 0.44 | 9.3 |

Lý do cấu trúc: "hành động suy ra, bước bị chặn coi là đứng yên" chính là tác động x'. Hai phương pháp học cùng một bảng Q(s, a_i, x'); TFQ chỉ thêm count gate và quy ước. Gate không tạo khác biệt; quy ước làm hại.

**O2 (đã đo). Dịch reward một hằng số làm sập mọi phương pháp kiểu Friend.**
Cộng −1 vào reward mỗi bước. Episode dài cố định nên chính sách tối ưu không đổi. Return báo cáo đã trừ phần dịch.

| | shift 0 | shift −1 |
|---|---|---|
| TFQ | 28.76 | −29.94 |
| Friend-Q suy ra | 28.17 | −26.93 |
| Friend-Q suy ra + mặt nạ tường | – | −30.66 |
| Friend-Q suy ra + khởi tạo bi quan (−300) | – | −7.37 |
| Friend-Q hành động thật | 28.72 | −26.25 |
| IQL, hysteretic | 7.47, 25.33 | *đang chạy* |

Dự đoán trước đó của tôi ("TFQ bất biến nhờ gate") **sai**.

**O3 (đã đo một nửa). Còn 16% dưới tối ưu, với khoảng 5 lần săn một mình mỗi episode.** Chưa biết khoảng cách này do phối hợp lệch hay do học chưa xong. Chẩn đoán đang chạy: cho cả hai predator thực hiện kế hoạch chung tốt nhất theo bảng của agent 0 (`central`). Nếu `central` gần tối ưu thì khoảng cách là do phối hợp lệch.

## 2. Chẩn đoán: toạ độ đồng đội là dữ liệu offline

Trong toán tử kiểu Friend, agent lấy max trên x' nhưng **không chọn được x'**. Dữ liệu theo chiều x' do chính sách của đồng đội thu thập. Từ góc nhìn của agent i, chiều a_i là online, chiều x' là offline. Ba hệ quả:

- **C1. Lạc quan không tự sửa.** Trong Q-learning thường, ô bị ước lượng quá cao được chọn greedy, được thăm, rồi được sửa. Ở đây ô (s, a_i, x') chỉ được thăm khi **đồng đội** tạo ra x'. Nếu x' không phải lựa chọn greedy của đồng đội, tốc độ sửa là ε/|A| lần tốc độ thường, và tiến về 0 khi ε giảm. Điều này giải thích O2: với bước học 0.1 và Q khởi tạo 0, ô ít thăm còn gần 0, cao hơn mọi giá trị thật (âm), và phép max chọn nó.
- **C2. Cặp không khả thi là ngoài phân phối vĩnh viễn.** Đo trên MPP-D 4×4: 28% số cặp (a_i, x') không khả thi; ở trạng thái hai predator gần nhau, 98% có ít nhất một cặp không khả thi do va chạm.
- **C3. Hy vọng không bao giờ thành hiện thực.** Phép max giả định đồng đội sẽ làm x' tốt nhất. Nếu đồng đội đang ổn định ở một x' khác (nhiều tối ưu, hoặc Q của hai bên lệch nhau), agent vẫn tiếp tục hy vọng. Friend-Q không có cơ chế chọn cân bằng (Littman 2001 đã nêu).

C1 và C2 là đúng các bệnh của offline RL (ước lượng quá cao ở vùng ít dữ liệu, hành động ngoài support). C3 là bài toán chọn cân bằng.

**Bổ đề 1 (lạc quan không tự sửa; phác thảo).** Xét bước học hằng α, khởi tạo q₀, và một ô (s, a, x) có giá trị đích cố định Q* < q₀. Sau k lần thăm, sai số là (1−α)^k (q₀ − Q*). Số lần thăm ô này đến thời điểm T là Σ_t 1[s_t = s, a_t = a, x'_t = x]. Nếu x không phải tác động greedy của đồng đội tại s, kỳ vọng số lần thăm ≤ Σ_t P(s_t = s, a_t = a) · ε_t · m_x/|A|, với m_x là số hành động của đồng đội cho ra x. Với IQL, ô bị ước lượng cao của **chính mình** được thăm với xác suất ≥ 1 − ε_t mỗi lần tới s. Tỷ số tốc độ sửa là O(ε_t/|A|).

## 3. Phương pháp TFQ-C

Giữ nguyên TFQ: bảng Q(s, a_i, x'), nhãn x' đọc từ quan sát kế tiếp, count gate, ε-greedy chuẩn. Thay ba thứ.

**M1. Bước học không phụ thuộc khởi tạo.** α_N = max(1/N(s, a, x'), α). Mẫu đầu tiên ghi đè giá trị khởi tạo.
- Lý do được phép: target của TFQ không chứa chính sách đồng đội, nên là hồi quy trên một đích dừng. IQL cần bước hằng để bám đích trôi; TFQ thì không.
- Xử lý C1 cho phần sai số do khởi tạo. Không xử lý sai số do mẫu nhiễu.

**M2. Belief về tác động của đồng đội.** b_t(x' | s): tần suất có trọng số gần đây (hệ số quên λ_b) của tác động đồng đội tại s. Cập nhật mỗi timestep, chỉ dùng quan sát cục bộ.
- Bản neural: mạng hồi quy dự đoán x' từ lịch sử cục bộ, huấn luyện bằng likelihood trên nhãn x' quan sát được (nhãn miễn phí).
- Đây là "context cập nhật theo timestep và dùng lúc suy luận", với context là tác động của đồng đội.

**M3. Toán tử lạc quan khả tín.** Với mỗi hành động a của mình:

  V_κ(s, a) = max { E_p[Q(s, a, x')] : p là phân phối trên các x' qua gate, KL(p ‖ b_G(· | s, a)) ≤ κ }

trong đó b_G là b chuẩn hoá lại trên các cặp qua gate của a. Chọn a = argmax_a V_κ(s, a), rồi ε-greedy.
- **κ = ∞:** TFQ (max trên support). **κ = 0:** joint-action learner trên tác động.
- **Ý nghĩa của κ:** dồn toàn bộ xác suất vào một x' tốn log(1/b(x')) nat. Vậy x' được tin hoàn toàn khi và chỉ khi đồng đội đang làm nó với xác suất ≥ e^{−κ}. Mặc định κ = log 2: "một bit lạc quan".
- **Nghiệm:** p ∝ b_G · exp(Q/τ), τ tìm bằng chia đôi. Đã kiểm tra với vét cạn (8.56 so với 8.55).
- **Tính chất** (chứng minh trực tiếp): đơn điệu theo κ; đẳng biến với phép dịch và phép co giãn của Q; các kết quả xấu nhận trọng số nhỏ theo hàm mũ, nên độ lớn của hình phạt gần như không ảnh hưởng khi belief còn trải rộng.

**Hai biến thể:**
- **A (chỉ lúc hành động):** target vẫn là max của TFQ. Giá trị học được vẫn là Q^TF, độc lập chính sách. κ chỉ vào luật chọn hành động.
- **B (cả target):** bootstrap bằng max_a V_κ. Thích nghi hơn nhưng target phụ thuộc belief, mất tính dừng.

**Vì sao một toán tử xử lý cả ba hệ quả:**
- C2: x' không khả thi có b = 0, tự bị loại.
- C1: x' hiếm có b nhỏ, muốn tin nó phải trả nhiều nat.
- C3: khi đồng đội ổn định ở x_g, chỉ x_g còn khả tín hoàn toàn; agent chuyển sang đáp ứng tốt nhất với cái đồng đội thật sự làm. Khi belief còn trải rộng (ε lớn, hoặc trạng thái ít thăm), toán tử gần với max: vẫn thoát RO như Friend-Q.

## 4. Lý thuyết: phát biểu và trạng thái

- **Mệnh đề 2 (tính chất toán tử).** Như ở M3. *Trạng thái: chứng minh được, sơ cấp.*
- **Mệnh đề 3 (biến thể A giữ hội tụ giá trị).** Dưới giả thiết của Định lý 4 (v4) và mọi cặp khả thi được thăm vô hạn lần, Q → Q^TF với mọi κ, vì cập nhật không phụ thuộc luật hành động ngoài điều kiện thăm. *Trạng thái: hệ quả trực tiếp.*
- **Mệnh đề 4 (phối hợp tự xác nhận, biến thể A).** Tại s, xét stage game G(s, ·, ·) = Q^TF. Nếu belief của mỗi agent đặt ≥ e^{−κ} lên thành phần của đồng đội trong một cấu hình tối ưu c*, thì cả hai chơi c*, và việc chơi c* giữ belief ở trên ngưỡng (trạng thái hấp thụ, không kể khám phá). *Trạng thái: chứng minh được.*
- **Giả thuyết 5 (chọn cân bằng khi có nhiều tối ưu).** Với hệ số quên λ_b > 0, trôi ngẫu nhiên của belief phá đối xứng và hệ rơi vào một cấu hình tối ưu. Liên quan: adaptive play (Young 1993), fictitious play trong game cùng lợi ích (Monderer & Shapley 1996), biased adaptive play trong OAL. *Trạng thái: giả thuyết, chưa chứng minh.*
- **Mệnh đề 6 (nhiễu trên di chuyển của đồng đội).** Nếu dưới belief, mỗi kết quả trượt có xác suất ≤ δ' và κ < log(1/δ'), thì khối lượng lạc quan dồn được vào kết quả trượt là q(κ, δ') < 1 (nghịch đảo của KL nhị phân), và độ lệch ≤ q(κ, δ') · Δ_sup. TFQ ứng với q = 1. *Trạng thái: chứng minh được.*
- **Rủi ro 7 (cam kết sớm).** Nếu belief dồn vào một tác động chưa tối ưu **trước khi** Q học xong, agent đáp ứng tốt nhất với nó và có thể khoá vào cân bằng kém: RO quay lại. κ = ∞ loại bỏ rủi ro này và đồng thời loại bỏ lợi ích. κ đóng vai lịch leniency. *Không có bảo đảm; phải đo.*

## 5. Công trình liên quan (nói thẳng)

| Công trình | Giống | Khác |
|---|---|---|
| Friend-Q (Littman, ICML 2001) | κ = ∞ là Friend-Q trên tác động | Cần thấy hành động; không chọn cân bằng |
| JAL (Claus & Boutilier 1998) | κ = 0 | – |
| **OAL** (Wang & Sandholm, NeurIPS 2002) | Gần nhất: học Q* của đội rồi chọn cân bằng bằng biased adaptive play, có chứng minh hội tụ về cân bằng tối ưu | Cần thấy hành động chung; dạng bảng; không có support/count |
| ROMMEO (Tian et al., IJCAI 2019), PR2 (Wen et al., ICLR 2019) | Lạc quan về đối tác, chính quy hoá KL về mô hình đối tác thực nghiệm | Cần hành động; khung max-entropy; dạng phạt τ, không đẳng biến co giãn |
| FMQ (Kapetanakis & Kudenko 2002) | Lạc quan có trọng số tần suất | Heuristic, một trạng thái |
| BCQ, CQL, pessimism trong offline RL | Ràng buộc support, phạt theo đếm | Không có đối tác |
| BCO-Q (đề xuất cũ trong dự án này, bị từ chối) | Tập khả tín quanh belief | Khi đó: belief là HMM trên mode chứa reward, và trong game một bước tập khả tín không có vai trò. Ở đây: belief trên tác động quan sát được, và lý do tồn tại là C1–C3 trên task nhiều bước |

Trích dẫn theo trí nhớ, chưa kiểm tra lại nguồn.

**Độ mới tôi tự đánh giá:** vừa phải. Một reviewer khó tính sẽ gọi biến thể A là "OAL trên tác động với quả cầu KL". Phần tôi cho là mới: (i) khung "chiều đồng đội là offline" và Bổ đề 1; (ii) phép thử dịch reward (O2) như một chẩn đoán cho cả họ Friend; (iii) một toán tử duy nhất, không thứ nguyên, cho cả support, bi quan theo đếm và chọn cân bằng.

## 6. Dự đoán đăng ký trước và điều kiện huỷ

| # | Dự đoán | Nếu sai |
|---|---|---|
| Pr1 | `tfq_if` (chỉ M1) ở shift −1 đạt ≥ 80% return của nó ở shift 0 | M1 không đủ; cần phạt theo đếm mạnh hơn |
| Pr2 | Với TFQ, `central` ≥ 32 trong khi phi tập trung là 28.8 | Không có vấn đề chọn cân bằng trên MPP-D; M3 mất động lực ở đây |
| Pr3 | `cred` κ = log 2 hơn `tfq_if` quá 2 SE, số lần săn một mình giảm | Bỏ M3 |
| Pr4 | Trên matrix game (climbing, penalty −100, xổ số) κ = log 2 vẫn 100% | Rủi ro 7 thắng; cần κ lớn hơn hoặc lịch κ |
| Pr5 | Khi có trượt, khoảng cách tới Friend-Q hành động thật của `cred` nhỏ hơn của TFQ | Mệnh đề 6 không có giá trị thực tế |

## 7. Kết quả đã có cho v1

*Điền khi các lần chạy xong; xem `experiments/tabular_mpp_loop2/`.*
