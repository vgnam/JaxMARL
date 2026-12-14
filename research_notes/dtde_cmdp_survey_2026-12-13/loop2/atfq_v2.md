# ATFQ v2: giá trị trên afterstate, lạc quan theo thứ tự

*Vòng 2 của vòng lặp đề xuất – phản biện. Người đề xuất: Claude. Bản này trả lời `review_r1.md` (3/10).*

**Ràng buộc của người dùng (không đổi):** DTDE, mỗi agent chỉ dùng thông tin cục bộ; ε-greedy chuẩn như IQL; không sửa RAC.

**Quy ước:** mọi số là "đã đo" trừ khi ghi "dự đoán". Bảng đầy đủ in bằng `experiments/tabular_mpp_loop2/diagnostics/collect.py`. Mặc định: MPP-D 4×4, P = 1, H = 100, 16 seed, 20k episode, ε giảm tuyến tính 1 → 0.05 trong nửa đầu, tối ưu của đội 34.22. "Cấu hình chung" là centering η = 1, α = 0.02, bước max(1/N, α). Code của mọi bảng: commit `4c76485` trở về sau. Trích dẫn tài liệu từ trí nhớ.

---

## 0. Trả lời phản biện vòng 1

| điểm | xử lý | kết quả |
|---|---|---|
| **F1** lý thuyết không nói về chính sách; hoà làm greedy trên W* chỉ đạt 26.10 | Thêm cơ chế **đáp theo thứ tự** (§3.3) và Mệnh đề B1–B3 về chính sách (§4) | Bảng lệch: 26.85 → **30.43** (ép lệch), TFQ 28.63 → **32.61** (lệch tự nhiên; kế hoạch chung 32.70). Bảng giống nhau: **hơi kém đi** (33.99 → 33.29). Xem §5.2 |
| **F2** fallback bất đối xứng ở bản không mô hình | Đã sửa: khi chưa cặp nào ở s' qua cổng, bootstrap từ chính W(z); không còn "mở cả 25 cặp" | hai bảng bằng nhau từng bit; 33.35 → **33.99 ± 0.21** |
| **M1** thực chất là Q-learning tập trung trên post-decision state; thiếu `mate=mean` | Nhận. Định vị lại ở §1. Chạy hai ablation toán tử | kỳ vọng thay max: **10.06**; lạc quan cả trên kết quả: **3.34** (so với 33.70) |
| **M2** trộn bốn yếu tố | Bảng thêm từng yếu tố (§5.1). Chưa chạy đủ lưới 2×3×2×2; nêu rõ phần thiếu | xem §5.1 |
| **M3** chẩn đoán O3 bị phản bác cho TFQ | Rút O3 như một cơ chế chung. Giữ lại phần đã đo | §5.5 |
| **M4** P2 bị bác, P1 sai đối thủ | Nhận cả hai. Ghi rõ ở §5.6 | – |
| **M5** (A) chỉ đúng trên MPP-D | Chạy slip 0.1, 0.2 và MPP chuẩn. Bản v1 không mô hình **sập** khi có slip (−24.5). Sửa: kỳ vọng trên dịch chuyển của chính mình (§3.2) | slip 0.1: −24.49 → **17.07** (đáp theo thứ tự: 18.54; Friend-Q 17.26). MPP chuẩn: 28.59, có đáp theo thứ tự **31.35** (Friend-Q 32.00). Xem §5.3 |
| **M6** một lưới 4×4 | Thêm 5×5 (8 seed). Quan sát cục bộ, n > 2, xấp xỉ hàm: vẫn chưa có | §5.4 |
| nhỏ 3: "đích dừng" sai chữ | Sửa: kernel K không phụ thuộc chính sách; target vẫn bootstrap | §3.1 |
| nhỏ 4: centering không giữ greedy trong lúc học | Nhận; chỉ khẳng định ở giới hạn | §3.4 |
| nhỏ 8: 34.5 > 34.22 | Bỏ các mốc 4 seed khỏi bảng chính | – |
| nhỏ 9: ATFQ-F dùng cả luật chặn ở ô con mồi | Nhận; ATFQ-F chỉ còn là **đối chứng trên** (oracle kinematics), không phải phương pháp đề xuất | §3.2 |

## 1. Định vị (viết lại)

Tôi bỏ cách nói "hơn Friend-Q về phương pháp". Phát biểu mới gồm hai phần, tách bạch:

1. **Phần giá trị (không mới về nguyên lý).** Khi một bước chia được thành nửa do các agent quyết định (s → z) và nửa do môi trường quyết định (z → r, s'), mỗi agent tự chạy Q-learning tối ưu của đội trên post-decision state z. Đây là afterstate của Sutton & Barto §6.8 và post-decision state của Powell, áp vào MDP của đội. Điều đáng nói là nó **chạy được trong DTDE mà không cần thấy hành động của đồng đội và không cần giao tiếp**, vì z đọc được từ (s, s'). Friend-Q cần hành động; TFQ v4 không cần nhưng học thừa và bị lệch bảng (§5.2).
2. **Phần chính sách (phần tôi cho là đóng góp).** Giá trị tối ưu của đội không đủ để hành động: có nhiều afterstate tối ưu, và hai agent có thể có bảng khác nhau. Friend-Q, Distributed Q và TFQ v4 đều bỏ ngỏ chỗ này hoặc cần môi trường tất định. Tôi đề xuất **lạc quan theo thứ tự**: agent mang chỉ số nhỏ lạc quan; agent kia đáp lại hành vi *quan sát được* của agent trước trong một quả cầu KL. Không có ngưỡng nào phải thống nhất giữa hai agent.

## 2. Thiết lập

- Markov game hợp tác, 2 agent, reward chung, mỗi agent thấy s nhưng không thấy hành động của agent kia.
- **(K) Nửa sau của bước chỉ phụ thuộc z.** Có z = ζ(s, s') đọc được từ quan sát sao cho P(r, s' | s, a, z) = K(r, s' | z). Trên MPP-D và trên MPP có slip, (K) đúng tuyệt đối (kiểm chính xác: độ lệch của Q* trong cùng một z là 0.0).
- **(D) Nửa đầu tất định:** z = h(s, a_i, x') với x' là tác động của đồng đội. v1 cần (D). v2 **không cần**: agent học phân phối dịch chuyển của chính mình p_i(d | s, a_i, x') (§3.2). Khi (D) sai ở phía đồng đội (đồng đội trượt), phép max trên x' vẫn lạc quan về việc đồng đội không trượt; đây là độ lệch Δ_sup của Định lý 4(iv) trong v4.
- Friend-Q với hành động thật không cần (K) lẫn (D). Đó là ưu thế thật của nó và được đo ở §5.3.

## 3. Phương pháp

### 3.1 Giá trị
Mỗi agent i giữ W_i(z). Sau khi quan sát (s, a_i, r, s') và đọc z:

  W_i(z) ← W_i(z) + α_N [ (r − r̄_i) + γ V_i(s') − W_i(z) ],  V_i(s') = max_{a'} max_{x'' ∈ G_i(s', a')} Σ_d p_i(d | s', a', x'') W_i(z(s'; d, x''))

- Max chạy trên hành động của mình và tác động của đồng đội. Kỳ vọng chạy trên nhiễu của môi trường (qua mẫu) và trên dịch chuyển của chính mình (qua p_i).
- Kernel K không phụ thuộc chính sách của ai. Target vẫn bootstrap trên W nên không dừng; α_N = max(1/N(z), α) có sàn α.
- Nếu chưa cặp nào ở s' qua cổng, V_i(s') := W_i(z). Quy tắc này không dùng hình học và giống nhau ở hai agent (sửa F2).

### 3.2 Mô hình dịch chuyển của chính mình và cổng
- Agent đếm C_i(s, a_i, x', d): số lần dịch chuyển d của chính mình đi kèm (a_i, x') tại s. p_i là tần suất. Cặp (a_i, x') qua cổng G_i khi đã thấy ít nhất một lần.
- Khi kinematics tất định, p_i là one-hot và phương pháp trùng v1 (đã kiểm: hai bảng bằng nhau từng bit).
- v1 nhớ dịch chuyển *lần gần nhất*. Với slip 0.1, bản đó cho −24.49 (kế hoạch chung 3.48).
- **ATFQ-F** thay C_i và G_i bằng luật di chuyển thật, kể cả luật chặn ở ô con mồi. Nó chỉ là đối chứng trên.

### 3.3 Hành động: lạc quan theo thứ tự
Gọi U_i(a, x') = Σ_d p_i(d | s, a, x') W_i(z(s; d, x')) trên các cặp qua cổng.
- **Agent 0 (đi trước):** a_0 = hành động đầu tiên có max_{x'} U_0(a, x') ≥ max − η_0. Mặc định η_0 = 0, tức argmax thường. Đây là luật Friend.
- **Agent 1 (đáp):** giữ b(x' | s), tần suất có trọng số gần đây (λ = 0.05) của tác động mà agent 0 đã tạo ra tại s. Chọn

  a_1 = argmax_a max_{p : KL(p ‖ b̃_a) ≤ κ} Σ_{x'} p(x') U_1(a, x')

  với b̃_a ∝ (b + 0.2) giới hạn trên các x' qua cổng cùng a. Giải bằng nghiêng mũ và chia đôi.
- κ = ∞ là Friend; κ = 0 là đáp tốt nhất theo tần suất (kiểu JAL). Tôi dùng κ = log 5 ≈ 1.6: một tác động chiếm ít nhất 20% số lần quan sát thì còn được hy vọng trọn vẹn.
- Chỉ **chọn hành động** của agent 1 đổi. Cập nhật giá trị của cả hai vẫn dùng max, nên W vẫn là giá trị tối ưu của đội và không phụ thuộc chính sách.
- Thông tin dùng: chỉ số của chính mình, và dịch chuyển của agent kia đọc từ s'. Khám phá: ε-greedy chuẩn ở cả hai.
- n agent (chưa thử): agent k lạc quan về các agent đứng sau, đáp theo tần suất với các agent đứng trước.

### 3.4 Centering và bước học (dùng chung, không phải đóng góp)
r̄_i ← r̄_i + η α δ (Naik et al. 2024). Bật cho mọi phương pháp trong "cấu hình chung". Dịch chuyển giá trị chỉ là hằng số ở giới hạn r̄ hội tụ; trong lúc học nó không giữ nguyên greedy.

## 4. Lý thuyết

**A1 (gộp giá trị; giữ nguyên, người phản biện đã xác nhận).** Dưới (K) và (D), Q*_team(s, a) = W*(h(s, a)), và max_{z ∈ Z(s)} W*(z) = V*_team(s).

**A2′ (hội tụ giá trị; phát biểu lại).** Dạng bảng, bước Robbins–Monro, cổng đúng, mọi afterstate tới được được thăm vô hạn lần: W_i → W*. Tôi **rút** câu "yêu cầu thăm yếu hơn" như một khẳng định về độ phức tạp mẫu: dưới ε-greedy hai điều kiện thăm tương đương ở giới hạn, và cổng vẫn cần thấy mọi cặp khả thi một lần. A2′ không nói gì về centering và về bước có sàn α.

**B0 (phản ví dụ cho argmax độc lập; đã kiểm chính xác).** Ngay cả khi W_0 = W_1 = W*, argmax độc lập với phá hoà theo chỉ số cho return 26.10 trên MPP-D (tối ưu 34.22). Sai số bảng bằng 0 mà mất mát không bằng 0: mất mát của luật Friend không chặn được theo sai số giá trị.

**B1 (chính sách dưới lạc quan theo thứ tự; phác thảo).** Giả sử (K), (D), tác động của agent 0 tại s do a_0 quyết định, ‖W_i − W*‖_∞ ≤ e, và agent 0 dùng luật cố định với ngưỡng η_0. Gọi x_0(s) là tác động greedy của agent 0. Khi agent 0 khám phá với xác suất ε thì b(x_0(s) | s) → 1 − O(ε), và với κ < log(1/ε′), ε′ là khối lượng ngoài x_0(s):
- agent 1 chọn hành động có U_1(a, x_0(s)) lớn nhất, sai khác O(δ·span) với δ = δ(κ, ε) → 0 khi ε → 0;
- giá trị thật của afterstate đạt được ≥ max_z W*(z) − η_0 − 4e − O(δ·span(s)).

*Lý do:* agent 0 chọn phần của mình trong một afterstate (η_0 + 2e)-tối ưu theo W*. Với phần đó cố định, mọi lựa chọn tốt nhất của agent 1 theo bảng của nó chỉ kém 2e. Hoà giữa các lựa chọn của agent 1 vô hại vì chúng cùng giá trị.

**B2 (vì sao không cần ngưỡng chung).** Quy ước từ điển đối xứng cần hai agent đồng ý về *tập* afterstate gần tối ưu, tức cần |W_0 − W_1| nhỏ hơn khe giữa các giá trị. Trên MPP-D, 21% trạng thái có một afterstate không tối ưu cách tối ưu dưới 0.05, trong khi sai số bảng đo được là 0.13. B1 chỉ cần η_0 riêng của agent 0.

**Chỗ B1 chưa phủ:** (i) khi agent 0 đổi lựa chọn liên tục giữa các afterstate gần hoà, b trải ra và agent 1 quay về luật Friend; cần η_0 > 0 hoặc quán tính, chưa thử. (ii) Tác động của agent 0 đôi khi phụ thuộc hành động của agent 1 (đi theo chuỗi). (iii) Không có tốc độ hội tụ.

## 5. Thí nghiệm

### 5.1 Thêm từng yếu tố (MPP-D 4×4)

| run | khác gì | cuối | kế hoạch chung | AUC | episode tới 80% / 95% |
|---|---|---|---|---|---|
| TFQ mặc định (α = 0.1, không centering) | – | 28.76 ± 0.25 | 28.76 | 26.11 | 4000 / – |
| TFQ, cấu hình chung | + centering, α = 0.02, 1/N | 28.63 ± 0.55 | 32.13 | 20.86 | 15500 / – |
| TFQ-F, cấu hình chung | + tập khả thi biết trước | 29.13 ± 0.51 | 32.33 | 21.85 | 8000 / – |
| Friend-Q hành động thật, α = 0.02, 1/N, **không** centering | – | 15.81 ± 0.82 | 15.81 | 10.73 | – / – |
| Friend-Q hành động thật, cấu hình chung | + centering | 33.29 ± 0.21 | 33.27 | 27.20 | 5000 / 8500 |
| **ATFQ**, cấu hình chung | gộp theo z, không mô hình | **33.99 ± 0.21** | 33.99 | 32.09 | 2000 / 3000 |
| ATFQ-F, α = 0.02, 1/N, không centering | oracle kinematics | 21.12 ± 0.42 | 21.12 | 23.31 | 1000 / 2000 |
| ATFQ-F, cấu hình chung | + centering | 33.70 ± 0.26 | 33.70 | 33.54 | 500 / 1500 |
| IQL, cấu hình chung | – | 7.96 ± 0.30 | – | 3.44 | – |
| hysteretic β = 0.01, cấu hình chung | – | 2.85 ± 0.15 | – | 1.63 | – |
| hysteretic β = 0 (kiểu Distributed Q), cấu hình chung | – | 0.48 ± 0.26 | – | −0.47 | – |
| hysteretic β = 0.01, mặc định (bảng cũ) | – | 25.33 ± 0.44 | – | – | – |

Đọc bảng:
- Với **cùng thông tin** (không thấy hành động), ATFQ hơn TFQ 5.2 điểm ở mức cuối.
- Friend-Q hành động thật, khi chỉnh đúng, **đuổi kịp ở mức cuối** (33.29 so với 33.99; khác biệt 0.70 ± 0.30). Lợi thế của ATFQ trước Friend-Q là tốc độ (95% ở 3000 so với 8500 episode) và không cần hành động.
- Centering quyết định với cả Friend-Q (15.81 → 33.29) lẫn ATFQ-F (21.12 → 33.70). Nó làm hại hysteretic.
- **Chưa chạy:** α ∈ {0.1, 0.005} × centering cho từng phương pháp; chọn cấu hình trên seed riêng; Double-Q/LCB cho TFQ; QSS/I2Q dạng bảng.

### 5.2 Toán tử và phối hợp

| run (ATFQ-F, cấu hình chung) | cuối | kế hoạch chung |
|---|---|---|
| max trên tác động đồng đội, kỳ vọng trên môi trường (đề xuất) | 33.70 ± 0.26 | 33.70 |
| kỳ vọng trên tác động đồng đội (`mate=mean`, kiểu JAL) | 10.06 ± 0.41 | 16.92 |
| max trên đồng đội **và** lạc quan trên kết quả (bước ×0.01 khi TD âm) | 3.34 ± 0.38 | 3.34 |
| hai bảng bị làm lệch (mỗi agent bỏ 50% cập nhật W) | 26.85 ± 0.53 | 33.73 |
| hai bảng lệch + lạc quan theo thứ tự (κ = 1.6) | 30.43 ± 0.26 | 33.68 |
| hai bảng giống nhau + lạc quan theo thứ tự (κ = 1.6) | 33.22 ± 0.22 | 33.55 |
| TFQ, cấu hình chung (bảng lệch tự nhiên) | 28.63 ± 0.55 | 32.13 |
| TFQ + lạc quan theo thứ tự (κ = 1.6) | **32.61 ± 0.23** | 32.70 |
| ATFQ không mô hình + lạc quan theo thứ tự | 33.29 ± 0.28 | 33.71 |

- **Đáp theo thứ tự giúp khi hai bảng lệch nhau, và chỉ khi đó.** Ép lệch: +3.6 (lấy lại 52% khoảng cách tới kế hoạch chung). TFQ: +4.0, gần như đóng hết khoảng cách (32.61 so với 32.70). Bảng giống nhau: −0.5 (ATFQ-F) và −0.7 ± 0.35 (ATFQ không mô hình).
- **Hệ quả cho so sánh ATFQ – TFQ:** phần lớn khoảng cách 5.2 điểm ở §5.1 là do phối hợp, không phải do chất lượng giá trị. Khi cả hai dùng đáp theo thứ tự: 33.29 so với 32.61 ở mức cuối (0.68 ± 0.36). Lợi thế còn lại của afterstate là **tốc độ**: AUC 31.61 so với 24.22.
- Cả hai nửa của toán tử đều cần: bỏ lạc quan về đồng đội mất 23.6 điểm; thêm lạc quan về môi trường mất 30.4 điểm.
- Khi bảng lệch, luật Friend mất 6.9 điểm so với kế hoạch chung của chính nó. `drop` chỉ bỏ cập nhật W; N, C và r̄ vẫn cập nhật.
- Thử nhanh quy ước từ điển đối xứng (η = 0.05; 4 seed, 3000 episode): 23.0 so với 23.7 khi không có gì. Không cứu được.

### 5.3 Khi (D) sai: slip và MPP chuẩn (10k episode)

| run | slip 0.1 | slip 0.2 | MPP chuẩn |
|---|---|---|---|
| Friend-Q hành động thật | 17.26 ± 0.24 | 5.98 ± 0.35 | **32.00 ± 0.26** |
| TFQ | 5.74 ± 0.42 | −7.30 ± 0.39 | 21.85 ± 0.49 |
| ATFQ v1 (nhớ dịch chuyển gần nhất) | −24.49 ± 0.83 | −22.78 ± 0.72 | 28.30 ± 0.38 |
| ATFQ v2 (kỳ vọng trên dịch chuyển của mình) | 17.07 ± 0.29 | 5.16 ± 0.38 | 28.59 ± 0.42 |
| ATFQ v2 + lạc quan theo thứ tự | 18.54 ± 0.25 | 8.20 ± 0.29 | 31.35 ± 0.34 |
| ATFQ-F (oracle, không slip trong mô hình) | 20.39 ± 0.23 | 9.64 ± 0.32 | – |
| ATFQ-F + lạc quan theo thứ tự | 20.54 ± 0.20 | 9.77 ± 0.26 | – |

Kế hoạch chung của các run trên: ATFQ v2 19.67 / 9.30 / 30.31; ATFQ v2 + đáp theo thứ tự 19.56 / 9.40 / 30.69; Friend-Q 17.26 / 5.99 / 32.00.

Đọc bảng:
- Sửa mô hình dịch chuyển là bắt buộc: −24.49 → 17.07 ở slip 0.1.
- Với slip, ATFQ v2 + đáp theo thứ tự hơn Friend-Q hành động thật (18.54 so với 17.26; 8.20 so với 5.98) dù không thấy hành động. Không có đáp theo thứ tự thì ngang (17.07 so với 17.26; 5.16 so với 5.98).
- Trên **MPP chuẩn, Friend-Q vẫn dẫn** (32.00 so với 31.35 ± 0.34; không đáp theo thứ tự: 28.59). Ở đó hai predator vào cùng một ô được, và (K) vẫn đúng, nên khoảng cách còn lại tôi chưa giải thích được.
- Khi có slip, giá trị của ATFQ v2 không mô hình đạt gần oracle về kế hoạch chung (19.67 so với 20.39) nhưng thực thi phi tập trung mất 2.6 điểm; đáp theo thứ tự lấy lại 1.5.
- Các run này dài 10k episode và không có tối ưu chính xác để so (bộ giải VI của tôi chưa hỗ trợ slip).

### 5.4 Lưới 5×5 (8 seed, 20k episode, tối ưu 25.73)

| run (cấu hình chung) | cuối | % tối ưu | episode tới 80% / 95% |
|---|---|---|---|
| ATFQ | 23.21 ± 0.36 | 90% | 6500 / – |
| ATFQ-F | 25.18 ± 0.27 | 98% | 2000 / 3500 |
| Friend-Q hành động thật | 20.03 ± 0.25 | 78% | – / – |
| TFQ | 6.17 ± 0.87 | 24% | – / – |

Khoảng cách với Friend-Q rộng ra khi không gian trạng thái lớn hơn (15 625 trạng thái). Chưa phương pháp nào hội tụ ở 20k episode.

### 5.5 Về O3 của v1 (rút lại một phần)
- Giữ: không centering, W của ATFQ-F lệch −26.5 ở 5000 episode và return tụt từ 30 xuống 22; có centering thì sai số còn 0.13.
- Rút: "mức giá trị là lý do chung làm mọi phương pháp sập khi dịch reward". Phép thử của người phản biện (khởi tạo đúng mức 33.5 làm TFQ tệ đi: −11.3 so với 11.6) cho thấy với TFQ, khởi tạo thấp còn đóng vai bi quan theo số lần thăm. Tôi chưa đo thiên lệch max nên không khẳng định cơ chế nào.

### 5.6 Các dự đoán của v1
- **P1 sai một nửa:** ATFQ-F đạt 95% trước 2000 episode (đúng), nhưng Friend-Q chỉnh đúng đạt 97% ở 20k (tôi dự đoán dưới 90%).
- **P2 bị bác theo tiêu chí đã đăng ký:** ATFQ tới 80% ở 2000 episode, TFQ mặc định ở 4000 (2×, tôi đăng ký 3×). So với TFQ cùng cấu hình thì 2000 so với 15 500.
- **P3 đúng nửa đầu, sai nửa sau:** bảng lệch làm mất return (đúng); quy ước từ điển không khôi phục (sai). Thay bằng lạc quan theo thứ tự.
- **P4:** matrix game và lottery game: ATFQ ≡ TFQ theo cấu trúc; chưa chạy lại.

## 6. Giới hạn còn lại
- **L1.** (K) vẫn là giả thiết. Khi reward phụ thuộc hành động chứ không phải vị trí, chưa có phương án.
- **L2.** Quan sát đầy đủ. Với quan sát cục bộ, agent không đọc được z.
- **L3.** Hai agent. Thứ tự cho n agent mới chỉ là mô tả.
- **L4.** Dạng bảng. Với xấp xỉ hàm, C_i trở thành một mô hình tiến của chính mình, và phương pháp tiến gần I2Q; khác biệt còn lại là tách z khỏi nhiễu và luật đáp theo thứ tự.
- **L5.** Agent 0 lạc quan về việc agent 1 không trượt. Độ lệch này không được sửa.
- **L6.** Chỉ số agent phải là tri thức chung. Đây là một quy ước, cùng loại với thứ tự agent của Boutilier (1996).

## 7. Tài liệu liên quan
- Afterstate / post-decision state (Sutton & Barto §6.8; Powell): nguồn của phần giá trị.
- Friend-Q (Littman 2001); Distributed Q (Lauer & Riedmiller 2000); OAL và biased adaptive play (Wang & Sandholm 2002): OAL cũng tách "học giá trị tối ưu" khỏi "chọn cân bằng", nhưng cần thấy hành động chung và dùng luật đối xứng trên tập tối ưu ảo.
- JAL / fictitious play (Claus & Boutilier 1998): luật của agent 1 khi κ = 0.
- Quy ước theo thứ tự agent (Boutilier 1996); học kiểu leader–follower / Stackelberg trong MARL (ví dụ bi-level actor-critic, Zhang et al. 2020): cùng ý phá đối xứng bằng thứ tự, nhưng huấn luyện tập trung.
- QSS (Edwards et al. 2020), I2Q (Jiang & Lu 2022): max trên toàn bộ s'.
- KL-UCB (Garivier & Cappé 2011) và tối ưu bền vững theo phân phối: dạng toán của quả cầu KL.
- **Phần tôi cho là mới:** (1) luật hành động bất đối xứng "trước lạc quan, sau đáp trong quả cầu KL" với cập nhật giá trị vẫn là max, cùng B0–B2; (2) kết quả đo rằng luật này gần như đóng hết khoảng cách phối hợp của TFQ (28.63 → 32.61) và lấy lại một nửa khi bảng bị ép lệch; (3) với cùng thông tin, giá trị trên afterstate học nhanh hơn nhãn tác động (AUC 31.61 so với 24.22), và với thông tin ít hơn thì tới 95% nhanh hơn Friend-Q hành động thật 2.8 lần. Mức cuối trên MPP-D 4×4 thì ba phương pháp gần nhau (33.3–34.0 so với 32.6 và 33.3).

## 8. Câu hỏi cho người phản biện
1. B1 có đủ để đóng F1 không, với ba chỗ hở đã nêu?
2. Với kết quả §5.3, giả thiết (K) + mô hình dịch chuyển của chính mình có còn là "toàn bộ phương pháp chỉ đúng trên MPP-D" không?
3. Phần mới ở §7 có đủ cho một bài hội nghị không, hay cần quan sát cục bộ / xấp xỉ hàm trước?
