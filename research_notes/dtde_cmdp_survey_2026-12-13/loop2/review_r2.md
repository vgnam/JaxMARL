# Phản biện vòng 2: ATFQ v2 (`atfq_v2.md`)

*Người phản biện: Claude (vai phản biện đối kháng, vòng 2). Ngày 2026-12-14.*

**Đã đọc:** `review_r1.md`, `atfq_v2.md`, `tabular_mpp.py` (HEAD `96c4af3`), env `modified_predator_prey.py` (`_move_all`), output của `collect.py` (loop2, loop2b, loop2c), các script chẩn đoán.

**Quy ước:**
- "[r2]" là số tôi tự chạy trong vòng này: 4 seed, 8 lần đánh giá × 32 episode, `--out` trong scratchpad. Không sửa file nào trong repo. Sai số pilot 4 seed khoảng ±0.4–0.8.
- "[repo]" là số trong `results.json` của người đề xuất (16 seed).
- Seed 4 của tôi lặp lại khá sát số repo: ATFQ 33.50 so với 33.99, Friend-Q 32.95 so với 33.29 (20k ep, cấu hình chung).

---

## 1. Tóm tắt v2

v2 tách đề xuất thành hai nửa:
- **Nửa giá trị.** Q-learning tối ưu của đội trên post-decision state z, đọc từ (s, s'). Người đề xuất tự nhận phần này không mới về nguyên lý. Thay đổi so với v1:
  - sửa fallback bất đối xứng (F2);
  - mô hình đếm dịch chuyển của chính mình D(s, a, x', d) thay cho "nhớ lần gần nhất", để chịu được slip.
- **Nửa chính sách, được nêu là đóng góp.** "Lạc quan theo thứ tự":
  - agent 0 chọn argmax kiểu Friend;
  - agent 1 giữ niềm tin b(x'|s) về dịch chuyển của agent 0 (đếm có quên, λ = 0.05) và chọn hành động tốt nhất trong quả cầu KL bán kính κ = 1.6 quanh b.
- **Lý thuyết.** B0 (phản ví dụ cho argmax độc lập), B1 (cận chính sách 4e + O(δ·span)), B2.
- **Kết quả:**
  - ATFQ không mô hình đạt 33.99 ± 0.21 trên MPP-D 4×4;
  - đáp theo thứ tự đưa TFQ 28.63 → 32.61, và bảng ép lệch 26.85 → 30.43, nhưng làm bảng giống nhau hơi kém đi (33.99 → 33.29);
  - slip 0.1: ATFQ + đáp theo thứ tự 18.54, Friend-Q 17.26;
  - MPP chuẩn: Friend-Q vẫn dẫn (32.00 so với 31.35);
  - 5×5: ATFQ 23.21, Friend-Q 20.03.

v2 trung thực hơn v1 rõ rệt (rút P2, rút O3, nói Friend-Q đuổi kịp mức cuối). Nhưng phần được nêu là đóng góp mới, đáp theo thứ tự, không có cơ chế được dữ liệu ủng hộ. Ngoài ra một khẳng định trung tâm về MPP chuẩn ((K) vẫn đúng) là sai.

---

## 2. Trạng thái các vấn đề vòng 1

| điểm | trạng thái | lý do (kiểm theo code và số, không theo lời văn) |
|---|---|---|
| **F1** | **giải quyết một phần** | Ở dạng lý tưởng thì đóng: tôi chạy đáp theo thứ tự trên **W\* chính xác** với niềm tin dừng lý tưởng của follower (`exact_ordered.py`, §6). Return 34.22 cho mọi κ ∈ {0 (mode), 0.3, 1.6, 3}, kể cả khi b chứa nhiễu khám phá 5% của leader, so với 26.10 của argmax độc lập. Đây là bằng chứng mạnh hơn những gì v2 báo cáo, và v2 nên đưa vào. Nhưng: (a) B1 có một bước sai và giả thiết ẩn (G1, N1); (b) với bảng *đang học*, luật này không cải thiện trường hợp bảng giống nhau, mà biến thể "đáp đúng nghĩa" (mode) còn tụt 3 điểm (G1); (c) không có phát biểu nào về quá trình học chung (leader đổi chính sách, niềm tin đuổi theo); (d) E3.1 (α giảm không sàn) vẫn chưa chạy. |
| **F2** | **đã giải quyết** | Code: `y = r + g * where(v2 > -inf, v2, W[z])`. `_ok` của kind "after" không còn mở cả 25 cặp. Số mới 33.99 ± 0.21 ([repo]). Tôi không kiểm lại "bằng nhau từng bit" (không chạy), nhưng central = final = 33.99 phù hợp. |
| **M1** | **một phần** | Định vị lại trung thực (§1). Hai ablation toán tử có ích và **bác dự đoán của người phản biện vòng 1**: `mate=mean` 10.06, `beta_w=0.01` 3.34. Lạc quan kiểu Friend về đồng đội có vai trò thật. Vẫn thiếu bộ học afterstate tập trung (một bảng, hành động chung) để xác nhận ATFQ-F ≡ tập trung. |
| **M2** | **một phần** | Có bảng thêm từng yếu tố (§5.1). Lưới {center} × {α} × {step} × {feas} vẫn không đủ. Chọn cấu hình vẫn trên chính các seed đánh giá (`PRNGKey(0)` cho mọi run). Tôi chạy thêm một phần lưới α (§6): cấu hình chung **không** thiên vị ATFQ ở mức cuối, nhưng khoảng cách mức cuối với Friend-Q cũng không có ý nghĩa thống kê (N2). |
| **M3** | **một phần (rút khẳng định, chưa kiểm)** | Rút O3 là đúng. Nhưng E5 (tương quan với N, thiên lệch max) và baseline Double-Q/LCB cho TFQ/Friend-Q có centering vẫn chưa chạy. |
| **M4** | **đã giải quyết** | P2 bị bác, P1 sai đối thủ: đều đã nhận. |
| **M5** | **một phần, và có lỗi mới** | Slip xử lý được nhờ đếm dịch chuyển của mình (−24.49 → 17.07). Nhưng: (a) khẳng định "(K) vẫn đúng trên MPP chuẩn" là **sai** (G2); (b) với slip, Friend-Q chạy dài hơn thì vượt ATFQ (N4); (c) chi phí di chuyển và reward phụ thuộc hành động chưa thử. |
| **M6** | **chưa giải quyết** | Chỉ thêm 5×5 (8 seed, không hội tụ, Friend-Q không chỉnh α, không có đáp theo thứ tự). Chưa có n > 2, quan sát cục bộ, xấp xỉ hàm. |
| nhỏ 3, 4, 8, 9 | đã giải quyết | Sửa chữ, nhận giới hạn, bỏ mốc 4 seed, ATFQ-F thành oracle. |
| nhỏ 1, 2 | chưa xử lý | O2 vẫn được trình bày như quan sát; chưa báo cáo σ/mean theo kích thước lưới (5×5 có sẵn nhưng không báo). |
| nhỏ 5 | một phần | Bảng TFQ lệch được dùng làm động lực cho §5.2, nhưng danh sách giả thiết của A3 chưa viết ra. |
| nhỏ 6 | đã giải quyết | `drop` chỉ bỏ cập nhật W đã được ghi rõ. |
| nhỏ 7 | một phần | "commit `4c76485` trở về sau" không cố định commit cho từng bảng. `collect.py` trộn run trước và sau khi sửa fallback, được đánh nhãn bằng tay. |
| E1 | một phần | Có `mate=mean`, `beta_w`, hysteretic β = 0, TFQ-F. Thiếu: lưới α đầy đủ, tập trung, Double-Q/LCB, QSS/I2Q dạng bảng, seed riêng để chọn cấu hình. |
| E2 | một phần | Có slip 0.1/0.2 và MPP chuẩn. Thiếu: tối ưu chính xác dưới slip (VI có slip rất dễ viết), chi phí di chuyển, tỉ lệ z chỉ xuất hiện nhờ nhiễu. |
| E3 | một phần | Có `drop`; thử quy ước từ điển quá ngắn (4 seed, 3000 ep). Chưa có α giảm dần không sàn, quan sát cục bộ. |
| E4 | đã làm | |
| E5 | chưa làm | |
| E6 | một phần | 5×5, 8 seed. |

---

## 3. Lỗi nghiêm trọng mới

### G1. Đóng góp được nêu ("lạc quan theo thứ tự") không có cơ chế được dữ liệu ủng hộ: biến thể đáp đúng nghĩa làm hại, và lợi ích đổi dấu theo môi trường.

**Bằng chứng.** Bảng giống nhau (ATFQ-F, cấu hình chung, 5000 ep, 4 seed [r2]):

| luật của agent 1 | return | kế hoạch chung |
|---|---|---|
| Friend (không đáp) | 33.42 ± 0.46 | 33.42 |
| đáp mode (κ = 0, đúng tinh thần B1) | **30.30 ± 0.76** | 33.70 |
| KL κ = 0.3 | 32.95 ± 0.53 | 34.26 |
| KL κ = 1.6 | 34.20 ± 0.41 | 34.46 |
| KL κ = 3.0 | 33.24 ± 0.31 | 33.17 |
| KL κ = 1.6, leader η₀ = 0.05 | 31.18 ± 0.02 | 33.91 |

Ở 20k ep, 16 seed [repo]: Friend 33.70, KL κ = 1.6 33.22.

**Hệ quả:**
- Lý thuyết B1 nói agent 1 nên *đáp* hiệu quả dự đoán của leader. Luật đáp thuần (mode) lại mất 3.1 điểm ngay khi hai bảng giống hệt nhau. Phần còn hoạt động được là phần lạc quan còn sót lại trong quả cầu KL, không phải phần đáp.
- **Nguyên nhân tôi đo được [r2, `stale.py`]:** cuối huấn luyện (follow = mode, 5000 ep), mode của niềm tin b của agent 1 **sai** so với dịch chuyển greedy hiện tại của leader ở **16–17%** số trạng thái (8–12% khi trọng số theo số lần thăm), ở cả 4 seed.
  - Lý do: b chỉ cập nhật khi thăm s, còn chính sách greedy của leader đổi theo W (α có sàn 0.02, nên W không bao giờ dừng). Niềm tin vì vậy cũ.
  - Với W\* chính xác và b dừng lý tưởng thì mọi κ đều cho 34.22 (§6). Toàn bộ khoảng cách nằm ở *động học học chung*, đúng phần mà B1 không phủ.
- Lợi ích phụ thuộc môi trường và đổi dấu:
  - Friend-Q (hành động thật) + đáp theo thứ tự trên MPP chuẩn [r2, 10k ep]: 32.51 → **31.57**, tức là *hại*.
  - Bảng ép lệch (`drop=0.5`) [r2, 5000 ep]: Friend 24.19, KL κ = 1.6 29.72, **mode 31.40**. Ở đây đáp thuần lại tốt nhất, ngược với trường hợp bảng giống nhau.
  - Vì vậy không có một κ nào tốt cho mọi trường hợp. κ = 1.6 được chọn trên chính các seed đánh giá.
- Về đọc kết quả:
  - Lời đọc "giúp khi bảng lệch, chỉ khi đó" là trung thực về dấu. Nhưng nó không giải thích *vì sao* bảng giống nhau bị hại, và bỏ qua rằng phương pháp được đề xuất (ATFQ) có bảng giống nhau theo cấu trúc dưới quan sát đầy đủ và kinematics tất định. Trên benchmark chính, nửa chính sách chỉ có thể hại nửa giá trị.
  - Hai nửa không ghép được thành một phương pháp: cấu hình tốt nhất trên MPP-D là ATFQ *không* đáp; trên slip và MPP chuẩn là ATFQ *có* đáp. Chọn theo môi trường trên seed đánh giá không phải một phương pháp.

### G2. Khẳng định "(K) vẫn đúng trên MPP chuẩn" (§5.3) là sai. Khoảng cách với Friend-Q mà v2 "chưa giải thích được" chính là thiên lệch do vi phạm (K).

**Bằng chứng [r2, `k_std.py`, 20 000 mẫu].** Cấu hình: predator 0 ở (1,1), predator 1 đứng yên ở (3,3), con mồi ở (1,2). Xét afterstate z = "cả hai predator không đổi chỗ, con mồi ở ô cũ".
- Đến z bằng a₀ = STAY: con mồi ở bước sau phân bố {ô 2: 0.20, 6: 0.40, 7: 0.20, 10: 0.20}, reward trung bình −0.40.
- Đến **cùng z** bằng a₀ = RIGHT (lao vào ô con mồi, bị chặn vì con mồi không đi được): con mồi chắc chắn ở ô 6, reward −1.00.

K(r, s' | z) phụ thuộc a. Lý do: trong `_move_all` của MPP chuẩn, predator lao vào ô con mồi chỉ đi được khi con mồi đi trước. Nên "bị chặn" mang thông tin về nước đi ngẫu nhiên của con mồi.

**Hệ quả:**
- W(z) học được là trung bình theo chính sách hành vi, không phải W\*. Đây đúng là lỗi "lạc quan/thiên lệch trên nhiễu môi trường" mà M5 cảnh báo.
- Nó giải thích Friend-Q 32.00 > ATFQ 28.59 [repo] (tôi: 32.51 > 29.52 [r2]), và việc kế hoạch chung của ATFQ (30.31) cũng thấp hơn Friend-Q. Lỗi nằm ở giá trị, không ở phối hợp.
- Mức tăng 28.59 → 31.35 của đáp theo thứ tự trên MPP chuẩn có thể là do follower dùng kỳ vọng theo tác động *quan sát được* (gồm cả việc bị chặn), một sự sửa một phần cho thiên lệch, chứ không phải bằng chứng cho phối hợp. Trên MPP chuẩn, return phi tập trung (31.35) còn **vượt** kế hoạch chung của chính nó (30.69) [repo]: luật này không làm cái mà §3.3 nói.
- Câu "hai predator vào cùng một ô được" ở MPP chuẩn cũng sai với code. `_move_all` chặn mọi bước vào ô của một thực thể đã được xử lý, và predator 0 luôn được xử lý trước.

---

## 4. Điểm yếu lớn mới

### N1. Mệnh đề B1 sai ở bước δ → 0 và có bốn giả thiết ẩn.
- **Bước δ sai.** Với b đếm có quên (tổng bão hoà 1/λ = 20) cộng làm mịn 0.2, khối lượng mà quả cầu KL κ = 1.6 dồn được lên phương án thay thế tốt nhất là **0.49** ngay cả khi leader tất định hoàn toàn (ε′ = 0). Nó là 0.59 khi leader có 5% nhiễu, và 0.76 với κ = 3 [r2, `kl_check.py`, gọi đúng `_kl_optimistic`]. Điều kiện κ < log(1/ε′) của B1 được thoả (ε′ sau làm mịn ≈ 0.038, log(1/ε′) = 3.3), nhưng δ không nhỏ.
  - Ngay cả khi bỏ làm mịn, δ ≈ κ / log(1/ε′) chỉ giảm theo log.
  - Phản ví dụ cụ thể (κ = 1.6, b một đỉnh): hành động a₁ với U = 10 ở mọi x′, hành động a₂ với U(a₂, x₀) = 9, U(a₂, x_alt) = 12. Follower chọn a₂ (10.47 > 10) trong khi leader làm x₀, nên mất 1.
  - Cận đúng phải có dạng 4e + (t/(1−t))·(2e + η₀), với t là khối lượng bị nghiêng. Cận này nổ khi κ lớn.
- **Giả thiết ẩn:**
  1. *Dịch chuyển của leader chỉ do a₀ quyết định.* Sai khi leader lao vào ô của follower: chuỗi trong `_move_all` làm leader đi hay đứng tuỳ a₁. b khi đó là phân phối biên trộn theo hành động của chính follower (gây nhiễu nhân quả).
  2. *b = chính sách hiện tại của leader* (dừng). Đo được là sai ở ~17% trạng thái (G1).
  3. *Argmax của leader duy nhất và ổn định.* Chỗ hở (i) mà B1 tự nêu đề xuất η₀ > 0, nhưng η₀ = 0.05 cho 31.18 so với 34.20 [r2]: tệ hơn.
  4. *Hỗ trợ khả thi.* Trong code, `logw = log(b+0.2) + where(ok, 0, −inf)` theo từng a. Nếu cặp (a, x₀) chưa qua cổng (chưa thấy, hoặc bất khả thi về kinematics), x₀ bị loại khỏi hỗ trợ. Các x′ còn lại gần đều nhau nên cost_top ≤ log 4 < 1.6, và giá trị của a thành **max Friend đầy đủ**. Follower vì vậy lạc quan đúng ở những hành động không tương thích với dự đoán về leader, hoặc ít được khám phá. Đây là thiên lệch có hệ thống của cài đặt, không có trong §3.3. Tôi chưa đo tần suất (không chạy).

### N2. So sánh với Friend-Q: lợi thế mức cuối không có ý nghĩa thống kê; lợi thế thật là tốc độ (AUC). Chọn siêu tham số trên seed đánh giá.
Lưới α có centering, step = initfree, 20k ep, 4 seed [r2]:

| α | Friend-Q (hành động thật) | ATFQ | chênh mức cuối | AUC FQ / ATFQ |
|---|---|---|---|---|
| 0.1 | 30.63 ± 0.61 | 31.72 ± 0.36 | 1.09 | 27.74 / 31.65 |
| 0.02 | 32.95 ± 0.43 | 33.50 ± 0.35 | 0.55 | 29.83 / 33.35 |
| 0.005 | **33.73 ± 0.52** | **34.16 ± 0.74** | 0.43 | 29.84 / 33.84 |
| Friend-Q mặc định α = 0.1, const, có centering | 30.05 ± 0.38 | – | – | 26.85 |

- Cấu hình chung α = 0.02 **không** thiên vị ATFQ một cách đáng kể. Cả hai phương pháp đều tốt hơn ở α = 0.005, và Friend-Q với α = 0.005 đạt 98.6% tối ưu.
- Khoảng cách mức cuối (0.4–1.1) nằm trong 1–2 SE. Khoảng cách AUC (3.5–4.0) ổn định. Câu đúng là: "cùng mức cuối, ATFQ học nhanh hơn khoảng 2–3 lần và không cần hành động đồng đội".
- κ = 1.6, λ = 0.05, làm mịn 0.2, η = 1 đều được chọn trên `PRNGKey(0)`, đúng các seed báo cáo. Độ nhạy theo κ không đơn điệu (G1).

### N3. Slip: so sánh "ATFQ + đáp > Friend-Q" không cùng điều kiện, và dừng ở 10k ep trước khi Friend-Q hội tụ.
- **Cùng điều kiện [r2, slip 0.1, 10k ep]:** Friend-Q 17.73 ± 0.39; Friend-Q + đáp (κ = 1.6) 17.98 ± 0.20; ATFQ + đáp 18.25 ± 0.43. Khi cả hai cùng có đáp theo thứ tự, khoảng cách còn 0.27, trong nhiễu.
- **Chạy dài hơn [r2, slip 0.1, 30k ep]:** **Friend-Q 20.38 ± 0.51** so với ATFQ 17.71 ± 0.57. Friend-Q ở 30k vượt mọi số ATFQ ở 10k, kể cả oracle ATFQ-F (20.39) và ATFQ + đáp (18.54).
- Điều này khớp với L5: max trên x′ lạc quan về việc đồng đội không trượt, nên giá trị ATFQ thiên lệch tiệm cận, còn Friend-Q với hành động thật thì nhất quán.
- Kết luận đúng cho §5.3: dưới slip, ATFQ nhanh hơn nhưng hội tụ về mức thấp hơn. "Hơn Friend-Q" chỉ đúng ở ngân sách 10k.
- Không có tối ưu chính xác cho slip, dù VI có slip chỉ cần thêm một tầng kỳ vọng vào `World.optimum`.

### N4. Độ mới của đáp theo thứ tự.
Các thành phần đều đã có:
- thứ tự agent làm quy ước (Boutilier 1996, quy ước từ điển: agent đứng trước chọn, agent sau tuân theo);
- follower đáp theo tần suất quan sát (JAL / fictitious play, Claus & Boutilier 1998);
- leader–follower bất đối xứng trong Q-learning (Könönen 2004, asymmetric/Stackelberg multiagent RL, ~; cần thấy hành động);
- luật cập nhật chính sách để phối hợp của Distributed Q (Lauer & Riedmiller 2000);
- OAL (Wang & Sandholm 2002);
- quả cầu KL lạc quan: chính là họ `cred` / `kappa` đã có trong code TFQ v4, nay chỉ áp cho một agent.

Phần mới thật chỉ là "follower dùng *tác động* quan sát được (từ s′) thay cho hành động", trong DTDE. Đó là thay đổi nhỏ. Và như G1 cho thấy, nó chưa được chứng minh là có ích một cách nhất quán.

Về tính hợp lệ DTDE: chỉ số agent là tri thức chung lúc thiết kế, và chính sách theo agent là chuẩn trong Dec-POMDP, nên tôi coi là **hợp lệ**. Không có giao tiếp, không thấy hành động (`x = disp[::-1]` đọc từ s′, không có respawn predator).

Nhưng có một trùng hợp cần báo:
- Thứ tự leader (agent 0) **trùng** thứ tự xử lý của `_move_all`: predator 0 luôn thắng khi tranh ô. Đổi vai thì leader bị follower chặn nhiều hơn.
- Phép thử đổi vai [r2, bản sao trong scratchpad, chỉ đổi `i == 0` → `i == 1`, `drop=0.5`, 5000 ep]: 29.09 ± 0.82 (agent 1 dẫn) so với 29.72 ± 0.59 (agent 0 dẫn). Không thấy khác biệt đáng kể. Tốt cho đề xuất, nhưng nên báo cáo.

### N5. Thống kê và quy mô.
- "Cuối" là một lần đánh giá 32 episode mỗi seed. Các khác biệt 0.68 ± 0.36 và 0.70 ± 0.30 được diễn giải như kết quả.
- Mọi run dùng cùng seed nên so sánh cặp được, nhưng báo cáo SE không ghép cặp.
- 5×5: 8 seed, không phương pháp nào hội tụ. Friend-Q không được chỉnh α (ở 4×4, α = 0.005 cho Friend-Q thêm 0.8). Không có đáp theo thứ tự.
- M3/E5 vẫn trống: không có Double-Q/LCB.

### N6. Chi phí tính toán của đáp theo thứ tự không được báo.
- `follow=kl` chậm khoảng 7–10× (2214–2530 s so với 240–350 s cho cùng run [repo]), vì mỗi bước giải 5 bài toán chia đôi 24 vòng cho *cả hai* agent (`jnp.where(i == 0, lead, ans)` tính cả hai nhánh).
- Với xấp xỉ hàm hoặc n agent, phần này phải được tính đến.

---

## 5. Điểm nhỏ
1. §3.3 không nêu làm mịn 0.2 và bão hoà 1/λ, trong khi chúng quyết định δ (N1).
2. Cột "kế hoạch chung" của kind "after" thực thi *chỉ số dịch chuyển* của đồng đội như *hành động*. Trên MPP chuẩn và slip hai thứ khác nhau, nên cột này không còn là cận trên (31.35 > 30.69). Cần ghi chú hoặc bỏ.
3. `after_table`: với cặp chưa thấy, `p = where(cnt == tot, 1, …)` cho p = 1 trên **mọi** d (tổng 5 giá trị). Vô hại chỉ vì bị `ok` che. Nên viết lại cho an toàn.
4. Thử quy ước từ điển (4 seed, 3000 ep, 23.0 so với 23.7) quá ngắn để bác. Hoặc chạy đủ, hoặc bỏ câu "không cứu được".
5. B2 so "sai số bảng 0.13" với "khe < 0.05 ở 21% trạng thái". Nhưng với ATFQ quan sát đầy đủ, hai bảng giống hệt nhau (sai lệch giữa hai bảng = 0), nên lập luận B2 không áp dụng cho chính phương pháp đề xuất. Nó chỉ áp dụng cho các trường hợp `drop` / TFQ.
6. §7 (3) "tới 95% nhanh hơn Friend-Q 2.8 lần" phụ thuộc α. Với α = 0.005, Friend-Q AUC 29.84 so với ATFQ 33.84 [r2], nên lợi thế vẫn có. Nên báo theo α tốt nhất của mỗi bên.
7. Dịch chuyển x của agent 1 dùng trong b là dịch chuyển *trước* respawn. Đúng, vì chỉ con mồi respawn, nhưng nên viết ra như một giả thiết của DTDE.

---

## 6. Kiểm tra tôi đã chạy

Mọi lệnh chạy từ gốc repo. Output nằm ở `/tmp/claude-0/s/377298497010/scratchpad/rev2_out/`; script ở `/tmp/claude-0/s/377298497010/scratchpad/`. Tiền tố chung: `T = python baselines/QLearning/tabular/tabular_mpp.py --map_size 4 --penalty 1.0 --seeds 4 --evals 8 --test 32`.

**(a) Quả cầu KL, không học** (`kl_check.py`, gọi `_kl_optimistic` của code). b bão hoà tổng 20, làm mịn 0.2. Khối lượng trên phương án thay thế tốt nhất:

| | κ = 0.3 | κ = 0.69 | κ = 1.6 | κ = 3 |
|---|---|---|---|---|
| leader tất định | 0.16 | 0.27 | **0.49** | 0.76 |
| nhiễu 5% | 0.21 | 0.34 | 0.59 | 0.88 |
| nhiễu 20% | 0.31 | 0.47 | 0.75 | 1.00 |

Phản ví dụ: v(a₁) = 10.00, v(a₂) = 10.47 ở κ = 1.6; v(a₂) = 9.82 ở κ = 0.69.

**(b) (K) trên MPP chuẩn** (`k_std.py`). Số liệu ở G2.

**(c) Đáp theo thứ tự trên W\* chính xác** (`exact_ordered.py`, dùng lại `exact_after.py`). Niềm tin = 20 × one-hot dịch chuyển thật của leader dưới cặp greedy (lặp điểm bất động), có hoặc không 4% nhiễu:
- Friend: 26.10;
- mode, κ = 0.3, 1.6, 3 (có/không nhiễu): **34.22** cả.

**(d) Bảng giống nhau, ATFQ-F, 5000 ep:** `$T --episodes 5000 --algos atfq_F --hp "center=1.0,alpha=0.02[,follow=…]"`. Kết quả:
- none 33.42 ± 0.46;
- mode 30.30 ± 0.76;
- κ = 0.3: 32.95 ± 0.53;
- κ = 1.6: 34.20 ± 0.41;
- κ = 3: 33.24 ± 0.31;
- κ = 1.6, η = 0.05: 31.18 ± 0.02.

**(e) Niềm tin cũ** (`stale.py 5000 mode`): mode của b ≠ dịch chuyển greedy hiện tại của leader ở 0.172 / 0.167 / 0.171 / 0.163 số trạng thái (trọng số theo thăm: 0.095 / 0.097 / 0.121 / 0.084). Final 30.30, kế hoạch chung 33.70.

**(f) Lưới α, 20k ep:** `$T --episodes 20000 --algos friendq,atfq --hp "center=1.0,alpha=A,step=initfree"`. Số ở N2. Thêm `friendq --hp center=1.0` (α = 0.1, const) 30.05 ± 0.38.

**(g) MPP chuẩn, 10k ep** (`--dynamics std`):
- Friend-Q 32.51 ± 0.57;
- ATFQ 29.52 ± 0.82 (kế hoạch chung 30.95);
- Friend-Q + đáp κ = 1.6: 31.57 ± 0.84;
- ATFQ + đáp: 32.15 ± 0.72.

**(h) Slip 0.1, 10k ep:** Friend-Q 17.73 ± 0.39; Friend-Q + đáp 17.98 ± 0.20; ATFQ + đáp 18.25 ± 0.43 (kế hoạch chung 19.80).

**(i) Slip 0.1, 30k ep:** Friend-Q **20.38 ± 0.51**; ATFQ 17.71 ± 0.57 (kế hoạch chung 19.95).

**(j) MPP-D, Friend-Q + đáp, 10k ep:** 32.89 ± 0.54. Không có Friend-Q 10k cùng lịch ε để so, nên **không kết luận**.

**(k) `drop=0.5`, ATFQ-F, 5000 ep:**
- none 24.19 ± 0.88;
- KL κ = 1.6: 29.72 ± 0.59;
- mode 31.40 ± 0.43;
- KL κ = 1.6 với leader = agent 1 (bản sao `tabular_mpp_swap.py`): 29.09 ± 0.82.

**Không chạy:** bộ học afterstate tập trung; Double-Q/LCB; α giảm không sàn; VI có slip; tần suất fallback hỗ trợ ở N1(4); kiểm lại "bằng nhau từng bit" sau khi sửa F2; mọi thứ ở 5×5.

---

## 7. Điều sẽ nâng điểm (theo giá trị)
1. **Một phương pháp, mọi môi trường, seed riêng.** Cố định một cấu hình (κ, λ, α, η) chọn trên seed riêng. Báo cáo {ATFQ, ATFQ + đáp, Friend-Q, Friend-Q + đáp, TFQ + đáp} trên MPP-D, MPP chuẩn, slip 0.1/0.2 và 5×5, mỗi phương pháp với α tốt nhất của nó, chạy tới hội tụ (≥ 50k ep với slip), kèm tối ưu chính xác (VI có slip). Nếu đáp theo thứ tự không cho lợi nhất quán thì rút nó khỏi phần đóng góp.
2. **Sửa cơ chế niềm tin** rồi đo lại G1. Ví dụ: niềm tin có điều kiện theo hành động của chính mình b(x′ | s, a₁) (sửa N1(1)); hoặc follower dự đoán leader bằng *chính bảng của mình* (argmax của agent 0 tính từ W₁, có sẵn vì bảng giống nhau hoặc gần nhau) thay cho tần suất. Biến thể sau không cần niềm tin, không bị cũ, và với W giống nhau thì trùng kế hoạch chung.
3. **Viết lại B1** với khối lượng nghiêng t thay cho δ → 0, nêu đủ bốn giả thiết, và thêm một mệnh đề về quá trình học chung (ví dụ: nếu chính sách của leader dừng sau thời điểm T thì b hội tụ, và cận B1 áp dụng).
4. **Sửa §5.3:** (K) sai trên MPP chuẩn; mô tả thiên lệch; tách "nhanh hơn" khỏi "tốt hơn" dưới slip (Friend-Q 30k thắng).
5. Bộ học afterstate tập trung; TFQ/Friend-Q + Double-Q/LCB (E5); α giảm không sàn (E3.1).
6. Quan sát cục bộ hoặc n = 3. Đây là nơi duy nhất đáp theo thứ tự có thể là cần thiết thật, vì bảng không còn giống nhau theo cấu trúc.

## 8. Thí nghiệm gây hại nhất
**Mục 7.1 thu gọn:** cùng cấu hình chọn trên seed riêng, so ATFQ + đáp với Friend-Q + đáp (hành động thật) trên MPP chuẩn và slip 0.1 chạy tới hội tụ (50k ep).

Pilot của tôi đã chỉ hướng:
- slip 0.1, 30k: Friend-Q 20.38 so với ATFQ 17.71;
- MPP chuẩn, 10k: Friend-Q 32.51 so với ATFQ + đáp 32.15;
- MPP-D: chênh mức cuối trong nhiễu ở mọi α.

Nếu Friend-Q bằng hoặc vượt ở mức cuối trên mọi môi trường không phải MPP-D, đóng góp còn lại chỉ là "afterstate học nhanh hơn trên benchmark tất định do nhóm tự sửa". Đó là kết quả sách giáo khoa (Sutton & Barto §6.8).

## 9. Điểm
**4/10, reject.**

v2 sửa F2, trung thực hơn, và có ablation toán tử thuyết phục. Ở dạng lý tưởng (W\* chính xác), đáp theo thứ tự giải được F1. Nhưng đóng góp được nêu không cho lợi nhất quán khi học (đáp thuần −3.1 trên bảng giống nhau, hại Friend-Q trên MPP chuẩn). B1 có bước sai. (K) sai trên MPP chuẩn. Lợi thế trước Friend-Q chỉ còn là tốc độ trên MPP-D tất định.
