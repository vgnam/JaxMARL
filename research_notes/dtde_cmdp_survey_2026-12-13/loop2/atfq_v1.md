# ATFQ v1: Friend-Q trên afterstate

*Vòng 1 của vòng lặp đề xuất – phản biện thứ hai. Người đề xuất: Claude. Mục tiêu: một phương pháp hơn Friend-Q **về mặt phương pháp**, không chỉ về điều kiện quan sát.*

**Ràng buộc của người dùng (không đổi):** DTDE, mỗi agent chỉ dùng thông tin cục bộ của mình; ε-greedy chuẩn như IQL; không sửa RAC.

**Quy ước:** "đã đo" là số từ `baselines/QLearning/tabular/tabular_mpp.py` trên MPP-D 4×4, P = 1, H = 100, tối ưu của đội 34.22 (value iteration). "Kiểm chính xác" là tính bằng mô hình, không lấy mẫu (script trong scratchpad, sẽ chuyển vào repo). "Dự đoán" là chưa chạy. Trích dẫn tài liệu đều từ trí nhớ, chưa đối chiếu bản gốc.

---

## 1. Xuất phát điểm: TFQ v4 không hơn Friend-Q

**O1 (đã đo, 16 seed, 20k episode, γ = 0.99, α = 0.1).**

| | return greedy cuối | kế hoạch chung của agent 0 (`central`) |
|---|---|---|
| Friend-Q, hành động thật | 28.72 ± 0.36 | – |
| Friend-Q, hành động suy ra từ Δvị trí | 28.17 ± 0.23 | – |
| TFQ (count gate) | 28.76 ± 0.25 | 28.76 |
| hysteretic β = 0.01 | 25.33 ± 0.44 | – |
| IQL | 7.47 | – |

"Hành động suy ra, bước bị chặn coi là đứng yên" chính là tác động x'. Hai phương pháp học cùng một bảng Q(s, a_i, x'). TFQ chỉ thêm count gate, và gate không tạo khác biệt.

**Hai giả thuyết của tôi đã bị bác** (ghi lại để người phản biện không phải kiểm lại):
- "Dịch reward −1 làm sập riêng họ Friend": sai. IQL (−26.15) và hysteretic (−22.79) cũng sập. Nguyên nhân thật nằm ở O3.
- "Khoảng cách tới tối ưu là do phối hợp lệch": sai với bảng đã học. `central` = phi tập trung.

**O2 (kiểm chính xác). Giá trị chỉ phụ thuộc cấu hình kế tiếp.** Gọi z = (ô kế tiếp của hai predator, ô cũ của con mồi). Trên MPP-D, Q*(s, a_0, a_1) của mọi bộ ba dẫn tới cùng z bằng nhau đúng tuyệt đối (độ lệch lớn nhất 0.0). Có 3360 afterstate tới được, so với 45 040 cặp (s, z) phân biệt và 84 000 bộ ba (s, a_0, a_1). Bảng Q(s, a_i, x') lưu cùng một con số trung bình 13.4 lần và học từng bản sao riêng rẽ.

**O3 (đã đo + kiểm chính xác). Mức giá trị che mất tín hiệu.** Với γ = 0.99, W* có trung bình 33.55 nhưng độ lệch chuẩn giữa các afterstate chỉ 0.41. Bảng khởi tạo 0 phải leo lên mức 33.55 trước; hằng số thời gian là 1/(α(1 − γ)) = 1000 lần thăm mỗi ô. Trong lúc leo, ô được thăm nhiều có giá trị cao hơn ô ít thăm vài đơn vị, lớn hơn nhiều so với chênh lệch thật 0.4. Greedy khi đó chọn theo số lần thăm. Đây cũng là lý do thí nghiệm dịch reward làm sập mọi phương pháp.

**O4 (kiểm chính xác). Hoà giữa các afterstate tối ưu là thật.** 544 / 3360 trạng thái có hơn một afterstate tối ưu (hoà đúng tuyệt đối, do đối xứng). Nếu mỗi agent tự lấy argmax trên W* chính xác, hành động chung rơi vào afterstate không tối ưu ở 196 trạng thái và return còn 26.10 thay vì 34.22. Với quy ước "chọn afterstate có chỉ số nhỏ nhất trong các afterstate tối ưu", hành động chung tới đúng z* ở 3360 / 3360 trạng thái.

## 2. Chẩn đoán

Trong toán tử kiểu Friend, nhãn (a_i, x') chỉ có một vai trò: cho biết cấu hình nào xảy ra tiếp theo. Sau khi biết cấu hình đó, nhãn không còn mang thông tin gì về reward hay tương lai (O2). Friend-Q và TFQ v4 đều gắn giá trị vào nhãn nên phải học lại cùng một con số ở mọi trạng thái xuất phát.

Điều TFQ v4 nói đúng là *lạc quan chỉ nên đặt trên phần đồng đội điều khiển, kỳ vọng trên phần môi trường quyết định*. Dạng gọn nhất của ý đó là tách một bước thành hai nửa:
- nửa đầu do các agent quyết định và là tất định: s → z;
- nửa sau do môi trường quyết định và ngẫu nhiên: z → (r, s').

Max đặt ở nửa đầu, kỳ vọng đặt ở nửa sau. Giá trị cần học là giá trị của điểm nối z.

## 3. Phương pháp ATFQ (mỗi agent, chỉ thông tin cục bộ)

**Giả thiết (A), afterstate đủ.** Tồn tại ánh xạ tất định z = h(s, a_i, x') sao cho P(r, s' | s, a) = K(r, s' | z). Agent đọc được z từ (s_t, s_{t+1}): vị trí mới của mình, vị trí mới của đồng đội, phần còn lại của s_t. (A) mạnh hơn (F1)–(F2) của v4 ở chỗ đòi reward và chuyển trạng thái không phụ thuộc s ngoài z.

**Bảng.** Mỗi agent i giữ W_i(z). Không có chiều hành động, không có chiều nhãn.

**Cập nhật** sau khi quan sát (s, a_i, r, s') và đọc z:

  W_i(z) ← W_i(z) + α_N [ (r − r̄_i) + γ max_{z' ∈ Z_i(s')} W_i(z') − W_i(z) ]

- Z_i(s') là tập afterstate mà agent i tin là tới được từ s' (xem "tập khả thi").
- α_N = max(1/N(z), α): mẫu đầu ghi đè khởi tạo. Target không chứa chính sách đồng đội nên là đích dừng; bước nhỏ dần là hợp lệ.
- r̄_i là ước lượng tốc độ reward của riêng agent i, cập nhật r̄_i ← r̄_i + η α δ (reward centering dạng value-based, Naik et al. 2024). Nó bỏ số hạng chung r̄/(1 − γ) khỏi mọi giá trị và không đổi chính sách greedy. Đây là thành phần **không đặc thù cho ATFQ**; mọi baseline cũng được bật để so công bằng.

**Hành động.** a_i = argmax_a max_{x'} W_i(h(s, a, x')) trên các cặp (a, x') khả thi; ε-greedy chuẩn.

**Tập khả thi, hai biến thể.**
- *ATFQ (không mô hình).* Cặp (a, x') được dùng ở s khi đã thấy ít nhất một lần ở s; agent nhớ dịch chuyển của chính mình trong lần đó. Đây là count gate của v4. Chỉ cần **một** lần thăm mỗi cặp để mở cổng; giá trị thì học theo afterstate.
- *ATFQ-F (biết kinematics của predator).* Tập khả thi và dịch chuyển của chính mình lấy từ luật di chuyển. Không dùng mô hình của con mồi, reward hay capture.

**Số lượng cần học** (MPP-D 4×4): Friend-Q/TFQ có 102 400 ô mỗi agent, trong đó 45 040 ô khả thi phân biệt; ATFQ có 3360 giá trị, cộng một bit cổng cho mỗi cặp ở biến thể không mô hình.

**Trường hợp suy biến.** Trong game một bước (matrix game, lottery game), z chính là cặp (a_i, x') nên ATFQ ≡ TFQ. Các kết quả 100% trên chín game ở `experiments/tabular_matrix` giữ nguyên.

## 4. Lý thuyết (phác thảo)

**Mệnh đề A1 (gộp giá trị).** Dưới (A) và (F2), Q^TF(s, a_i, x') = W*(h(s, a_i, x')), với W* là điểm bất động duy nhất của

  (𝒯W)(z) = E_K[ r + γ max_{z' ∈ Z(s')} W(z') ],  Z(s) = {h(s, a_i, x') : x' ∈ F(s, a_i)}

và max_{z ∈ Z(s)} W*(z) = V*_team(s). *Lý do:* đây là MDP của đội viết ở dạng afterstate; Z(s) đúng bằng tập afterstate mà các hành động chung tạo ra. Kiểm chính xác trên MPP-D: độ lệch 0.0.

**Mệnh đề A2 (hội tụ với yêu cầu thăm yếu hơn).** Dạng bảng, bước Robbins–Monro, Z_i đúng. Nếu mọi afterstate tới được được thăm vô hạn lần thì W_i → W* với xác suất 1. Định lý 4 của v4 đòi mọi bộ (s, a_i, x') khả thi được thăm vô hạn lần. Với count gate, mỗi cặp chỉ cần được thăm **một** lần. *Lý do:* Q-learning trên MDP afterstate (Watkins & Dayan 1992; Tsitsiklis 1994); kernel K không phụ thuộc chính sách của ai.

**Mệnh đề A3 (bảng trùng nhau).** Với quan sát đầy đủ, cùng khởi tạo và Z_0 = Z_1, hai agent có W_0 = W_1 ở mọi thời điểm. Hệ quả: nhiễu ước lượng phá hoà giống nhau ở cả hai agent, nên không có phối hợp lệch (đã đo: `central` = phi tập trung, hai bảng bằng nhau từng bit). Đây là tính chất của setting, không phải của phương pháp; xem giới hạn L3.

**Nhận xét A4 (môi trường ngẫu nhiên).** Kỳ vọng trên K được lấy bằng trung bình mẫu tại z; max chỉ chạy trên Z(s'). So với Q(s, s') của QSS/I2Q, vốn lấy max trên toàn bộ s' và cần môi trường tất định, ATFQ tách s' thành phần điều khiển được (z') và phần nhiễu.

## 5. Bằng chứng hiện có (pilot, 4 seed, 5000 episode; bản đủ 16 seed × 20k đang chạy)

| cấu hình | return greedy tại 1000 episode | tại 5000 episode |
|---|---|---|
| TFQ, γ = 0.99, α = 0.1 (như O1) | 3.9 | 28.4 |
| TFQ, γ = 0.99, centering η = 0.1 | −1.1 | 16.3 |
| TFQ, γ = 0.9 | 6.1 | 20.4 |
| ATFQ-F, γ = 0.99, α = 0.1, không centering | 24.5 | 19.1 |
| ATFQ-F, γ = 0.9, α = 0.1 | 33.1 | 30.7 |
| ATFQ-F, γ = 0.99, centering η = 1, α = 0.1 | 33.7 | 31.6 |
| ATFQ-F, γ = 0.99, centering η = 1, α = 0.02 | 34.5 | 33.4 |
| ATFQ-F, γ = 0.99, centering η = 1, α = 0.005 | 34.6 | 33.6 |

- Sai số đánh giá mỗi ô khoảng ±0.5 (4 seed × 32 episode test), nên 34.5 và 34.22 không phân biệt được.
- ATFQ-F không centering ở 20k episode, 16 seed: 22.42 ± 0.26; ATFQ không mô hình: 21.33 ± 0.66; cả hai **kém** TFQ (28.76). Nguyên nhân là O3: bias của W là −26.5 ở 5000 episode. Sau centering, sai số còn 0.13–0.15 (đã trừ hằng số) và regret một bước 0.009–0.035.
- TFQ không centering được lợi từ chính hiện tượng O3 (ô đã thử trông tốt hơn ô chưa thử). Khi bỏ hiện tượng này bằng centering hoặc γ = 0.9, TFQ chậm hơn hẳn. Tôi chưa hiểu hết cơ chế này.

## 6. Dự đoán đăng ký trước và điều kiện bác bỏ

Giao thức: 16 seed, 20k episode, MPP-D 4×4, P ∈ {0.5, 1.0}; mỗi phương pháp được chọn cấu hình tốt nhất trong {centering bật/tắt} × {α = 0.1, 0.02} theo AUC.

- **P1.** ATFQ-F đạt ≥ 95% tối ưu trước 2000 episode; cấu hình tốt nhất của TFQ và Friend-Q chưa đạt 90% ở 20k episode. *Bác bỏ nếu* Friend-Q hoặc TFQ với centering/α tốt nhất bắt kịp ATFQ-F trong 2× số episode.
- **P2.** ATFQ không mô hình nằm giữa: nhanh hơn TFQ ít nhất 3× tính theo số episode để đạt 80% tối ưu. *Bác bỏ nếu* không nhanh hơn TFQ; khi đó lợi ích chỉ có khi biết kinematics.
- **P3.** Khi hai bảng bị làm cho khác nhau (mỗi agent bỏ ngẫu nhiên 50% số cập nhật), ATFQ-F mất return do hoà (O4); quy ước afterstate nhỏ nhất trong ngưỡng η khôi phục lại. *Bác bỏ nếu* quy ước làm hại như `tfq_lex` (14.05 so với 28.76).
- **P4.** Trên lottery game và các matrix game, ATFQ cho đúng kết quả của TFQ (suy biến).

## 7. Quan hệ với tài liệu (trung thực về độ mới)

- **Afterstate / post-decision state** (Sutton & Barto §6.8; Powell): ý tưởng gốc, cho một agent với mô hình biết trước. ATFQ dùng nó cho game đội, nơi "quyết định" gồm cả phần của đồng đội mà agent không chọn và không thấy hành động.
- **Friend-Q** (Littman 2001), **Distributed Q** (Lauer & Riedmiller 2000): cùng mục tiêu tối ưu đội. Friend-Q cần hành động đồng đội và bảng |S||A|²; Distributed Q chỉ đúng khi môi trường tất định.
- **QSS** (Edwards et al. 2020) và **I2Q** (Jiang & Lu 2022): Q(s, s') với max trên s'. Gần nhất. Khác biệt: (i) I2Q lạc quan trên cả nhiễu môi trường; (ii) Q(s, s') không chia sẻ giữa các s.
- **Reward centering** (Naik et al. 2024): dùng nguyên, không phải đóng góp.
- **Phần mới tôi dám nêu:** (1) O2–O3 như chẩn đoán vì sao các phương pháp kiểu Friend chậm; (2) W(z) như dạng chuẩn của "lạc quan trên tác động của đồng đội"; (3) tách yêu cầu thăm: cổng cần một lần, giá trị cần theo afterstate. Tôi **không** cho rằng afterstate là mới.
- **Một phản biện tôi thấy trước:** Friend-Q với hành động thật cũng có thể dùng W(z), vì z đọc được từ s'. Đúng. Khi đó nhãn hành động trở nên thừa: thứ cần là z, không phải hành động. Lập luận "hơn Friend-Q" vì vậy là: *Friend-Q đúng nghĩa (bảng trên hành động chung) học thừa 13 lần và cần thông tin không cần thiết*, chứ không phải "Friend-Q không thể sửa".

## 8. Giới hạn đã biết

- **L1.** (A) đòi reward và chuyển trạng thái chỉ qua z. Đúng với MPP-D (kiểm chính xác). Sai khi có chi phí hành động, khi môi trường phản ứng với hành động chứ không phải với vị trí, hoặc khi predator và con mồi di chuyển xen kẽ (MPP chuẩn).
- **L2.** Cần quan sát đầy đủ để đọc z. Với quan sát cục bộ chưa có phương án.
- **L3.** Mệnh đề A3 che vấn đề chọn cân bằng. Khi bảng khác nhau (quan sát cục bộ, mạng riêng, dữ liệu riêng), O4 cho thấy mất tới 24% return. Quy ước ở P3 chưa được thử.
- **L4.** n agent: |Z(s)| tới 5^n. Chưa có phương án ngoài phép chiếu cục bộ của v4.
- **L5.** ATFQ-F dùng luật di chuyển của agent. Đây là thông tin mà Friend-Q không dùng; so sánh công bằng với Friend-Q là biến thể không mô hình.
- **L6.** Mới chỉ có dạng bảng trên một lưới 4×4.

## 9. Câu hỏi cho người phản biện

1. O2–O3 có đủ sức làm động lực không, hay chỉ là đặc điểm của lưới nhỏ với γ lớn?
2. So sánh nào là công bằng với Friend-Q, khi ATFQ-F biết kinematics?
3. Phần mới ở §7 có đứng được trước QSS/I2Q và afterstate cổ điển không?
4. Thí nghiệm nào có khả năng bác bỏ đề xuất cao nhất mà tôi chưa nêu?
