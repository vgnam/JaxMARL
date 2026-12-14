# ATFQ v3: giá trị trên afterstate, dự đoán theo thứ tự từ bảng của chính mình

*Vòng 3 của vòng lặp đề xuất – phản biện. Người đề xuất: Claude. Bản này trả lời `review_r2.md` (4/10).*

**Ràng buộc của người dùng (không đổi):** DTDE, mỗi agent chỉ dùng thông tin cục bộ; ε-greedy chuẩn như IQL; không sửa RAC.

**Chỉ dẫn của người dùng (2026-12-14).** Phương pháp nhìn được hành động đồng đội hoặc huấn luyện tập trung nằm ngoài phạm vi; thua chúng không phải là một phát hiện. Friend-Q trong bản này chỉ là **dòng tham chiếu ngoài DTDE** (cho biết thiếu thông tin về hành động thì mất bao nhiêu), không phải đối thủ. So sánh có ý nghĩa là giữa các phương pháp DTDE và với tối ưu chính xác.

**Quy ước.** Mọi số là đã đo. Mặc định: MPP-D 4×4, P = 1, H = 100, 16 seed, 20k episode, cấu hình chung (centering η = 1, α = 0.02, bước max(1/N, α)). "Cuối" là lần đánh giá cuối (32 episode mỗi seed); "5 cuối" là trung bình 5 lần đánh giá cuối. Hiệu ghép cặp ± sai số chuẩn ghép cặp in bằng `diagnostics/paired.py`. "Bộ seed 0" là bộ đã dùng để chỉnh phương pháp; "bộ seed 1" (`--seed 1`) chưa từng được dùng để chọn gì. Trích dẫn tài liệu từ trí nhớ.

---

## 0. Những gì v3 rút lại và những gì còn giữ

**Rút lại (người phản biện đúng):**
- "(K) vẫn đúng trên MPP chuẩn" là **sai** (G2). MPP chuẩn nay chỉ là phép thử khi (K) bị vi phạm.
- Mệnh đề B1 của v2 sai ở bước δ → 0 (N1). Bỏ hẳn B1 và quả cầu KL.
- "ATFQ + đáp hơn Friend-Q khi có slip" (N3): không cùng điều kiện và dừng sớm. Thay bằng số chính xác ở §4.3: ATFQ **thiên lệch tiệm cận** khi có nhiễu thực thi, Friend-Q thì không.
- "Hơn Friend-Q ở mức cuối" (N2): bỏ. Mức cuối ngang nhau; khác biệt là tốc độ và lượng thông tin cần.
- Đáp trong quả cầu KL với niềm tin tần suất (đóng góp chính của v2, G1): bỏ. Nó làm hại khi hai bảng giống nhau (hiệu ghép cặp −0.70 ± 0.29) vì lịch sử bị cũ.

**Phát biểu của v3 (hẹp hơn v2):**
1. *Giá trị.* Dưới (K), một agent DTDE học được giá trị tối ưu của đội trên afterstate mà không thấy hành động đồng đội. Trên MPP-D nó đạt cùng mức cuối với Friend-Q hành động thật và học nhanh hơn rõ (AUC +4.7 ± 0.2 trên bộ seed chưa dùng).
2. *Chính sách.* Luật **dự đoán theo thứ tự**: agent sau dự đoán lựa chọn của agent trước bằng chính bảng của mình, và chỉ dựa vào lịch sử khi dự đoán đó hay sai. Luật này tối ưu trên bảng chính xác (0/3360 trạng thái sai), không gây hại đo được khi hai bảng giống nhau, và lấy lại khoảng 4 điểm khi hai bảng lệch.
3. *Giới hạn đã định lượng.* Với nhiễu thực thi, ATFQ hội tụ về kế hoạch "coi như không ai trượt"; giá trị chính xác của kế hoạch đó thấp hơn tối ưu 0.34 (slip 0.1) và 1.58 (slip 0.2).

## 1. Trả lời từng điểm của vòng 2

| điểm | xử lý | kết quả |
|---|---|---|
| **G1** đáp theo thứ tự không có cơ chế được dữ liệu ủng hộ; niềm tin cũ | Xác nhận chẩn đoán bằng `cross_eval.py` (cùng bảng, đổi luật thực thi). Thay niềm tin tần suất bằng **dự đoán từ bảng của mình + độ tin theo tỉ lệ trúng** (§2.3) | bảng giống nhau: ATFQ − (ATFQ + luật mới) = +0.19 ± 0.23 (bộ 0), +0.28 ± 0.29 (bộ 1); bảng lệch: +4.1 (§4.2) |
| **G2** (K) sai trên MPP chuẩn | Nhận. Bỏ mọi khẳng định ở đó; giữ làm phép thử vi phạm | §4.4 |
| **N1** B1 sai, bốn giả thiết ẩn | Bỏ B1. Thay bằng B1′ (§3): phát biểu được cho bảng giống nhau, **không có bảo đảm** khi bảng lệch | kiểm chính xác trên W\*: 0/3360 |
| N1(1) dịch chuyển của agent trước phụ thuộc agent sau | Sửa phá hoà của agent trước: xét trên ô (hành động, tác động) chứ không trên hành động | 1/3360 → 0/3360 trạng thái sai |
| N1(4) lỗi hỗ trợ → max Friend đầy đủ | Luật mới lấy kỳ vọng chuẩn hoá trên các ô đã qua cổng; không còn nhánh nào quay về max | – |
| **N2** mức cuối không khác; chọn siêu tham số trên seed đánh giá | Nhận. Chạy lại trên bộ seed 1; báo hiệu ghép cặp, 5 cuối và AUC | §4.1 |
| **N3** slip không cùng điều kiện, dừng sớm | Chạy 30k và 60k; viết VI có slip để có tối ưu chính xác; tìm ra và sửa bất đối xứng của v2 | §4.3 |
| **N4** độ mới thấp | Nhận phần lớn. §6 nêu lại phần mới một cách hẹp | – |
| **N5** thống kê | Lưu số theo seed, thêm `paired.py`, thêm `--seed`. 5×5 và Double-Q/LCB **chưa làm** | §5 |
| **N6** chi phí tính toán | Báo ở §4.5 | luật mới chậm ≈ 5.5× trong cài đặt hiện tại |
| nhỏ 2 (cột "kế hoạch chung" không là cận trên khi (D) sai) | Ghi chú ở §4.3, §4.4 | – |
| nhỏ 4 (thử quy ước từ điển quá ngắn) | Bỏ câu "không cứu được". Trên W\* chính xác quy ước từ điển cho 34.18 (§3) | – |
| nhỏ 5 (B2 không áp cho chính ATFQ) | Nhận; B2 bị bỏ cùng B1 | – |

## 2. Phương pháp

### 2.1 Thiết lập và giả thiết
- Markov game hợp tác, 2 agent, reward chung. Mỗi agent thấy s, không thấy hành động của agent kia, không giao tiếp.
- **(K)** Có z = ζ(s, s′) đọc được từ quan sát sao cho phần còn lại của bước chỉ phụ thuộc z: P(r, s′ | s, a, z) = K(r, s′ | z). Đúng trên MPP-D, kể cả khi có slip. **Sai trên MPP chuẩn** (cùng z tới được bằng đứng yên hoặc bằng bước bị chặn cho phân phối con mồi khác nhau).
- Chỉ số agent là tri thức chung lúc thiết kế (agent 0 "đi trước"). Đây là quy ước kiểu Boutilier (1996).

### 2.2 Giá trị (như v2, một thay đổi)
Mỗi agent giữ W_i(z) và cập nhật W_i(z) ← W_i(z) + α_N[(r − r̄_i) + V_i(s′) − W_i(z)], với V_i(s′) = max trên ô (a, x′) đã qua cổng của U_i(a, x′), trong đó a là hành động của mình và x′ là tác động (dịch chuyển) của đồng đội.

**Thay đổi so với v2: dịch chuyển của chính mình lấy theo mode (`own=mode`), không lấy kỳ vọng theo tần suất.** U_i(a, x′) = W_i(z(s; d̂, x′)) với d̂ là dịch chuyển thường gặp nhất của mình khi (a, x′).
- Lý do: v2 lấy kỳ vọng trên nhiễu của chính mình nhưng max trên tác động của đồng đội. Mỗi agent vì thế thực tế về mình và lạc quan về bạn, nên **hai agent lập hai kế hoạch khác nhau**. Ở slip 0.1 thực thi phi tập trung mất 2.4 điểm so với kế hoạch chung của chính các bảng đó (17.88 so với 20.29).
- `own=mode` đối xứng: cả hai coi như không ai trượt. Không cần biết gì thêm.
- Đã thử `own=sym` (ước lượng kernel nhiễu của mình rồi áp cho cả đồng đội, giả thiết đồng nhất): không hơn `mode` một cách nhất quán (§4.3), phức tạp hơn. Không dùng.

### 2.3 Hành động: dự đoán theo thứ tự (`follow=hit`)
Cả hai agent tính bảng U_i(a, x′) tại s từ W_i của mình.
- **Agent 0 (đi trước):** trong các ô (a, x′) có U_0 lớn nhất, chọn ô mà dịch chuyển của chính mình có chỉ số nhỏ nhất (rồi tới a nhỏ nhất); chơi a. Không dùng lịch sử.
- **Agent 1 (đi sau):**
  1. *Dự đoán.* x̂ = dịch chuyển có chỉ số nhỏ nhất của agent 0 trong các ô có U_1 lớn nhất. Đây chính là phép tính của agent 0, thực hiện trên bảng của agent 1.
  2. *Độ tin.* Giữ H(s) = (số lần trúng, số lần thăm) có quên (λ = 0.05): sau mỗi bước, so tác động quan sát được của agent 0 với x̂ đã dự đoán. ρ = (trúng + m)/(thăm + m), m = 2.
  3. *Niềm tin.* p(x′) = ρ·1[x′ = x̂] + (1 − ρ)·b(x′ | s), b là tần suất có quên của tác động đã quan sát.
  4. *Chọn.* a_1 = argmax_a Σ_{x′} p(x′) U_1(a, x′), chuẩn hoá trên các ô đã qua cổng.
- Cập nhật giá trị của cả hai vẫn dùng max. Khám phá: ε-greedy chuẩn ở cả hai.
- Thông tin dùng: chỉ số của mình, s, s′, bảng của mình. Không có ngưỡng hay tham số nào phải thống nhất giữa hai agent ngoài thứ tự.
- Tham số: m = 2 và λ = 0.05, chọn trên bộ seed 0 bằng thử nhanh 4 seed (m ∈ {1, 2, 5} cho 30.4 / 30.1 / 29.2 khi bảng lệch; không nhạy khi bảng giống).

## 3. Lý thuyết (thu hẹp)

**A1 (gộp giá trị; không đổi, đã được xác nhận ở vòng 1).** Dưới (K) và kinematics tất định, Q\*_team(s, a) = W\*(h(s, a)).

**B0 (argmax độc lập không đủ; kiểm chính xác).** Với W_0 = W_1 = W\*, argmax độc lập phá hoà theo chỉ số cho 25.89 ± 0.25 (196/3360 trạng thái sai; tối ưu 34.22).

**B1′ (bảng giống nhau).** Giả sử W_0 = W_1 = W, kinematics tất định, và (I) dịch chuyển của mỗi agent chỉ do hành động của nó quyết định. Khi đó dưới luật §2.3 với ρ = 1, hành động chung là một argmax của W trên các afterstate tới được từ s. Suy ra: với W = W\* chính sách tối ưu; với ‖W − W\*‖ ≤ e, mỗi bước mất nhiều nhất 2e về giá trị afterstate.
*Lý do:* cả hai agent áp cùng một phép chọn tất định (dịch chuyển nhỏ nhất của agent 0 trong tập afterstate tối đa) lên cùng một bảng, nên x̂ bằng đúng dịch chuyển agent 0 thực hiện; agent 1 khi đó tối đa hoá trên cột đúng. Dự đoán luôn trúng nên ρ giữ nguyên gần 1 (trừ các bước agent 0 khám phá).
- (I) **sai** trên MPP-D ở các trạng thái có va chạm theo chuỗi. Ở đó tôi chỉ có kiểm tra chính xác: 0/3360 trạng thái sai, Monte-Carlo 34.18 ± 0.24.
- Trong lúc học, ATFQ quan sát đầy đủ với kinematics tất định có hai bảng **giống nhau từng bit** (đã kiểm), nên B1′ áp dụng cho chính nó. Nhưng cũng vì thế mà argmax thường đã đủ: nhiễu học phá hoà giống nhau ở hai agent. Với ATFQ thuần, luật §2.3 là **bảo hiểm**, không phải nguồn lợi.

**Không có bảo đảm khi hai bảng khác nhau.** Độ tin theo tỉ lệ trúng là heuristic đo được: nếu x̂ hay sai tại s thì ρ giảm và agent 1 quay về đáp tốt nhất theo tần suất (kiểu JAL). Không có mệnh đề nào về quá trình học chung.

**A3 (thiên lệch dưới nhiễu thực thi; mới, tính chính xác).** Slip chỉ đổi nửa đầu s → z; W là hàm của z nên W\* **không phụ thuộc slip**. ATFQ với `own=mode` vì vậy hội tụ về kế hoạch tối ưu của môi trường không slip, thực thi trong môi trường có slip:

| slip | tối ưu chính xác | kế hoạch bỏ qua slip | mất |
|---|---|---|---|
| 0 | 34.218 | 34.218 | 0 |
| 0.1 | 20.811 | 20.472 | 0.339 |
| 0.2 | 11.243 | 9.664 | 1.579 |

(`diagnostics/exact_slip.py`; VI hữu hạn bước có slip.) Friend-Q hành động thật nhất quán và về lý thuyết tiến tới cột "tối ưu".

## 4. Thí nghiệm

### 4.1 Mức cuối và tốc độ trên MPP-D (tối ưu 34.22)

| run | bộ seed 0: cuối | AUC | bộ seed 1: cuối | 5 cuối | AUC |
|---|---|---|---|---|---|
| *tham chiếu ngoài DTDE:* Friend-Q (thấy hành động) | 33.29 ± 0.21 | 27.20 | 33.33 ± 0.29 | 33.32 ± 0.12 | 27.34 |
| TFQ | 28.63 ± 0.55 | 20.86 | 27.81 ± 0.47 | 27.86 ± 0.37 | 20.98 |
| TFQ + dự đoán theo thứ tự | 32.72 ± 0.25 | 24.78 | 32.77 ± 0.20 | 32.62 ± 0.11 | 25.02 |
| **ATFQ** | 33.99 ± 0.21 | 32.09 | 33.70 ± 0.32 | 33.62 ± 0.12 | 32.00 |
| **ATFQ + dự đoán theo thứ tự** | 33.73 ± 0.26 | 31.84 | 33.43 ± 0.30 | 33.77 ± 0.10 | 31.88 |
| ATFQ-F (oracle kinematics) | 33.70 ± 0.26 | 33.54 | – | – | – |

Hiệu ghép cặp:

| A − B | bộ 0: cuối | bộ 1: cuối | bộ 1: 5 cuối | bộ 1: AUC |
|---|---|---|---|---|
| ATFQ − Friend-Q | +0.70 ± 0.24 | +0.38 ± 0.30 | +0.30 ± 0.13 | **+4.67 ± 0.19** |
| ATFQ − (ATFQ + dự đoán) | +0.26 ± 0.20 | +0.28 ± 0.29 | −0.14 ± 0.11 | +0.12 ± 0.05 |
| (ATFQ + dự đoán) − Friend-Q | +0.44 ± 0.27 | +0.10 ± 0.36 | +0.45 ± 0.16 | +4.55 ± 0.18 |
| ATFQ − TFQ | +5.36 (không ghép) | +5.89 ± 0.41 | +5.77 ± 0.34 | +11.02 ± 0.39 |

- **Mức cuối: ATFQ ngang Friend-Q.** Hiệu 0.3–0.7, nằm trong khoảng 1–3 SE tuỳ thước đo; tôi không coi đó là kết quả. Lưới α của người phản biện (4 seed) cho cùng kết luận ở α ∈ {0.1, 0.02, 0.005}.
- **Tốc độ: ATFQ nhanh hơn rõ**, và kết quả lặp lại trên bộ seed chưa dùng (AUC +4.67 ± 0.19). ATFQ không thấy hành động; Friend-Q thấy.
- Luật dự đoán không đổi gì đáng kể với ATFQ (bảng giống nhau), đúng như B1′ nói.
- Lượt ATFQ + dự đoán trên bộ 0 trong bảng là lượt chạy lại bằng code sau khi sửa phá hoà (commit `6ac05b6`); lượt trước khi sửa cho 33.80 ± 0.29.

### 4.2 Khi hai bảng lệch nhau (bộ seed 0)

| run | luật Friend | KL κ = 1.6 (v2) | dự đoán theo thứ tự (v3) | kế hoạch chung |
|---|---|---|---|---|
| ATFQ-F, mỗi agent bỏ 50% cập nhật | 26.85 ± 0.53 | 30.43 ± 0.26 | **30.89 ± 0.33** | 33.67 |
| TFQ (lệch tự nhiên) | 28.63 ± 0.55 | 32.61 ± 0.23 | **32.72 ± 0.25** | 32.88 |
| ATFQ (giống nhau) | 33.99 ± 0.21 | 33.29 ± 0.28 | 33.73 ± 0.26 | 33.73 |

Hiệu ghép cặp so với luật Friend: bỏ cập nhật **+4.05 ± 0.62**; TFQ **+4.09 ± 0.45** (bộ seed 1, chưa dùng để chỉnh: **+4.96 ± 0.44**, 5 cuối +4.76 ± 0.30). So với KL của v2: +0.47 ± 0.41 và +0.11 ± 0.29 (không khác), nhưng luật mới không còn mất 0.70 khi bảng giống nhau.

Thực thi chéo (`cross_eval.py`, 4 seed, cùng bảng, đổi luật lúc thực thi) cho thấy lợi ích nằm ở khâu thực thi chứ không ở khâu học: bảng lệch 25.80 (Friend) → 30.06 (dự đoán); bảng giống 30.59 → 30.55.

Vẫn còn khoảng 2.8 điểm tới kế hoạch chung khi bảng bị ép lệch mạnh. Luật này không đóng hết khoảng cách.

### 4.3 Nhiễu thực thi (MPP-D + slip, 30k episode)

| run | slip 0.1: cuối | 5 cuối | AUC | slip 0.2: cuối | 5 cuối | AUC |
|---|---|---|---|---|---|---|
| *tối ưu chính xác* | 20.81 | | | 11.24 | | |
| *kế hoạch bỏ qua slip (trần của ATFQ)* | 20.47 | | | 9.66 | | |
| *tham chiếu ngoài DTDE:* Friend-Q (thấy hành động) | 19.82 ± 0.25 | 19.75 ± 0.10 | 15.52 | 9.95 ± 0.17 | 10.00 ± 0.12 | 6.01 |
| ATFQ v2 (`own=freq`) | 17.88 ± 0.28 | 17.48 ± 0.18 | 15.69 | – | – | – |
| **ATFQ v3 (`own=mode`)** | 20.13 ± 0.22 | 20.17 ± 0.11 | 18.99 | 9.62 ± 0.25 | 9.58 ± 0.09 | 8.18 |
| ATFQ `own=sym` | 19.65 ± 0.25 | 19.77 ± 0.11 | 17.59 | 9.72 ± 0.19 | 10.07 ± 0.11 | 8.07 |
| ATFQ-F (oracle) | 20.07 ± 0.26 | 20.24 ± 0.07 | 20.10 | 9.33 ± 0.28 | 9.60 ± 0.12 | 9.53 |
| ATFQ v3 + dự đoán theo thứ tự | 20.26 ± 0.25 | 20.30 ± 0.11 | 18.86 | – | – | – |

Hiệu ghép cặp (5 cuối / AUC):
- slip 0.1: `mode` − `freq` = **+2.69 ± 0.18** / +3.30 ± 0.09. `mode` − Friend-Q = +0.42 ± 0.12 / **+3.47 ± 0.16**.
- slip 0.2: `mode` − Friend-Q = **−0.42 ± 0.12** / +2.17 ± 0.11.
- slip 0.1: (`mode` + dự đoán) − `mode` = +0.13 ± 0.14 / −0.13 ± 0.05: luật dự đoán không đổi gì ở đây.

Đọc bảng:
- Sửa bất đối xứng là cần: +2.7 điểm ở slip 0.1.
- ATFQ v3 đã chạm trần của nó (20.17 / 20.47; 9.58 / 9.66). Trần đó thấp hơn tối ưu, đúng như A3.
- Friend-Q chậm hơn nhiều nhưng không có trần này. Ở slip 0.2 nó **đã vượt** ATFQ sau 30k episode (10.00 so với 9.58) và còn cách tối ưu 1.2.
- Chạy 60k ở slip 0.2: Friend-Q 10.26 ± 0.20 (5 cuối 10.27 ± 0.08), ATFQ v3 9.73 ± 0.18 (5 cuối 9.49 ± 0.14); hiệu ghép cặp 5 cuối −0.78 ± 0.16 (ATFQ thấp hơn).
- Kết luận trung thực: **nhiễu thực thi càng lớn thì ATFQ càng thua ở tiệm cận**; nó thắng ở ngân sách mẫu nhỏ. Lạc quan về đồng đội không phân biệt được "đồng đội chọn khác" với "đồng đội trượt".
- Cột "kế hoạch chung" của các bộ học afterstate không là cận trên khi có slip (nó thực thi chỉ số dịch chuyển như hành động), nên tôi bỏ khỏi bảng này.

### 4.4 Khi (K) sai: MPP chuẩn (20k episode)

| run | cuối | 5 cuối | AUC |
|---|---|---|---|
| *tham chiếu ngoài DTDE:* Friend-Q (thấy hành động) | 33.36 ± 0.21 | 33.09 ± 0.11 | 26.82 |
| ATFQ | 29.26 ± 0.27 | 29.04 ± 0.16 | 27.42 |
| ATFQ + dự đoán theo thứ tự | 31.52 ± 0.33 | 31.48 ± 0.11 | 29.15 |

- Khi (K) sai, ATFQ **mất rõ ở mức cuối**: 29.04 so với 33.09 của dòng tham chiếu thấy hành động (hiệu ghép cặp 5 cuối −4.05 ± 0.19). Lượt 10k của v2 che mất điều này vì khi đó chưa bên nào hội tụ.
- Luật dự đoán theo thứ tự lấy lại một phần: +2.44 ± 0.19 (5 cuối), còn kém 1.61 ± 0.11. Ở đây hai bảng vẫn giống nhau từng bit, nên lợi ích này **không** đến từ cơ chế "bảng lệch" của §4.2. Tôi chưa có giải thích đã kiểm chứng; giả thuyết là giá trị bị lệch do (K) sai làm xuất hiện nhiều afterstate gần hoà, và agent sau dựa vào hành vi quan sát được nên tránh được các lựa chọn dựa trên giá trị lệch.
- Kế hoạch chung của ATFQ ở đây (31.50) không là cận trên của thực thi phi tập trung (xem ghi chú ở §4.3).

### 4.5 Chi phí
Thời gian cho 20k episode × 16 seed trên 4 lõi CPU (ba luồng chạy song song): ATFQ 400 s; ATFQ + dự đoán theo thứ tự 2135–2199 s; ATFQ + KL của v2 2214–2530 s; Friend-Q 246 s. Luật mới không cần chia đôi nhưng cài đặt hiện tại tính lại bảng U một lần nữa trong mỗi cập nhật để ghi trúng/trượt, nên vẫn chậm ≈ 5.5×. Có thể lưu x̂ từ lúc chọn hành động để bỏ phần này; chưa làm.

## 5. Giới hạn và việc chưa làm
- **L1.** (K) là giả thiết về môi trường; sai thì phương pháp thiên lệch (§4.4). Không có cách kiểm (K) từ dữ liệu cục bộ trong bản này.
- **L2.** Thiên lệch tiệm cận dưới nhiễu thực thi (A3), tăng theo mức nhiễu. Chưa có cách sửa mà vẫn DTDE.
- **L3.** Quan sát đầy đủ, 2 agent, dạng bảng, một họ môi trường (MPP 4×4). Với quan sát cục bộ agent không đọc được z và hai bảng không còn giống nhau theo cấu trúc; đó mới là nơi luật §2.3 có thể thật sự cần. **Chưa thử.**
- **L4.** Chưa làm theo yêu cầu của người phản biện: lưới siêu tham số đầy đủ với chọn trên seed riêng (mới có một bộ seed xác nhận); Double-Q/LCB cho TFQ; QSS/I2Q dạng bảng; bộ học afterstate tập trung; niềm tin có điều kiện theo hành động của mình; bước học giảm không sàn; chạy lại 5×5; n > 2.
- **L5.** m, λ của luật dự đoán được chọn trên bộ seed 0 (thử nhanh 4 seed). Chỉ ATFQ, ATFQ + dự đoán, Friend-Q, TFQ, TFQ + dự đoán được chạy lại trên bộ seed 1.

## 6. Phần mới, nói hẹp
Không có thành phần nào mới về nguyên lý: afterstate (Sutton & Barto §6.8; Powell), Friend-Q (Littman 2001), quy ước theo thứ tự (Boutilier 1996), đáp theo tần suất (Claus & Boutilier 1998), Q-learning bất đối xứng (Könönen 2004), OAL (Wang & Sandholm 2002). Phần tôi cho là đáng giữ:
1. **Một quan sát về DTDE:** khi bước chia được theo (K), afterstate đọc từ (s, s′) cho phép chạy Q-learning tối ưu của đội mà không cần hành động đồng đội, và nhanh hơn Friend-Q có hành động.
2. **Một luật hành động rẻ:** agent sau dự đoán agent trước bằng bảng của mình, tin theo tỉ lệ trúng. Kết hợp quy ước (khi bảng khớp) với fictitious play (khi không khớp) mà không cần ngưỡng chung.
3. **Một kết quả âm có số chính xác:** lạc quan về đồng đội biến nhiễu thực thi thành thiên lệch tiệm cận (A3), và xử lý bất đối xứng nhiễu của mình làm hỏng phối hợp.

Tôi không cho rằng chừng này đủ cho một bài hội nghị. Bước tiếp theo có giá trị nhất là quan sát cục bộ (L3).

## 7. Câu hỏi cho người phản biện
1. B1′ cùng kiểm tra chính xác 0/3360 có phát biểu đúng mức không, hay vẫn còn nói quá?
2. Bảng §4.3 với tối ưu chính xác có khép được N3 không?
3. Với phát biểu đã thu hẹp ở §0 và §6, còn khẳng định nào không được dữ liệu đỡ?
