# Phản biện vòng 1: ATFQ v1 (`atfq_v1.md`)

*Người phản biện: Claude (vai phản biện đối kháng). Ngày 2026-12-14.*

**Phạm vi đã đọc và kiểm.** `atfq_v1.md`, `loop/teb_q_v4.md`, `tabular_mpp.py` (bản HEAD `a9af3d4` và bản working tree đang được sửa trong lúc phản biện: thêm `follow`, `drop`, `mate`, `lex` cho kind "after"; phần lõi `after_table`/`_update` không đổi), `modified_predator_prey.py`, các `summary.md`, `tabular_mpp_loop2/.../results.json` (7 run tại thời điểm đọc), các script chẩn đoán.

**Quy ước.** "[tôi chạy]" là số tôi tự chạy trong lúc phản biện: 4 seed, 3000 episode qua `learned_w.py` (bản chép vào scratchpad, không sửa file nào trong repo), lịch ε giảm trong 1500 episode đầu. Các số này là pilot, sai số khoảng ±1. "[results.json]" là số 16 seed × 20k episode. Trích dẫn tài liệu: ✓ = chắc chắn; ~ = khá chắc nhưng chưa đối chiếu chi tiết.

---

## 1. Tóm tắt đề xuất

ATFQ thay bảng Friend-Q/TFQ Q(s, a_i, x') bằng một bảng giá trị W_i(z) trên *afterstate* z = (ô mới của hai predator, ô cũ của con mồi). Agent đọc z từ (s, s') nên không cần thấy hành động đồng đội. Target lạc quan kiểu Friend được giữ: max trên các afterstate z' mà agent tin là tới được từ s', còn phần ngẫu nhiên của môi trường (con mồi, respawn) được lấy kỳ vọng bằng mẫu. Có hai biến thể: tập khả thi học bằng count gate (ATFQ), hoặc lấy từ kinematics biết trước của predator (ATFQ-F). Kèm theo là reward centering và bước 1/N có sàn α. Bằng chứng: trên MPP-D 4×4, ATFQ-F có centering đạt 33.70 (98% tối ưu) so với TFQ 28.76.

Theo tôi hiểu, đây là **Q-learning trên post-decision state của MDP của đội**. Mỗi agent chạy một bản sao giống hệt nhau, và hai bản sao trùng nhau từng bit (A3). Trên MPP-D, không gian afterstate có đúng 3360 phần tử, bằng số trạng thái hợp lệ (16·15·14). W(z) vì vậy là một bảng cỡ V(s) trên không gian cấu hình.

---

## 2. Lỗi nghiêm trọng

### F1. Mệnh đề A2 hội tụ về một điểm mà chính sách phi tập trung **không** tối ưu, nên lý thuyết không đỡ cho kết quả thực nghiệm.
- **Bằng chứng [tôi chạy `exact_after.py`, `ties.py`]:** greedy phi tập trung đọc từ W* chính xác, qua đúng code path của `atfq_F`, cho return **26.10** so với 34.22. Có 204/3360 trạng thái mà cặp hành động khác argmax trung tâm, và 196 trạng thái rơi vào afterstate không tối ưu (O4 của chính đề xuất).
- **Hệ quả:**
  - A1 + A2 nói W_i → W* và max W* = V*_team. Không mệnh đề nào nói chính sách thực thi hội tụ về tối ưu.
  - Với bước Robbins–Monro mà A2 đòi, nhiễu tiến về 0 nên các hoà chính xác do đối xứng quay lại. Lý thuyết vì vậy dự đoán ATFQ tiến về khoảng 76% tối ưu.
  - Kết quả 33.70 có được là nhờ nhiễu ước lượng với α cố định phá hoà giống hệt nhau ở hai bảng (A3), chứ không nhờ cơ chế nào được chứng minh.
- **Ngoài ra:** cài đặt dùng α_N = max(1/N, α), tức sàn hằng số. Đây không phải Robbins–Monro, nên A2 không áp dụng cho code đang chạy. Centering (r̄ thay đổi cùng lúc) cũng không có trong giả thiết của A2.
- **Cách sửa:**
  1. Phát biểu và chứng minh một mệnh đề về *chính sách*: hội tụ của W cộng một quy ước chọn afterstate (ví dụ afterstate có chỉ số nhỏ nhất trong ngưỡng η_t → 0, với η_t lớn hơn sai số ước lượng) cho ra hành động chung tối ưu. `ties.py` đã cho thấy quy ước này đạt 3360/3360 trên W*. Kiểu quy ước này là social convention của Boutilier (1996, ~).
  2. Chạy thí nghiệm có α giảm dần (ví dụ α_t = 1/N không sàn, hoặc sàn 0.001) để kiểm sự quay lại của hoà khi không có quy ước.

### F2. Count-gate ATFQ có lỗi fallback bất đối xứng, làm A3 sai cho biến thể không mô hình.
- **Vị trí:** `_ok` trả về `True` cho cả 25 cặp khi chưa cặp nào ở s qua cổng (`jnp.where(ok.any(), ok, True)`). Khi đó `after_table` dùng `D = st["D"][s]`, bảng toàn 0, tức displacement UP. Kết quả là z = zt[s, i, UP, x]:
  - agent 0 xét "mình đi lên, đồng đội x";
  - agent 1 xét "mình đi lên, agent 0 x".
  Đây là hai tập afterstate khác nhau, có cả afterstate không hợp lệ (đè lên con mồi hoặc lên đồng đội, giá trị khởi tạo 0, xấp xỉ mức trung bình sau centering). Fallback này rơi vào bootstrap mỗi khi s' chưa từng là điểm xuất phát của một cập nhật. Với `initfree`, mẫu đầu tiên ghi đè hoàn toàn W(z) bằng target nhiễm fallback.
- **Bằng chứng [tôi chạy]:**
  - `atfq` với center = 1, α = 0.02, 3000 episode: `W0 == W1 exactly: False`.
  - Sửa fallback thành đối xứng (dùng W của "cả hai đứng yên"), bản vá chỉ nằm trong scratchpad: `W0 == W1 exactly: True`, return 23.9 so với 23.6 (trong nhiễu).
  - Câu "hai bảng bằng nhau từng bit" trong A3 chỉ đúng cho ATFQ-F.
- **Cùng nguyên nhân:** ở trạng thái chưa thăm, greedy của mọi agent luôn chọn hành động 0 (UP), vì mọi hành động có cùng giá trị.
- **Cách sửa:** fallback đối xứng, hoặc bỏ bootstrap (dùng r) khi s' chưa có cặp nào qua cổng. Chạy lại `atfq` ở mọi cấu hình.

---

## 3. Điểm yếu lớn

### M1. Phần "hơn Friend-Q" là ưu thế afterstate kinh điển của bài toán một agent. Thành phần đa agent bị triệt tiêu bởi quan sát đầy đủ.
- Theo A3 (và F2 khi sửa), hai agent chạy cùng một bộ học tất định trên cùng dữ liệu. ATFQ vì vậy tương đương **một bộ học afterstate tập trung** trên MDP của đội, được sao ra hai lần. Ràng buộc DTDE được thoả về hình thức, vì mỗi agent quan sát toàn bộ s, nhưng bài toán đa agent (không thấy hành động, dữ liệu khác nhau, chọn cân bằng) không còn.
- Lợi ích đo được là gộp 13.4 bộ (s, a_i, x') vào một z. Đây chính là lý do Sutton & Barto §6.8 (✓) giới thiệu afterstate (ví dụ tic-tac-toe), và là post-decision state của Powell (ADP, 2007/2011, ✓). Đề xuất có thừa nhận ở §7. Nhưng khi đã thừa nhận, "phần mới (2)" (W(z) như dạng chuẩn của lạc quan trên tác động đồng đội) chỉ là: Bellman tối ưu của MDP của đội viết theo post-decision state. Max trên Z(s') không còn là "lạc quan về đồng đội" mà là max của bài toán tập trung.
- **Thiếu baseline:**
  1. Bộ học afterstate *tập trung* (một bảng, hành động chung). Nếu trùng ATFQ-F, như A3 dự đoán, thì phải nói thẳng rằng phương pháp là "Q-learning tập trung trên post-decision state, thực thi được phi tập trung khi quan sát đầy đủ".
  2. **Ablation `mate="mean"`** (kỳ vọng theo tần suất tác động của đồng đội thay cho max). Code đã có, chưa chạy. Nếu mean ≈ max (rất có thể, vì ε cuối là 0.05 nên đồng đội gần như greedy), thì "lạc quan kiểu Friend" không đóng góp gì; toàn bộ lợi ích đến từ việc gộp giá trị.

### M2. So sánh chưa công bằng và còn trộn bốn yếu tố.
Kết quả chính, ATFQ-F@center = 1, α = 0.02 đạt 33.70, khác TFQ (28.76) ở bốn chỗ cùng lúc: (i) gộp theo z, (ii) tập khả thi biết trước, (iii) bước `initfree`, (iv) centering + α = 0.02.

| run | đổi gì so với TFQ | return cuối / 3000 ep |
|---|---|---|
| `tfq_F` [results.json] | (ii) + (iii) | 19.22 ± 0.60, **kém** TFQ |
| `tfq@center=1,α=0.02,initfree` [results.json] | (iii) + (iv) | 28.63, central 32.13 |
| `tfq_F@center=1,α=0.02` [tôi chạy] | (ii) + (iii) + (iv) | 5.1 tại 3000 ep |
| `atfq@center=1,α=0.02` [results.json], không mô hình | (i) + (iii) + (iv) | 33.35 ± 0.27 |

- Bảng pilot §5 so TFQ centering η = **0.1** với ATFQ-F η = **1**.
- Sweep hiện tại (`sweep3.sh`) không có: baseline với α = 0.02 *không* centering; `initfree` không centering; `tfq_F` có centering; Distributed Q-learning (Lauer & Riedmiller 2000, ✓) dù nó được nhắc ở §7; một biến thể Friend/TFQ bi quan (xem M3). Giao thức §6 nói lưới {centering} × {α ∈ 0.1, 0.02}, nhưng sweep không phủ đủ lưới này cho baseline.
- **Cách sửa:**
  1. Lưới đầy đủ, áp dụng như nhau cho Friend-Q, TFQ, ATFQ: {center 0, 1} × {α 0.1, 0.02, 0.005} × {const, initfree} × {feas count, known}.
  2. Báo cáo bảng ablation thêm từng yếu tố một.
  3. Chọn cấu hình theo AUC trên seed riêng, rồi đánh giá trên seed khác.

### M3. Chẩn đoán O3 ("mức giá trị che tín hiệu") không được dữ liệu ủng hộ cho các bộ học kiểu Friend; cơ chế thật nhiều khả năng là ngược lại.
- **Kiểm trực tiếp O3 [tôi chạy, `tfq`, 3000 ep, 4 seed]:** nếu vấn đề chỉ là bảng phải leo từ 0 lên mức 33.5, thì khởi tạo ngay ở mức đó phải giúp. Kết quả ngược lại:

  | khởi tạo | return tại 3000 ep |
  |---|---|
  | `q_init = 0` | 11.6 |
  | `q_init = 33.5` | **−11.3** |
  | `q_init = 33.5`, α = 0.02 | −11.2 |
  | centering + initfree + α = 0.02 | 2.2 |

- **Diễn giải tôi đề nghị kiểm:**
  - Khởi tạo 0 nằm *dưới* mức giá trị nên đóng vai trò bi quan theo số lần thăm (kiểu lower confidence bound). Nó bù cho thiên lệch max (maximization bias) khi lấy max trên tới 25 ô (a, x') ước lượng nhiễu, mỗi ô có ít mẫu.
  - Khi bỏ sự bi quan này, bằng centering, khởi tạo đúng mức, hoặc dịch reward −1 (khiến 0 thành lạc quan), Friend/TFQ sập.
  - ATFQ chịu được centering vì gộp mẫu làm giảm phương sai khoảng 13 lần, nên thiên lệch max nhỏ.
  - Điều này giải thích luôn câu đề xuất bỏ ngỏ ("TFQ không centering được lợi từ O3… chưa hiểu cơ chế"). Nó cũng phù hợp với số liệu dịch reward: `friendq_inf_pess` (khởi tạo −300) là cấu hình duy nhất không sập (−7.37 so với −26 … −30).
- **Hệ quả:**
  - Câu ở O3 "đây cũng là lý do thí nghiệm dịch reward làm sập mọi phương pháp" chưa được chứng minh, và có lẽ sai về cơ chế.
  - Baseline công bằng cho Friend-Q phải gồm một bản có kiểm soát thiên lệch max: Double Q-learning (van Hasselt 2010, ✓), LCB theo số lần thăm, hoặc khởi tạo bi quan sau centering.
- **Cách sửa:** đo trực tiếp (a) tương quan giữa lựa chọn greedy và N(s, a, x'), (b) thiên lệch max của Q tại cặp được chọn so với Q*, (c) TFQ + Double-Q/LCB có centering. Nếu (c) đạt gần ATFQ thì lợi ích của ATFQ là "giảm phương sai bằng gộp", và đó là khẳng định nên đưa ra.

### M4. Dự đoán P2 đã bị chính dữ liệu của đề xuất bác; P1 đặt sai đối thủ.
- **P2** (ATFQ không mô hình nhanh hơn TFQ ít nhất 3× tới 80% tối ưu) [results.json]: `atfq@center=1,α=0.02` tới 80% ở **2500** episode; TFQ (cấu hình tốt nhất hiện có, mặc định) ở **4000** episode. Tỉ lệ 1.6× < 3×, nên P2 bị bác theo đúng tiêu chí đã đăng ký, trừ khi lưới còn lại làm TFQ chậm đi. Điều cần nói thẳng: ưu thế thật của bản không mô hình nằm ở **mức cuối** (33.35, tức 97%, so với 28.76, tức 84%), không ở tốc độ.
- **P1** so ATFQ-F (biết kinematics của cả hai predator, kể cả quy tắc chặn ở ô con mồi) với Friend-Q và TFQ không mô hình. L5 thừa nhận, nhưng P1 vẫn đặt chúng làm đối thủ. Đối thủ đúng của ATFQ-F là `tfq_F` hoặc Friend-Q với cùng tri thức. Nói đúng hơn: với tri thức đó, *bất kỳ* bộ học nào cũng có thể gộp theo z (Friend-Q với cập nhật cho mọi (s̃, ã) có cùng z), và §7 đã thừa nhận điều này.
- Mốc "tại 1000 episode" ở bảng §5 (run 5000 episode, ε giảm trong 2500 episode) không so được với đường cong của run 20k (ε giảm trong 10 000 episode). Cần cố định lịch ε theo số bước tuyệt đối khi nói về tốc độ.

### M5. Giả thiết (A) là toàn bộ phương pháp, và nó chỉ đúng trên một biến thể do chính nhóm tạo ra (MPP-D).
- (A) đòi: kinematics của predator tất định khi biết hành động chung; reward và chuyển trạng thái chỉ phụ thuộc cấu hình kế tiếp; không có chi phí hành động. MPP chuẩn vi phạm (L1). Mọi môi trường có trượt (slip), chi phí di chuyển, hay reward phụ thuộc hành động cũng vi phạm.
- **Hệ quả bị bỏ qua:** khi (A) sai, count gate đưa vào Z(s) cả những z chỉ xảy ra nhờ nhiễu may mắn (ví dụ ở MPP chuẩn, predator vào được ô cũ của con mồi vì con mồi vừa đi). Max trên Z(s') khi đó **lạc quan trên nhiễu môi trường**, đúng lỗi mà A4 phê phán QSS/I2Q.
- **Ngược lại**, Friend-Q với hành động thật là Q-learning trên hành động chung và vẫn đúng với mọi MDP của đội, ngẫu nhiên hay không. Lập luận "Friend-Q cần thông tin không cần thiết" (§7) chỉ đúng khi (A) đúng.
- **Pilot [tôi chạy, MPP chuẩn, 3000 ep, 4 seed]:** `atfq@center=1,α=0.02` đạt 22.0 (central 23.8), `friendq` mặc định đạt 11.8. Vi phạm ở MPP chuẩn nhẹ nên chưa bác được. Cần thí nghiệm vi phạm có điều khiển (mục 7, E2).

### M6. Một lưới 4×4, hai agent, quan sát đầy đủ, dạng bảng.
- L2, L4, L6 thừa nhận, nhưng với hội nghị hàng đầu đây là quyết định. DAC/QTRAN dùng 5×5 (benchmark gốc của repo, ✓ theo docstring env); MPP với 4 predator / 2 con mồi / 7×7 cũng có sẵn.
- Khi có xấp xỉ hàm, chọn hành động cần duyệt |Z(s)| ≤ 5^n. Bản không mô hình cần bảng D(s, a, x'), vốn không tồn tại ngoài dạng bảng, nên phải học mô hình tiến của mình. Khi đó phương pháp tiến rất sát I2Q (Q(s, s') + mô hình tiến).
- Với quan sát cục bộ (obs "dac" của env), agent không đọc được z và A3 sụp. Đó mới là chỗ bài toán đa agent thật sự bắt đầu, và O4 cho thấy cái giá có thể tới 24%.

---

## 4. Điểm yếu nhỏ

1. **O2 không phải một "quan sát".** Dưới (A), Q*(s, a) = E[r + γV*(s') | z] là định nghĩa. Việc "độ lệch 0.0" chỉ xác nhận rằng code VI đúng và (A) đúng trên MPP-D. Tỉ lệ 13.4 = 45 040 / 3360 phụ thuộc hình học lưới và luật chặn.
2. **O3, phần định lượng.** Hằng số 1/(α(1 − γ)) = 1000 là mỗi ô với successor đã đúng mức. Mức thật lan qua chuỗi bootstrap nên còn chậm hơn. σ = 0.41 so với mean 33.55 là đặc thù của lưới nhỏ trộn nhanh có respawn và γ = 0.99. Trên lưới lớn hoặc reward thưa, tỉ lệ khác hẳn. Cần báo cáo σ/mean theo kích thước lưới.
3. **"Target không chứa chính sách đồng đội nên là đích dừng" (§3) sai về mặt chữ.** Target bootstrap trên W đang thay đổi nên không dừng. Điều đúng là kernel K không phụ thuộc chính sách. Bước 1/N với target bootstrap được biết là chậm (Szepesvári 1997, ~; Even-Dar & Mansour 2003, ~). Sàn α cứu điều này, nhưng cần nói rõ.
4. **Centering không giữ chính sách greedy trong lúc học.** Các z được cập nhật ở các thời điểm có r̄_t khác nhau nên chịu dịch khác nhau. Chỉ ở giới hạn khi r̄ hội tụ thì dịch mới là hằng số. Ngoài ra r̄ được ước lượng từ TD error của target lạc quan (max), không phải tốc độ reward của chính sách hành vi. Cần một câu về điều kiện hội tụ (Naik et al. 2024, ~).
5. **Thiếu giả thiết trong A3:** cùng siêu tham số; cùng quy tắc phá hoà; reward chung; cùng r̄ ban đầu; fallback đối xứng (F2). A3 cũng không riêng cho ATFQ. Nó đúng cho mọi bộ học tất định mà biểu diễn bất biến với hoán vị agent. Đây thực ra là một **điểm cộng** mà đề xuất chưa khai thác: `tfq@center=1,α=0.02,initfree` có central 32.13 nhưng phi tập trung 28.63, tức bảng TFQ *khác* nhau. Lý do là nhãn (a_0, x_1) và (a_1, x_0) không tương ứng một-một (đâm tường và đứng yên cho cùng x'). ATFQ loại bỏ vấn đề này. Nên đo và nêu rõ.
6. **Tham số `drop` trong P3** (bản working tree): khi bỏ cập nhật W, N, D, Nw và r̄ vẫn được cập nhật, nên hai bảng chỉ khác nhau một phần. Cần ghi rõ.
7. **Code đang thay đổi trong lúc phản biện** (`follow`, `mate`, `lex`, `drop`), nhưng `atfq_v1.md` không mô tả. Cần cố định commit cho mỗi bảng số.
8. **Số 34.5 và 34.6 > 34.22 (§5)** chỉ là nhiễu (giới hạn của chính sách dừng là 34.218; tôi đã kiểm rằng greedy của Q* có chiết khấu cho đúng 34.218). Không nên ghi vào bảng mà không có sai số.
9. **ATFQ-F "không dùng mô hình của con mồi"** chưa hẳn: tập khả thi dùng quy tắc chặn tại ô hiện tại của con mồi (luật MPP-D).

---

## 5. Những gì đã kiểm và thấy đúng

- **Không lộ thông tin trong cập nhật.**
  - z = `zt[s, i, dself, x]` chỉ dùng displacement của mình và của đồng đội, đọc từ vị trí ở s' (trước respawn, mà respawn chỉ áp dụng cho con mồi). `zt` chỉ là hình học (ô + dịch chuyển).
  - Hành động thật của đồng đội không được dùng (`xsrc="disp"`).
  - `mmtab` và `keytab` không đi vào kind "after" với cấu hình mặc định.
  - `central` chỉ là chẩn đoán.
- **(D)/F1 đúng trên toàn bộ MPP-D [tôi chạy, mọi trạng thái hợp lệ]:**
  - displacement của mình là hàm của (s, a_i, x'): 0/122 312 trường hợp mơ hồ;
  - `zt` khớp cấu hình thật ở mọi (s, a_0, a_1): 0 sai lệch;
  - tập Z_i(s) dựng từ `fe`/`dk` bằng đúng tập afterstate tới được, cho cả hai agent, ở 3360/3360 trạng thái. Việc `kinematics_tables` ghi đè `dk` khi nhiều a_j cho cùng x' là vô hại vì F1 đúng.
  - Với W ngẫu nhiên có max duy nhất, greedy phi tập trung luôn tới đúng afterstate tốt nhất (0/3360 sai).
- **Các con số của đề xuất [tôi chạy lại]:** 3360 afterstate, 45 040 cặp (s, z), 84 000 bộ ba, độ lệch 0.0; 544 trạng thái hoà, 196 sai, return 26.10; quy ước chỉ số nhỏ nhất 3360/3360; W* mean 33.55, sd 0.41; `W0 == W1` cho `atfq_F`.
- **Cập nhật kind "after"** đúng như §3: bước max(1/N(z), α) theo đếm của z; r̄ ← r̄ + ηαδ với δ trước cập nhật; max trên tập khả thi ở s'.
- **Mệnh đề A1** đúng dưới (A) + (F2). Đây là MDP của đội viết theo post-decision state; toán tử là co γ trên các z tới được.
- **A2, phần "yêu cầu thăm yếu hơn":** đúng về mặt hình thức (thăm vô hạn lần mọi z yếu hơn thăm vô hạn lần mọi (s, a_i, x')). Nhưng:
  - Với ε-greedy có ε > 0 trên chuỗi tối giản, cả hai điều kiện cùng đúng, nên khác biệt tiệm cận không có nội dung.
  - Count gate vẫn cần *mọi* cặp khả thi (s, a_i, x') được thấy ít nhất một lần, thì max ở s' mới đúng. Độ phức tạp mẫu vì vậy vẫn bị chặn dưới bởi độ phủ 45 040 cặp. Điều này khớp với việc bản không mô hình chậm hơn ATFQ-F khoảng 2.5k episode.
  - Phát biểu "chỉ cần một lần" chỉ là nhận xét về độ phức tạp hữu hạn, không phải định lý.
- **Kết quả mạnh nhất hiện có là thật:** `atfq@center=1,α=0.02` (không mô hình, cùng thông tin như TFQ) đạt 33.35 ± 0.27, seed thấp nhất 31.5, so với TFQ 28.76 và Friend-Q 28.72.

---

## 6. Độ mới so với tài liệu

| công trình | quan hệ |
|---|---|
| Afterstate (Sutton & Barto 2018 §6.8 ✓; TD-Gammon, Tesauro 1995 ✓); post-decision state (Powell, *ADP* ✓; Van Roy, Bertsekas, Lee & Tsitsiklis 1997, ~) | Toàn bộ cơ chế gộp giá trị và lợi ích mẫu. Trường hợp "quyết định = hành động chung, quan sát qua tác động" là áp dụng trực tiếp lên MDP của đội. |
| Exogenous MDP: Dietterich, Trimponias & Chen 2018 ✓~; Sinclair et al. 2023, "Hindsight learning for MDPs with exogenous inputs" ~ | Tách bước thành phần điều khiển được tất định và phần ngoại sinh ngẫu nhiên. Đây đúng là nửa đầu / nửa sau của §2. |
| QSS (Edwards et al., ICML 2020 ✓); I2Q (Jiang & Lu, NeurIPS 2022 ✓) | Học giá trị theo trạng thái kế tiếp để bỏ qua hành động đồng đội; I2Q chính là "phi tập trung nhờ Q(s, s')". Khác biệt mà đề xuất nêu (kỳ vọng trên nhiễu, chia sẻ qua s) có thật nhưng nhỏ. Khi r chỉ phụ thuộc s', Q(s, s') = r(s') + γV(s') cũng sụp về một hàm của s'. Nói cách khác, O2 là tính chất đã biết của QSS dưới reward theo trạng thái. |
| Distributed Q-learning (Lauer & Riedmiller 2000 ✓); Friend-Q (Littman 2001 ✓) | Lạc quan trên đồng đội; Distributed Q đúng khi môi trường tất định. ATFQ = "Distributed Q trên nửa tất định + kỳ vọng trên nửa ngẫu nhiên". Đây là cách diễn đạt gọn nhất và cũng là đóng góp khái niệm duy nhất tôi thấy. |
| Social convention, chọn cân bằng (Boutilier 1996 ~; Claus & Boutilier 1998 ✓) | O4 và quy ước chỉ số nhỏ nhất. |
| Optimistic exploration with pessimistic initialisation (Rashid et al. 2020, ~); Double Q (van Hasselt 2010 ✓) | Liên quan tới cơ chế M3. |

**Đánh giá thẳng.** Ở dạng hiện tại, tôi **không** thấy đây là một bài đăng được ở NeurIPS/ICML:
1. Lợi ích đo được là ưu thế afterstate kinh điển của bài toán một agent.
2. Bối cảnh (quan sát đầy đủ, hai bảng trùng nhau) biến bài toán đa agent thành một bài toán tập trung được sao ra hai lần.
3. Giả thiết (A) chỉ đúng trên một biến thể do nhóm tự sửa (MPP-D).
4. Không có lý thuyết cho chính sách (F1).
5. Chỉ có một lưới 4×4.

Có thể thành một đóng góp nếu: (a) xử lý được trường hợp hai agent *không* đọc được cùng một z (quan sát cục bộ), bằng một quy ước có chứng minh; (b) có phiên bản xấp xỉ hàm, với lợi thế rõ trên benchmark chuẩn so với I2Q; (c) chứng minh phân tích M3 (vì sao Friend-Q không chịu được centering hoặc khởi tạo đúng mức) như một kết quả tổng quát về maximization bias trong toán tử Friend.

---

## 7. Thí nghiệm / phân tích bắt buộc cho vòng sau (theo ưu tiên)

**E1. Ma trận ablation tách bốn yếu tố (M2) + baseline còn thiếu (M1, M3).**
- Lưới đầy đủ áp dụng như nhau cho Friend-Q (hành động thật), TFQ, ATFQ: {center 0, 1} × {α 0.1, 0.02, 0.005} × {const, initfree} × {count, known}.
- Thêm:
  - bộ học afterstate tập trung (một bảng, hành động chung);
  - `atfq@mate=mean`;
  - Distributed Q-learning;
  - TFQ/Friend-Q + Double-Q hoặc LCB, có centering;
  - (nếu được) QSS/I2Q dạng bảng: Q(s, s'_ctrl) với max trên s' đã thấy.
- Chọn cấu hình trên seed riêng. Báo cáo bảng "thêm từng yếu tố".
- *Dự đoán của tôi:* lợi ích quy về (i) gộp; `mate=mean` ≈ max; bộ học tập trung ≡ ATFQ-F.

**E2. Vi phạm (A) có điều khiển. Đây là thí nghiệm có khả năng bác đề xuất cao nhất (xem cuối mục).**
- Thêm xác suất trượt p ∈ {0, 0.05, 0.1, 0.2} cho bước đi của predator (bước bị thay bằng đứng yên hoặc một hướng ngẫu nhiên). Thêm MPP chuẩn (`--dynamics std`) và một chi phí di chuyển nhỏ.
- So ATFQ (count gate) với Friend-Q **hành động thật**. Friend-Q hành động thật vẫn đúng dưới mọi p.
- Báo cáo thêm W học được so với W* của MDP có trượt, và tỉ lệ z trong Z(s) chỉ xuất hiện nhờ nhiễu.

**E3. Chính sách và chọn cân bằng (F1, M6).**
1. α giảm dần không sàn, chạy lâu, để kiểm hoà quay lại khi không có quy ước.
2. P3 (`drop`, nhưng drop cả cập nhật r̄/D).
3. Quan sát cục bộ (obs "dac", bán kính nhìn hữu hạn) để A3 sụp.
4. Quy ước chỉ số nhỏ nhất trong ngưỡng η_t, kèm mệnh đề có chứng minh.

**E4. Sửa F2 (fallback) rồi chạy lại toàn bộ `atfq`, cố định commit.**

**E5. Kiểm M3 trực tiếp.** Tương quan lựa chọn greedy với N; thiên lệch max theo N; TFQ với `q_init` ∈ {0, 10, 20, 33.5} (pilot của tôi: 0 → 11.6, 33.5 → −11.3).

**E6. Quy mô.** 5×5 (cấu hình DAC/QTRAN) với P ∈ {0, 0.3, 0.5, 1}; 3 predator; báo cáo σ/mean của W* theo kích thước lưới (O3); số episode tới 80/90/95% với lịch ε theo số bước tuyệt đối.

**Thí nghiệm đơn lẻ dễ bác đề xuất nhất: E2.**
- Khẳng định trung tâm là "ATFQ hơn Friend-Q về phương pháp" và "hành động đồng đội là thông tin thừa".
- Dưới trượt dù nhỏ, hành động thật trở thành thông tin cần thiết. Max trên Z(s') thì lạc quan với nhiễu (đúng lỗi mà A4 gán cho I2Q).
- Nếu ở p = 0.1 ATFQ rơi xuống dưới Friend-Q (hành động thật), thì lợi thế chỉ là hệ quả của một giả thiết tất định do chính nhóm thêm vào benchmark.
- Ứng viên thứ hai: `mate=mean` ≈ `mate=max`. Kết quả đó sẽ bác vai trò của "lạc quan kiểu Friend" trong ATFQ.

---

## 8. Điểm

**3/10 (reject).**

Điểm cộng: kết quả thực nghiệm sạch và lặp lại được (33.35 không mô hình so với 28.76). Đề xuất trung thực về giới hạn và về các giả thuyết đã bị bác. Code chẩn đoán tốt.

Điểm trừ: F1 (lý thuyết không đỡ chính sách); F2 (lỗi phá A3 ở bản không mô hình); độ mới thấp (M1); so sánh trộn yếu tố (M2); chẩn đoán O3 không đứng trước pilot khởi tạo đúng mức (M3); P2 đã bị bác (M4); (A) hẹp (M5); một lưới 4×4 (M6).

**Điều kiện để tăng điểm:**
- **Lên 4–5:** sửa F2; làm xong E1 và E5. ATFQ vẫn hơn mọi baseline đã chỉnh tốt (kể cả Friend/TFQ có Double-Q/LCB) ở cùng tri thức. Mệnh đề chính sách có quy ước (F1). Viết lại §7 theo hướng "Distributed Q trên post-decision state". Rút lại P2 hoặc thay bằng khẳng định về mức cuối.
- **Lên 6:** thêm E2 cho thấy suy giảm nhẹ nhàng khi (A) bị vi phạm (hoặc một biến thể chịu được, ví dụ kỳ vọng thay cho max trên những z chỉ xuất hiện ngẫu nhiên); E6 trên 5×5 và nhiều agent.
- **Lên 7 trở lên:** quan sát cục bộ, nơi A3 sụp, với một quy ước phi tập trung có chứng minh; bản xấp xỉ hàm vượt I2Q trên ít nhất một benchmark chuẩn.
