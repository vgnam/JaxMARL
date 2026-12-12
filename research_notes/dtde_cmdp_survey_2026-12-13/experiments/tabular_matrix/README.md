# Thí nghiệm 1: so sánh dạng bảng trên matrix game (TFQ, BQL, lenient, cùng các mốc)

**Code:** `baselines/QLearning/tabular/tabular_coop.py`. Đây là file mới, viết bằng JAX và vmap theo seed. Code không đụng tới RAC hay các baseline neural đang có.

**Chạy lại:**

```
python baselines/QLearning/tabular/tabular_coop.py --seeds 100 --episodes 10000
```

Lệnh chạy khoảng 5 phút trên CPU. Kết quả ghi vào `summary.md`, `results.json` và `frac_optimal.png`.

## Thiết lập

- **DTDE:** mỗi agent có bảng riêng, không chia sẻ tham số, không giao tiếp.
- **Khám phá:** ε-greedy chung cho mọi thuật toán, giảm tuyến tính từ 1.0 xuống 0.05 trong 50% số episode đầu, giống IQL.
- **Quy mô:** 100 seed, 10k episode, α = 0.1, γ = 0.99.
- **Đánh giá chính xác:** chính sách greedy chung (ε = 0) được cho chạy trên mô hình dạng bảng, rồi tính return kỳ vọng dạng đóng. Một seed được tính là "tối ưu" khi return bằng giá trị tối ưu của đội.
- **Chọn siêu tham số:** mỗi họ thuật toán có một sweep nhỏ. Bảng chính báo cáo đúng **một** cấu hình cho mỗi họ, là cấu hình có % tối ưu trung bình tốt nhất trên toàn bộ game, không tinh chỉnh theo từng game.
  - Việc chọn dùng chính các seed đánh giá. Điều này chỉ có lợi cho các baseline.

### Các game

| Game | Mô tả |
|---|---|
| climbing; partially / fully stochastic climbing | Như `jaxmarl.environments.matrix_game` (bản port từ PyMARL) |
| penalty_k ∈ {−15, −50, −100} | Hai điểm tối ưu (0,0) và (2,2), phạt k khi lệch nhau |
| lottery (Định lý 6, `teb_q_v4.md` §4.6) | Hai bước, tham số C = 15, q = 0.8, H = 40, K = 24, p = 0.5, P = 10 (xem dưới) |

**Luật của lottery:**
- Hành động: tiến, lùi, xổ số.
- Agent nào tiến một mình luôn chịu −P.
- Chỉ cần một agent chơi xổ số là cả hai nhận +H với xác suất p, hoặc −K, kỳ vọng m = 8.
- Cả hai cùng tiến thì capture được +C với xác suất q, giá trị là qC = 12.
- Các biến thể: `lottery_noP` (P = 0, chỉ có vận may) và `lottery_P30` (vận may cộng RO mạnh).

### Các thuật toán

| Thuật toán | Mô tả |
|---|---|
| iql | Mốc tham chiếu |
| jal | Joint-action learner (Claus & Boutilier 1998). **Đối chứng:** thấy hành động đồng đội như TFQ nhưng lấy *kỳ vọng* theo tần suất, không lạc quan |
| hysteretic | β ∈ {0.01, 0.05} |
| lenient | Nhiệt độ theo (s, a), leniency = 1 − exp(−2T). Sweep T0 ∈ {1, 50} và tốc độ giảm ∈ {0.995 … 0.9998} |
| bql | Xem cảnh báo 3. Sweep λ ∈ {0.01, 0.1}, cùng bản `Q = max(Q, Qe)` |
| tfq | Q(s, a_i, x'), x' là tác động của đồng đội; count gate n_min = 3. `tfq` dùng argmax thuần; `tfq_lex` dùng quy ước cấu hình từ điển, η = 0.5 |

## Kết quả (một cấu hình mỗi họ; ô = return cuối / % seed tối ưu)

| game | tối ưu | iql | jal | hysteretic (β=.01) | lenient (T0=50, d=.9998) | bql (λ=.1) | **tfq_lex** |
|---|---|---|---|---|---|---|---|
| climbing | 11 | 5.10 / 0% | 5.00 / 0% | 11.00 / 100% | 11.00 / 100% | 6.41 / 0% | **11.00 / 100%** |
| partially_stochastic_climbing | 11 | 5.08 / 0% | 5.00 / 0% | 10.24 / 81% | 7.00 / 0% | 6.45 / 0% | **11.00 / 100%** |
| fully_stochastic_climbing | 11 | 5.41 / 0% | 5.05 / 0% | 6.93 / 0% | 7.00 / 0% | 6.26 / 0% | **11.00 / 100%** |
| penalty_k-15 | 10 | 7.68 / 71% | 2.00 / 0% | 10.00 / 100% | 10.00 / 100% | 9.60 / 95% | **10.00 / 100%** |
| penalty_k-50 | 10 | 2.00 / 0% | 2.00 / 0% | 10.00 / 100% | 10.00 / 100% | 2.00 / 0% | **10.00 / 100%** |
| penalty_k-100 | 10 | 2.00 / 0% | 2.00 / 0% | 10.00 / 100% | 10.00 / 100% | 2.00 / 0% | **10.00 / 100%** |
| lottery | 12 | 11.26 / 94% | 8.96 / 62% | 8.00 / 0% | 1.92 / 0% | 8.44 / 11% | **12.00 / 100%** |
| lottery_noP | 12 | 11.88 / 97% | 11.88 / 97% | 8.00 / 0% | 9.80 / 79% | 11.84 / 96% | **12.00 / 100%** |
| lottery_P30 | 12 | 3.56 / 1% | 4.00 / 0% | 8.00 / 0% | 2.00 / 0% | 7.92 / 0% | **12.00 / 100%** |

Bảng đầy đủ mọi biến thể và phân bố hành động chung cuối cùng nằm trong `summary.md`.

## Đọc kết quả

1. **Dự đoán của Định lý 6 khớp với thí nghiệm.**
   - Trên lottery, các toán tử lạc quan trên kết quả bị xổ số kéo đi:
     - hysteretic β = 0.01 và `bql_max` có 0% seed tối ưu;
     - lenient với nhiệt độ cao lâu cũng có 0%.
   - Cũng chính các cấu hình này giải được climbing và penalty. Ngược lại, cấu hình ít lạc quan hơn thoát được lottery nhưng thua climbing. Đây đúng là thế lưỡng nan M1.
   - Trên `lottery_P30`, mọi cấu hình được chọn của các baseline đều dưới 2%. TFQ đạt 100%.
   - Có một biến thể lenient (T0 = 50, d = 0.999) đạt 100% trên `lottery_P30`. Nhưng chính biến thể đó chỉ đạt 1% trên climbing và 2% trên penalty_k-100. Không cấu hình baseline nào tốt trên cả hai nhóm game.
2. **Chỉ thấy hành động thì không đủ.** JAL thấy đúng thông tin mà TFQ thấy, nhưng lại thua cả IQL trên climbing và penalty. Lợi thế đến từ việc *lạc quan trên x'*, không phải từ thông tin thêm.
3. **Fully stochastic climbing:** không baseline nào giải được, kể cả hysteretic và lenient. TFQ đạt 100%, vì nó lấy kỳ vọng phần nhiễu reward theo từng cặp (a_i, x').
4. **Quy ước cấu hình:** trên penalty, `tfq` và `tfq_lex` đều đạt 100%. Trên lottery_noP, `tfq` thuần đạt 98%, `tfq_lex` đạt 100%. Trong dạng bảng, chênh lệch này nhỏ.

## Cảnh báo, cần đọc trước khi dùng các số này

1. **Matrix game là trường hợp dễ nhất cho TFQ.** Ở đây x' chính là hành động của đồng đội, quan sát được sau mỗi bước, và ánh xạ là một-một. Vì vậy TFQ **trùng với Friend-Q** (Littman 2001).
   - Thí nghiệm này chỉ kiểm tra luận điểm phân tích: lạc quan trên biến của đồng đội so với lạc quan trên kết quả.
   - Nó **không** kiểm tra phần mới của TFQ so với Friend-Q: va chạm, lớp tác động nhiều-một, occupancy vô danh, count gate có ý nghĩa. Phần đó cần MPP-D (§7 của v4).
   - Nếu chỉ báo cáo kết quả matrix game, reviewer sẽ nói đây là Friend-Q.
2. **Lợi thế thông tin.** TFQ và JAL thấy hành động của đồng đội sau mỗi bước, còn IQL, hysteretic, lenient và BQL thì không. Đối chứng JAL cho thấy thông tin này tự nó không giải được RO, nhưng so sánh vẫn không cân bằng về quan sát. Paper phải nói rõ điều này.
3. **BQL chưa được đối chiếu với paper hay code gốc.**
   - Không truy cập được arxiv. Repo `bql_experiments` duy nhất tìm thấy là của bên thứ ba.
   - Bản cài đặt ở đây gồm: Qe là trung bình chạy (α_e) thay cho buffer gần đây, kéo bất đối xứng λ, và bản `max(Q, Qe)`.
   - Bản này **không** dùng khám phá phân đoạn, tức chính sách đồng đội tất định theo epoch, mà theo Mệnh đề 7 chính là cơ chế nhận dạng của BQL. Lý do là ràng buộc ε như IQL; nhưng ràng buộc đó áp lên phương pháp của ta, không áp lên baseline.
   - Vì vậy các số của BQL ở đây có thể **thấp hơn** BQL thật. Cần thêm biến thể có phân đoạn trước khi đưa vào paper.
4. **Lenient rất nhạy với tốc độ giảm nhiệt độ.**
   - Leniency phải giảm chậm hơn ε, nếu không thì các mẫu −30 do đồng đội khám phá sẽ kéo Q(0) xuống. Kiểm tra Q table cho thấy rõ: Q(0) = 11 ở episode 3000, rồi rơi xuống dưới 7 khi ε khoảng 0.5.
   - Code lenient không có lỗi, nhưng chọn T0 và tốc độ giảm khác có thể đổi kết quả. Lenient gốc (Wei & Luke 2016) dùng Boltzmann, không dùng ε-greedy.
5. **Game lottery do tôi tự viết theo định lý.**
   - Bản đầu có một lỗi thiết kế: xổ số lấn át cả hình phạt −P, nên IQL thoát được. Lỗi đó đã sửa, và các số trên là của bản đã sửa.
   - Họ game này được dựng ra để tách các phương pháp. Kết quả trên nó minh hoạ định lý, không phải bằng chứng về tính tổng quát.
6. **Đây là thí nghiệm dạng bảng, chưa có xấp xỉ hàm.** Các vấn đề của TFQ khi dùng neural (sai số ngoại suy, gate dùng pseudo-count, quy ước khi ước lượng có nhiễu) chưa được kiểm tra.

## Bước tiếp theo đề xuất

1. Thêm biến thể BQL có khám phá phân đoạn đúng như paper. Cần bạn gửi paper hoặc code gốc.
2. Thêm Friend-Q trên hành động suy ra làm baseline riêng, rồi chuyển sang MPP-D dạng bảng hoặc grid nhỏ. Đó là nơi TFQ và Friend-Q bắt đầu khác nhau.
3. Viết bản neural trong pipeline `iql_rnn` của JaxMARL.
