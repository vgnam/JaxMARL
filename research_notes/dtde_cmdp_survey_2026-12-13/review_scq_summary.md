# Tổng hợp phản biện SCQ (2026-12-13)

Bản gốc của hai bài phản biện (tiếng Anh): `review_scq_theory.md` (lý thuyết) và `review_scq_method.md` (method và độ mới). Không có lượt huấn luyện nào; các con số đều lấy từ ví dụ đồ chơi numpy.

**Kết luận chung:** SCQ đứng một mình **không đủ làm paper**. Phần lý thuyết về độ lệch của replay hỗn hợp vẫn đáng giữ, nhưng chỉ ở vai trò phần phân tích hoặc phần động lực.

## Năm vấn đề nặng nhất (cả hai reviewer đồng ý)

1. **Định lý 6 tầm thường.**
   - Với Q dạng bảng và nhãn thời kỳ phân biệt, bootstrap nhất quán theo thời kỳ tách bài toán thành mỗi thời kỳ một Q-learning riêng. Lát c_now chỉ học từ dữ liệu của thời kỳ hiện tại, tức là IQL với buffer một thời kỳ.
   - Câu "bất kể buffer lớn đến đâu" vì thế rỗng: dữ liệu cũ chỉ giúp được qua việc tổng quát hoá giữa các c, mà khi đó độ lệch quay trở lại.
   - So sánh với IQL cũng lệch: chỉ so độ lệch quần thể, bỏ qua phương sai.
2. **Bám sát đồng đội hiện tại gây dao động.**
   - SCQ lý tưởng là *simultaneous best response có trễ*. Trong chính Ví dụ 3b, xuất phát từ (x, y), hai agent đổi chéo yx, xy, yx… và nhận −20 mãi mãi.
   - IQL với replay lớn lại giống *fictitious play*, mà fictitious play hội tụ trong game chung lợi ích (Monderer & Shapley 1996).
   - **Việc lấy trung bình mà SCQ tìm cách loại bỏ chính là thứ làm ổn định quá trình cùng học.** Dự báo trôi còn làm dao động tệ hơn.
3. **Fingerprint miễn phí đã làm được việc này.** Trong self-play DTDE đồng bộ, chỉ số cập nhật k và lịch ε là chung, nên mọi agent đều biết. Chúng là nhãn thời kỳ chính xác và đủ. c_k của SCQ chỉ bằng nhãn đó cộng nhiễu ước lượng, và chỉ thắng được khi kernel đồng đội *quay lại* trạng thái cũ, điều chưa ai chứng minh xảy ra trên các benchmark này. Ngoài ra ε chi phối thay đổi kernel trong khoảng nửa đầu quá trình học trên MPP, và suốt quá trình học trên game ma trận.
4. **SCQ mài sắc đúng cái sai.** SCQ best-respond chính xác hơn với đồng đội *đang khám phá*. Trên các benchmark relative overgeneralisation (climbing, MPP với P ≥ 0.3, Pursuit với p < 0), best response đó chính là thất bại. Chỉ giải non-stationarity là không đủ.
5. **Mệnh đề 7 sai như đang phát biểu.** IQL với buffer nhỏ hoặc không dùng replay vẫn đạt Q*_now. Con số trong Ví dụ 3b cũng sai: chênh lệch ở hành động được chọn là 0, regret là 5, khoảng cách Q theo chuẩn sup là 15. Ví dụ còn ngầm giả định tần suất hành động của chính agent bằng nhau ở hai thời kỳ.

## Các vấn đề khác
- (A1) giả định luôn cả độ trôi: c_k xây từ các thời kỳ trước mà phải dự báo hoàn hảo P_k. Thực ra Định lý 6 chỉ cần nhãn *nhất quán* (cùng nhãn thì cùng kernel), và toán tử cần chuẩn hoá lại ω. Phần (c) sai một hệ số 2.
- Mệnh đề 8 "không bao giờ kém hơn" chỉ so hai cận trên, và giả định metric học được đúng bằng d_P. Trong ví dụ đồ chơi:
  - kernel quay lại, metric đúng: SCQ tốt hơn recency 5.6 lần;
  - nhãn có nhiễu 0.15: SCQ thua;
  - tại điểm cắt 0: SCQ thua ngay cả khi metric đúng.
- Mệnh đề 10 sai: lịch ε của chính agent là proxy hoàn hảo cho thời kỳ, nên encoder sẽ tự học lại fingerprint. Thứ ngăn shortcut là tính ngoại sinh, không phải Bổ đề 2.
- Context có trễ, nên sau một lần đổi quy ước, dữ liệu mới bị dán nhãn thời kỳ cũ trong khoảng W bước cập nhật. Cách sửa: lấy c từ các env song song của *cùng* bước cập nhật.
- Max qua bank thời kỳ (§3.5): các thời kỳ cũ có đồng đội tệ hơn (ε lớn hơn), nên phép max không mang lại lạc quan ở đúng chỗ, mà còn dính winner's curse.
- Với γ = 0.99, C_γ cỡ 4·10⁴·R_max, nên các cận về mặt số là rỗng.
- Bổ đề 1–2 đúng nhưng đã biết (best-response POMDP của JESP; belief POMDP không phụ thuộc chính sách). Chúng cần giả định đồng đội cố định trong episode và tính ngẫu nhiên độc lập.
- **Mối đe doạ độ mới chưa có trong các bản khảo sát trước:** Zhai et al., *Dynamic Belief for Decentralized Multi-Agent Cooperative Learning* (IJCAI 2023). Paper này hoàn toàn phi tập trung và có belief về chính sách hiện tại của đồng đội, nhưng học có giám sát từ hành động đồng đội thấy được, dùng PPO và không có replay.

## Phần đáng giữ
- Mô tả tường minh điểm bất động của replay hỗn hợp với trọng số ω_k(h,a) phụ thuộc mức độ thăm.
- Cách đọc "replay lớn ≈ fictitious play".
- Bootstrap nhất quán theo thời kỳ, ở vai trò một công cụ.
- Ý gộp dữ liệu theo metric kernel khi kernel lặp lại. Đây mới là ý tưởng, chưa thành định lý.

Những định lý thật có thể viết: gộp dữ liệu khi kernel lặp lại và chịu được nhãn nhiễu; hội tụ của giá trị nhất quán theo thời kỳ cộng với *quán tính* ở mức chính sách, dùng ví dụ dao động làm ví dụ phân tách; một cận độ lệch có trọng số theo occupancy để không rỗng ở γ = 0.99.

## Hướng sửa được cả hai reviewer gợi ý (chưa phản biện)
**Context = hồ sơ khám phá công khai.**
- Mỗi episode, một PRNG chung (cùng giả định đồng hồ chung như MA2QL/BQL) bốc độc lập mức ε_j cho từng agent. Mọi agent đều biết ε của đồng đội.
- Học Q(h, ε_{-i}, a) và hành động hoặc bootstrap tại ε_{-i} = 0, tức "nếu đồng đội chơi greedy".

Ưu điểm:
- Context ngoại sinh, chính xác và bắt buộc theo cấu trúc.
- ε bị tách khỏi giai đoạn huấn luyện, nên loại bỏ được nguồn non-stationarity lớn nhất.
- Với mỗi đồng đội, E[r | a, ε] là đa thức đã biết dạng theo ε. Có những episode đồng đội ε = 0 trong khi agent vẫn khám phá, nên **tách được khám phá của đồng đội khỏi nhiễu môi trường bằng thiết kế ngẫu nhiên hoá**. Đây chính là chỗ bổ đề twin-games nói là không thể nếu không có tính bền hay thông tin ngoại sinh.

Giới hạn:
- Chỉ đạt Nash của game greedy, tức chỉ sửa relative overgeneralisation do khám phá gây ra, không chọn được cân bằng.
- Vẫn cần quán tính (cho đổi hành động greedy theo lượt hoặc theo xác suất, như fictitious play có quán tính của Marden et al.) để tránh dao động.
