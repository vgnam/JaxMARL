# Tổng kết vòng lặp đề xuất – phản biện – sửa (2026-12-14)

Mỗi phiên bản do hai reviewer chấm độc lập: một reviewer lý thuyết (T) và một reviewer phương pháp (M). Cả hai đều chạy mô phỏng numpy dạng bảng, không huấn luyện RL.

| Vòng | Phiên bản | T | M | Lỗi chính |
|---|---|---|---|---|
| 0 | BCO-Q (belief HMM + Q theo mode) | reject | reject | nhánh trung bình thực chất là QMDP; dùng o_{t+1} sai thời điểm; cổng κ mở theo vận may; mọi lợi ích đến từ lạc quan về hành động đồng đội, không đến từ belief |
| 1 | TEB-Q v1 | 3 | 3 | chỉ lạc quan lúc chọn hành động, target vẫn lấy trung bình → thua IQL trên task nhiều bước (5.0 so với 9.4) |
| 2 | TEB-Q v2 | 4 | 4 | z nhị phân không phủ pha tiếp cận; giả thiết (B3) thấy hành động đồng đội biến phương pháp thành Friend-Q; DBN không có việc gì |
| 3 | TFQ v3 | 5 | 5 | va chạm; chặn EVPI sai; Lauer–Riedmiller không áp dụng được; Định lý 5 sai; chưa đối chiếu BQL |
| 4 | **TFQ v4** | **6** | **6** | còn các lỗi nhỏ, đã sửa trong file. Cả hai reviewer: **chấp nhận được, không lỗi nghiêm trọng** (weak accept) |

**Bản cuối:** `teb_q_v4.md`. Các review nằm ở `review_r*_theory.md` và `review_r*_method.md`.

## Những gì còn lại sau bốn vòng
1. **Phân loại hindsight**, tức lạc quan nên lấy max trên biến nào. Có ba loại lệch:
   - (b1) EVPI: greedy theo từng context rồi lấy trung bình (DAC Eq. 10, twin target của RAC);
   - (b2) support premium: max theo context (DAC Eq. 11, teacher của RAC, I2Q, MMQ);
   - (b3) expectile: hysteretic, lenient, BQL-neural.
2. **Định lý tách biệt** (Định lý 6), có chứng minh kiến tạo: trên một họ game vị trí có hành động "xổ số", mọi toán tử lạc quan trên kết quả đều thua, còn TFQ tối ưu. Reviewer tái lập được: TFQ 12.0/12, hysteretic 0.0, I2Q-style 1.0, IQL 5.6.
3. **TFQ** là Friend-Q trên lớp tác động: chỉ lạc quan trên vị trí kế tiếp của đồng đội, còn phần môi trường thì lấy kỳ vọng. Không cần thấy hành động đồng đội. Có hội tụ dạng bảng và chặn lệch khi kinematics có nhiễu.
4. **Đối chiếu BQL:** TFQ nhận dạng bằng nhãn, BQL nhận dạng bằng phân đoạn chính sách.

## Những gì đã mất (nói thẳng)
- **Mạng belief / Dynamic Bayesian Network không còn trong phương pháp.** Nó chỉ còn ở Định lý 10, như một gợi ý cho trường hợp vị trí đồng đội bị ẩn. Ngay cả ở đó, với bằng chứng chỉ gồm reward (MPP-dac), điều kiện nhận dạng không thoả, và luật hành động trên lịch sử vẫn là bài toán mở.
- **"Context thay đổi qua timestep" không còn là trục chính.** Trục chính bây giờ là "lạc quan trên biến không biết trước của đồng đội".
- **Phạm vi hẹp:** chỉ áp dụng cho task phối hợp theo vị trí (MPP-state, StagHunt không có catch). Không áp dụng cho LBF, Pursuit có catch, hay SMAX.

## Điều kiện để lên 7 (theo cả hai reviewer)
- Chứng minh phân loại dự đoán đúng kết quả ngay trong code của RAC, DAC và I2Q: đổi context từ kết quả sang x' thì độ lệch vận may biến mất.
- Có bằng chứng mở rộng trên StagHunt với 8 agent.
- Có kết quả belief-level cho trường hợp vị trí đồng đội bị ẩn.
- Có bổ đề expectile cho BQL-neural.

## Rủi ro thực nghiệm chính
- Friend-Q trên hành động suy ra có thể hoà TFQ trên MPP (điều kiện huỷ). Khi đó paper chỉ còn đứng được nhờ phần phân tích.
- TFQ tốn mẫu hơn khi capture có nhiễu, vì cặp phối hợp rất hiếm.
- Quy ước chọn cân bằng có thể làm hại khi nhiễu ước lượng lớn hơn η. Mặc định dùng argmax thuần.
