# Kiểm tra độ mới của TFQ (2026-12-14)

**Phương pháp kiểm tra:**
- 11 lượt tìm kiếm web.
- Bốn paper được subagent đọc trực tiếp: 2611.22067, 2509.24047, 1812.06319 và 2605.31361. Mỗi paper chỉ đọc nguyên văn khoảng 40k ký tự đầu, phần còn lại dựa trên tóm tắt.
- Các paper đã đọc ở những vòng trước: I2Q, MMQ, BQL, DAC, RAC.

Đây chưa phải tìm kiếm toàn diện.

**Kết luận:** chưa thấy ai làm đúng TFQ. Cụ thể, chưa thấy ai lạc quan *chỉ* trên tác động quan sát được của đồng đội (vị trí kế tiếp) trong khi lấy kỳ vọng trên nhiễu môi trường, trong setting DTDE không thấy hành động. Tuy vậy, từng mảnh của TFQ đều đã có người làm.

| Công trình | Làm gì | Trùng với TFQ ở đâu | Khác ở đâu |
|---|---|---|---|
| Friend-Q (Littman 2001), Distributed Q (Lauer & Riedmiller 2000), JAL (Claus & Boutilier 1998) | max trên hành động đồng đội | Gần như toàn bộ cơ chế khi hành động và tác động tương ứng một-một | Cần thấy hành động. Không có phân tích luck, va chạm, occupancy vô danh |
| I2Q (NeurIPS 2022) | Q(s, s'), max trên s' | Lạc quan trên trạng thái kế tiếp | Max trên *cả* s', nên cần môi trường tất định. TFQ là bản sửa: chỉ max trên phần x' |
| MMQ (2411.11099) | max trên các ứng viên s' lấy mẫu | Như trên | Như trên; lệch support premium |
| BQL (2302.01188, UAI 2025) | max trên các P_i do chính sách tất định của đồng đội sinh ra | Cùng mục tiêu: lạc quan về đồng đội, kỳ vọng về môi trường, hội tụ trong môi trường ngẫu nhiên | Nhận dạng bằng *phân đoạn chính sách* theo epoch, không quan sát gì thêm. TFQ nhận dạng bằng *nhãn* x'. **Là đối thủ gần nhất về mục tiêu** |
| SOoN / SOaN (Matignon et al. 2009) | Ước lượng đệ quy xác suất chính sách lạc quan được thực hiện, rồi chuyển giữa lạc quan và trung tính | Cùng nêu vấn đề "phân biệt nguồn nhiễu" | Chỉ dùng return của chính mình, không dùng thông tin đồng đội |
| LH-IQN (Lyu & Amato, AAMAS 2020) | Likelihood của TD điều tiết hysteresis | Cùng mục tiêu tách nhiễu do đồng đội khám phá với nhiễu môi trường | Chỉ dùng phân phối return của chính mình, không có định lý |
| Lenient (Wei & Luke JMLR 2016; Palmer 2018), FMQ | Bỏ qua TD âm, giảm dần độ khoan dung | Nêu cùng lưỡng nan stochasticity–RO | Không dùng thông tin đồng đội, không có phân loại |
| Optimism as Risk-Seeking (2509.24047, Zhang, Li, Ozdaglar, Shamma, Zardini 2025) | Lạc quan = risk measure entropic qua đối ngẫu | Gần với loại (b3) của TFQ: lạc quan như một risk measure | Không phân tích luck, không tách nhiễu môi trường với đồng đội. Hysteretic chỉ được nhắc như tiền thân heuristic |
| LEICA (2611.22067, NeurIPS 2026) | Phân tách biến thiên ngoại sinh theo regime episode, có intrinsic reward | Tách phần ngoại sinh với phần do agent | CTDE + MAPPO; lấy trung bình trên đồng đội, không có max; không có Q-target |
| Dreaming of Others (2605.31361, 2026) | World model với z^env và z^team tách riêng | Tách latent đồng đội với latent môi trường | Chỉ là đề xuất (không thí nghiệm); thấy hành động đồng đội; lấy mẫu chứ không lấy max |
| Mesnard et al. ICML 2021 (CCA); Harutyunyan 2019 (HCA) | Value điều kiện theo thông tin tương lai; thông tin hindsight không được chứa hành động của chính agent | **Gần với Mệnh đề 1** (điều kiện để hindsight không lệch) | Single-agent, policy gradient; không có optimism hay max |
| Lệch của HER trong môi trường ngẫu nhiên (vd. 2106.08863) | HER ước lượng quá cao value trong môi trường ngẫu nhiên | Cùng hiện tượng "hindsight trên kết quả gây lệch" | Single-agent, goal-conditioned |
| Information relaxation (Brown, Smith & Sun 2010); Lookahead-Bounded Q (2006.15690) | Cho phép dùng thông tin tương lai để có cận trên, kèm phạt | Cơ sở toán của lệch EVPI và support premium | Không thuộc MARL |

## Mức độ mới của từng đóng góp
1. **Phân loại hindsight cho context/optimism trong DTDE** (b1 EVPI / b2 support premium / b3 expectile), cùng việc xếp loại RAC, DAC, I2Q, MMQ, hysteretic và BQL: **chưa thấy ai làm trong MARL**. Phải trích dẫn các nền tảng: information relaxation, CCA/HCA, lệch của HER. Mới ở mức *tổng hợp và áp dụng*, không mới ở mức công cụ toán.
2. **Định lý tách biệt** (game xổ số): chưa thấy ai làm. Ý "lạc quan bị nhiễu đánh lừa" là folklore (Lenient, FMQ, SOoN), nhưng chưa có phát biểu hình thức cho cả họ I2Q/MMQ/RAC/DAC/BQL/expectile.
3. **TFQ** (max trên x', kỳ vọng trên y'): chưa thấy công bố. Nhưng nó là sự kết hợp hiển nhiên giữa Friend-Q và I2Q, và trùng Friend-Q khi hành động ↔ tác động là một-một. Reviewer sẽ hỏi ngay điều này.
4. **Đối chiếu với BQL**: BQL là đối thủ gần nhất về *mục tiêu* (hội tụ không lệch vận may khi môi trường ngẫu nhiên). Paper phải đặt BQL ở trung tâm phần related work.

## Rủi ro bị đụng
- Nhóm BQL / I2Q (Jiechuan Jiang, Zongqing Lu) có thể ra bản "I2Q cho môi trường ngẫu nhiên có quan sát đồng đội".
- Nhóm DAC/RAC (Chao Li et al.) đang mở rộng context theo timestep. Nếu họ đổi context sang biến không biết trước của đồng đội, phần phân loại sẽ bị đụng.
- Các bản v2 của 2509.24047 chưa được đọc.
