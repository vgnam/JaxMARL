# Khảo sát: MARL phi tập trung hoàn toàn × contextual MDP × học context (2026-12-13)

Năm subagent (ba subagent khảo sát tài liệu, hai subagent soi code) chỉ đọc paper và code. Không có lượt huấn luyện nào.
Báo cáo gốc (tiếng Anh) và nội dung từng file:

- `lit_dtde.md`: MARL phi tập trung: họ lạc quan, I2Q, BQL, MA2QL, DAC, RAC, lý thuyết independent learning.
- `lit_cmdp.md`: contextual / latent / hidden-mode MDP, BAMDP, ad hoc teamwork, điều kiện nhận dạng được.
- `lit_context.md`: CORRO, VariBAD, UNICORN, Dichotomy of Control, ESPER, in-context RL, mô hình hoá đồng đội.
- `audit_cac_hcrac.md`, `audit_ccrac.md`: lỗi và điểm yếu thiết kế trong code.
- `00_context.md`: bối cảnh chung đã đưa cho cả năm subagent.

Mình đã tự kiểm tra lại trong code các phát hiện được đánh dấu ✔.

---

## 1. Ba kết luận lý thuyết mà cả ba nhánh tài liệu cùng chỉ ra

**K1. Không có bữa trưa miễn phí.** Nếu context c_t = f(h_t) là hàm của chính lịch sử trong episode mà GRU đã thấy, thì
argmin_Q E[(y − Q(h,c,a))²] = E[y | h,a]. Context không đổi được điểm hội tụ TD; nhiều nhất nó chỉ làm học nhanh hơn.
Ni et al. (ICML 2022) cho thấy điều này bằng thực nghiệm: một Q hồi quy thông thường thắng các phương pháp belief/context chuyên biệt ở 18/21 tác vụ.
Context chỉ thật sự có tác dụng khi thoả **ít nhất một** điều kiện sau:

- (A) mang thông tin từ **các episode khác**;
- (B) tách replay theo **"thời kỳ" của đồng đội**, như fingerprint;
- (C) có giám sát hindsight hoặc thông tin đặc quyền khi huấn luyện;
- (D) đi qua một **toán tử** mà Q không có context không biểu diễn được: max/expectile/CVaR qua các context, hoặc sample-and-commit (PSRL).

→ CAC và CC-RAC (khi hành động với Q(τ, c_t, a)) không thoả điều kiện nào. Điều này khớp hoàn toàn với ablation K=1 (91.8 so với 91.3) và với bản đối chứng tắt context trên LBF (0.848 > mọi biến thể có context).

**K2. "Max qua các context hindsight" là một toán tử đã biết và nó bị lệch.**
- Nếu c chứa kết cục (bin return của RAC; đặc trưng return + embedding quỹ đạo của HC-RAC; cửa sổ động lực của DAC), thì max_c Q(τ,c,a) là **hindsight optimisation, tức một information relaxation** (Brown–Smith–Sun 2010).
- Độ lệch của nó bằng giá trị của thông tin hoàn hảo về nhiễu môi trường. Độ lệch này **không giảm khi có thêm dữ liệu**; đây là thất bại "You can't count on luck" (Paster et al. 2022) và "Dichotomy of Control" (Yang et al. 2022).
- Nếu mỗi context trong bank có khối lượng ≥ α thì max_c E[Z|τ,a,c] ≤ upper-CVaR_α(Z|τ,a), và bin return của RAC gần đạt dấu bằng. → **RAC ≈ lạc quan upper-CVaR trên return.** Vì vậy baseline "return upper-CVaR" mà cuộc tranh luận trước đã yêu cầu thực chất chứa luôn RAC.
- Toán tử này chỉ đúng khi môi trường gần tất định với đồng đội cho trước. Điều đó giải thích vì sao HC-RAC thắng trên Pursuit nhưng sụp trên MPP (con mồi đi ngẫu nhiên) và trên stochastic climbing.

**K3. Tính nhận dạng được: phải có tính bền (persistence).**
- Biến ẩn quan trọng trong DTDE cùng học thực ra gồm hai phần:
  - **các sự kiện khám phá của đồng đội**: i.i.d. theo bước, *không* nhận dạng được so với nhiễu. Đây là bổ đề twin-games, và về tinh thần là cận dưới latent-MDP của Kwon et al. 2021.
  - **chính sách hay quy ước hiện tại của đồng đội**: bền **qua nhiều episode**. Đây là cấu trúc DP-MDP của LILAC/LILI, nhận dạng được, nhưng GRU bị reset mỗi episode thì không thấy.
- CAC, CCQ-P và CC-RAC đều mô hình hoá một mode bám trong episode, tức là **mô hình hoá nhầm phần**.
- BQL (Jiang & Lu, arXiv 2302.01188) cho thấy có thể *chủ động tạo ra* tính bền bằng một lịch định trước, không cần giao tiếp:
  - mỗi epoch dùng một chính sách khám phá tất định cố định, và mỗi epoch có một buffer riêng;
  - kỳ vọng bên trong mỗi buffer trung bình hoá nhiễu, còn max/expectile *giữa* các buffer lạc quan theo hành vi đồng đội;
  - biến phân hoạch (epoch) là **ngoại sinh đối với kết cục**. Đây chính là tính chất mà bin return của RAC thiếu.

---

## 2. Lỗi và điểm yếu trong code (bản đầy đủ: hai file `audit_*.md`)

### 2.1 RAC / HC-RAC (`baselines/QLearning/rac_rnn.py`)
| # | Vấn đề | Mức | Ghi chú |
|---|---|---|---|
| 1 ✔ | **Teacher của RAC lấy max cả trên các bin return chưa từng xuất hiện.** `bank_valid` luôn bằng 1 (rac:1268, 1413). Với `TWIN_HYPER_HIDDEN: 0` (mọi preset RAC), `w_delta` khởi tạo lecun_normal ≠ 0 (rac:258), còn bin trống không nhận gradient. Các head này ngẫu nhiên và trôi theo trunk. | **giữ nguyên** (theo implement gốc của RAC) | Không sửa: baseline RAC giữ đúng bản gốc. Trên climbing có 3 bin không bao giờ được lấp; trên LBF đầu quá trình học, khoảng 9/10 bin trống. Đây là điểm yếu của chính RAC, có thể nêu khi phân tích RAC. Hệ quả cho HC-RAC: khoảng cách "HC-RAC 35.8 so với RAC 22.9" trên Pursuit có thể một phần đến từ việc HC-RAC chỉ lấy max trên các context đã xuất hiện, chứ không phải từ embedding quỹ đạo. |
| 2 ✔ | Ở chế độ per-agent, **context labeler của HC-RAC dùng chung cho mọi agent**: một encoder, một optimizer, một bank, một softmax InfoNCE chung (rac:1173 ghi "the context labeler stays shared"). | vi phạm DTDE | Kết quả thắng per-agent trên Pursuit được chạy theo cách này. |
| 3 | Teacher chỉ hỏi twin trên các cặp (lịch sử của episode e, context của episode khác) mà twin chưa từng được huấn luyện. Embedding TCL là "dấu vân tay" của episode và chứa cả hành động của chính agent. Negative "outcome-swapped" dạy embedding nhạy với nhiễu môi trường. | thiết kế | Max chọn đúng chỗ ngoại suy sai, tức lạc quan theo vận may. |
| 4 | KL chạy cả trên các hành động không khả dụng (`KL_MASK_UNAVAILABLE: False` ở mọi preset). Trên StagHunt, "catch" chỉ khả dụng khi có con mồi kề bên. | có thể gây nhiễu kết quả | Tạo ra thiên lệch "catch nhiều hơn" không liên quan đến context. Có thể giải thích một phần chiến thắng trên Pursuit. |
| 5 | Return của episode chưa kết thúc được dùng làm nhãn context cho TD của twin (khoảng 20–40% transition trên LBF/SMAX). | thiết kế | Bank đã loại các episode này nhưng TD thì chưa. |
| 6 | Khoảng return bị bão hoà: MPP [−50, 40] trong khi episode no-respawn tốt đạt 76–95; StagHunt [−200, 50] chỉ có 2 bin phủ vùng quan trọng. | cấu hình | |
| 7 | Bank max qua K ước lượng nhiễu là winner's curse. | thiết kế | Sửa: dùng double-twin (chọn context bằng twin A, đánh giá bằng twin B) hoặc dùng quantile mềm. |

### 2.2 CAC (`cac_rnn.py`, `cac_model.py`)
| # | Vấn đề | Mức |
|---|---|---|
| 1 | `CAC_CONTEXT_BALANCE` chia cho \|NLL\|, mà NLL đổi dấu ở chế độ liên tục, nên trọng số tăng vô hạn. Clip gradient sau đó làm gradient TD ≈ 0 (cac_rnn:234-238; ảnh hưởng MPE/robotarium). | bug |
| 2 | Toàn bộ loss context bị mask ở bước terminal (cac_model:155). Trên game ma trận mọi bước đều terminal, nên head của gate không bao giờ được huấn luyện và `CAC_LENIENCY_GATE=outcome` thực chất là leniency hằng. | bug |
| 3 | Marginal dùng chung giữa các context; mỗi context chỉ sở hữu một hệ số tương quan ρ_k. Hiệu ứng "đồng đội hợp tác" là một dịch chuyển của P(r \| h, a), nên context không biểu diễn được. | lý do cấu trúc khiến K=1 ≈ K=3 |
| 4 | `CAC_DOUBLE_Q` mặc định tắt trong khi IQL luôn dùng double-Q; CAC còn huấn luyện trên transition cuối của rollout. | so sánh chưa công bằng |
| 5 | Mối đe doạ về độ mới: **DAC (2509.15519) ≈ CAC + max qua context**, còn copula là phần ablation cho thấy không được dùng. CAC có leniency 0.5 chính là hysteretic Q (expectile). | novelty |

### 2.3 CC-RAC (`D:/JaxMARL/baselines/QLearning/ccrac_rnn.py`)
Không tìm thấy lỗi indexing hay rò rỉ thông tin: c_t chỉ dùng các bước s < t, reset đúng, target dùng mạng target. Vấn đề nằm ở **thiết kế bài toán contrastive**:

| # | Vấn đề | Mức |
|---|---|---|
| 1 ✔ | InfoNCE chỉ có negative do CVAE sinh ra, **không có negative thật từ episode khác** (ccrac:523-603). Nghiệm "mọi transition thật → cùng một vector, mẫu CVAE → chỗ khác" đạt loss ≈ 0 và accuracy 100%. Log cho thấy context sụp: độ phân tán theo batch chỉ 0.03–0.09. **Accuracy đo chất lượng CVAE, không đo thông tin về đồng đội.** | thiết kế (nghiêm trọng) |
| 2 | Khoảng 46% số bước không có đồng đội trong bán kính 3, nên (r, o') tất định; negative khi đó là các transition không thể xảy ra (tỉ lệ trùng lên tới 0.86). | thiết kế |
| 3 | CVAE gần như không bao giờ sinh reward khác: r có trọng số ngang với 18 chiều obs, rồi bị snap về 0 (độ lệch chuẩn của r* gần như bằng 0). Trong khi đó reward là tín hiệu đồng đội chính trên LBF, và là tín hiệu duy nhất trên MPP. | thiết kế |
| 4 | Probe R² được fit trên 16 episode và chấm trên 16 episode, nên con số âm là nhiễu thuần (mô phỏng với tín hiệu rỗng cho −0.1 đến −0.9). | diễn giải sai |
| 5 | Phép thử hoán đổi context: pilot chỉ chạy 160k bước. Hoán đổi **đổi 40% hành động greedy** nhưng không đổi return, nên Q *có* dùng context, chỉ như nhiễu. | diễn giải sai |
| 6 | PRIVATE_EPS: với `PRIVATE_EPS_ANNEAL: 0`, ε trung bình là 0.15 suốt quá trình học so với 0.05 của bản đối chứng. Điều này giải thích mức giảm từ 0.848 xuống 0.730. | so sánh chưa công bằng |
| 7 ✔ | Bản đối chứng tắt context kẹp target TD vào khoảng return của batch (`TWIN_TARGET_CLAMP: True` trong mọi preset ccrac), còn `iql_rnn.py` thì không. Chỉ nên so với bản đối chứng trong cùng file. | so sánh |

---

## 3. Cải tiến cho từng phương pháp

**CAC.** Context không thể cần thiết ở dạng hiện tại (K1). Có hai hướng trung thực:
- (a) Gọi đúng tên phần đang mang lại hiệu quả: GRU + reward trước đó + hysteretic. Khi đó phải so với IQL + prev reward và với hysteretic.
- (b) Cho context sở hữu marginal reward (reward 3 lớp tách riêng −P), dùng mỗi context một head Q và **hành động lạc quan qua các context**. Nhưng làm vậy thì CAC trở thành DAC.

Trước hết nên sửa bug 1–2, bật double-Q và chạy lại ablation K=1.

**HC-RAC.**
1. Giữ nguyên RAC (theo implement gốc). Các sửa đổi chỉ áp dụng cho nhánh HC-RAC.
2. Dùng labeler riêng cho từng agent và mask các hành động không khả dụng trong KL.
3. Chạy thang quy kết trên Pursuit:
   - RAC gốc → HC-RAC chỉ dùng return → HC-RAC đầy đủ → + mask hành động → teacher chỉ dùng context của chính episode.
   - Thêm một biến thể thay twin bằng head quantile-return không context nhưng giữ nguyên KL.
   - Nếu biến thể này vẫn đạt khoảng 35, context không cần thiết.
4. Theo hướng lý thuyết, thay max bằng relaxation có phạt Brown–Smith: max_c[Q − λ(Q − E_c Q)]. λ là núm vặn độ lạc quan có cơ sở: λ = 1 cho IQL, λ = 0 cho RAC.

**CC-RAC.**
1. Thêm negative **thật** từ episode khác (khớp (o, a)).
2. Chỉ cho encoder đọc đặc trưng do đồng đội gây ra: dịch chuyển của đồng đội nhìn thấy được, thức ăn biến mất mà agent không nhặt, và phần reward trừ đi dự đoán từ (o, a) của chính agent. Mask các anchor không có tín hiệu đồng đội.
3. Nếu giữ CVAE: đóng băng nó và cho reward một số hạng likelihood riêng.
4. Thêm phép đo chẩn đoán: một bộ phân loại thật/giả không dùng context. Nếu accuracy của nó ≈ accuracy CORRO, shortcut được xác nhận.
5. Thêm hai đối chứng: **oracle context** (mức độ hoặc kiểu thật của đồng đội) và probe trên ≥ 1000 episode có null xáo trộn nhãn.
6. Cho PRIVATE_EPS cùng ε trung bình với bản đối chứng.

Kể cả sửa hết, K1 vẫn đúng: context theo tiền tố của episode hiện tại không đổi được điểm hội tụ. CC-RAC chỉ có ý nghĩa khi có **đồng đội dị biệt và bền qua episode**, mà đó là một setting khác (ad hoc teamwork) vốn đã đông người làm.

---

## 4. Đề xuất phương pháp mới: **ECO-Q** (Exogenous-Context Optimistic Q-learning)

### 4.1 Động lực (mỗi mắt xích là một kết quả đã có)
1. Lạc quan là cần thiết để thoát relative overgeneralisation. Trong mọi thí nghiệm của bạn, chỉ lạc quan mới đổi được target (leniency sửa được MPP P=1).
2. Lạc quan **không có phân hoạch** (FOQ, CVaR, hysteretic) và lạc quan **qua context định nghĩa bởi kết cục** (RAC, HC-RAC, DAC) đều đuổi theo vận may của môi trường. Đây là K2, và nó khớp với các thất bại đã đo: FOQ trên fully stochastic climbing, HC-RAC/RAC trên MPP.
3. Context tính từ lịch sử trong episode thì vô dụng (K1): CAC, CC-RAC.
4. Muốn tách đồng đội khỏi nhiễu thì cần tính bền (K3), và có thể *tạo ra* tính bền mà không cần giao tiếp, như BQL và MA2QL đã làm.

⇒ Context cần có **đúng ba tính chất**:
- (i) **bền** qua nhiều episode;
- (ii) **ngoại sinh về nhân quả** với nhiễu của episode đang xét;
- (iii) **nhận dạng được hành vi đồng đội**.

Khi đó, toán tử "trung bình bên trong context, lạc quan giữa các context" lạc quan theo đồng đội nhưng trung tính với nhiễu. **Context là bắt buộc theo cấu trúc:** bỏ context thì toán tử rơi về IQL (không lạc quan) hoặc về lạc quan theo kết cục (đuổi theo vận may).

### 4.2 Cơ chế (sửa từ hạ tầng HC-RAC sẵn có)
1. **Pha có lịch định trước** (chung đồng hồ, L episode mỗi pha; cùng giả định với MA2QL/BQL). Đầu mỗi pha, mỗi agent tự bốc riêng một "kiểu khám phá" ξ_i: trên một tập con ngẫu nhiên (tỉ lệ ρ) các quan sát được băm, agent chơi một hành động ngẫu nhiên cố định; phần còn lại theo ε-greedy nhỏ. Hành vi đồng đội nhờ đó **dừng trong suốt pha**. Khám phá chỉ trên một phần trạng thái để tránh lỗi của CCQ-P (lặp mãi hành động bị phạt).
2. **Encoder context cấp pha.** c_φ = Enc(tập transition rút từ *nhiều episode* của pha φ), dùng set encoder có thể đọc cả reward.
   - Huấn luyện contrastive: positive là **hai tập episode rời nhau của cùng một pha**, negative là các pha khác.
   - Nhiễu từng episode và layout khác nhau giữa hai tập positive, nên chỉ phần bền của pha sống sót. Đây là khác biệt cốt lõi so với TCL/CORRO, vốn lấy positive trong cùng một episode.
   - Loại bỏ kiểu khám phá của chính agent bằng một head đối kháng dự đoán ξ_i từ c (gradient reversal, như CSRO).
3. **Twin Q(h, c_φ, a)** được huấn luyện bằng double-Q TD với trung bình thường, nên nhiễu được trung bình hoá bên trong pha. Embedding của các pha được tính lại định kỳ từ buffer để tránh context cũ.
4. **Teacher lạc quan.** Q⁺(h,a) = expectile_τ (hoặc max) qua bank các pha gần đây có đủ dữ liệu, có hai cải tiến:
   - double-twin: chọn φ* bằng twin A, đánh giá bằng twin B;
   - bộ lọc support: chỉ giữ các pha có đủ lượt thăm.
5. **Head hành vi.** Hồi quy bất đối xứng kiểu BQL về Q⁺ (trọng số 1 khi tăng, λ khi giảm) hoặc dùng KL của RAC. Khi thực thi, agent hành động greedy với head này: không cần context, không giao tiếp.

### 4.3 Lý thuyết cần chứng minh (đây là phần đóng góp)
- **T1.** Không có bữa trưa miễn phí (K1). Phần này dễ.
- **T2.** Với context c phụ thuộc nhiễu môi trường, max_c E[y|h,a,c] lệch ít nhất VPI(nhiễu) > 0, và độ lệch không giảm theo dữ liệu. Phản ví dụ: game chỉ có nhiễu tự nhiên, khi đó RAC, HC-RAC, FOQ và hysteretic đều chọn hành động rủi ro.
- **T3.** Nếu c đo được theo kiểu khám phá của pha và mỗi pha có n mẫu cho mỗi (h, a), thì sai số của max qua N pha là O(σ√(log N / n)). Khi đủ đa dạng kiểu khám phá, phương pháp hội tụ về giá trị tối ưu của BQL trong trường hợp bảng.
- Encoder học được vượt trội hơn one-hot theo pha ở chỗ **gộp các pha có hành vi đồng đội giống nhau**. Điều này làm n_eff lớn hơn, nên winner's curse nhỏ hơn.

### 4.4 Thí nghiệm và tiêu chí loại bỏ
- **Thang ablation chứng minh context là cần thiết:**
  - (a) không context (IQL);
  - (b) context = return của episode (kiểu RAC, sẽ đuổi theo nhiễu);
  - (c) context = one-hot theo pha (≈ BQL neural);
  - (d) ECO-Q đầy đủ;
  - (e) oracle: kiểu thật của đồng đội.
- **Benchmark:**
  - game ma trận chỉ có nhiễu tự nhiên (phương pháp phải trung tính với rủi ro);
  - stochastic climbing lặp với hai agent cùng học;
  - MPP no-respawn P=1 (ít nhất phải bằng leniency 0.5);
  - Pursuit p = −1 và −2;
  - LBF/SMAX để kiểm tra không gây hại.
- **Baseline bắt buộc:** IQL + prev reward, hysteretic/LDQN, return upper-CVaR, ε-fingerprint, **BQL neural**, MA2QL, RAC (bản gốc), DAC.
- **Tiêu chí loại bỏ:**
  - nếu (c) one-hot theo pha hoà (d) ở mọi benchmark, phần context *học được* không cần thiết, và paper rút về phần phân tích;
  - nếu BQL neural đã giải được các benchmark ngẫu nhiên, khoảng trống chỉ còn lý thuyết T2/T3.
- **Rủi ro:**
  - reviewer có thể phản đối giả định đồng hồ chung (nhưng MA2QL/BQL đã được chấp nhận với giả định này);
  - khám phá bền có thể làm hại (bài học từ CCQ-P);
  - BQL là mối đe doạ lớn nhất về độ mới.

### 4.5 Hướng dự phòng (vẫn đáng một paper)
"**Khi nào context là cần thiết trong MARL phi tập trung?**"
- T1 + T2 + twin-games, kèm phân tích "RAC ≈ return upper-CVaR / information relaxation".
- Các phát hiện thực nghiệm: phần thắng MPP của CAC đến từ r_{t−1}; context của CC-RAC sụp; RAC (bản gốc) lấy max cả trên bin return trống.
- Một bộ benchmark có nhiễu tự nhiên để phân biệt lạc quan theo đồng đội với lạc quan theo vận may.

---

## 5. Thứ tự việc nên làm
1. Sửa các vấn đề của riêng HC-RAC (labeler per-agent, mask KL); RAC giữ nguyên bản gốc. Sau đó chạy thang quy kết Pursuit. Bước này quyết định HC-RAC còn đáng giữ hay không.
2. Thí nghiệm CPU dạng bảng (E0): game chỉ có nhiễu tự nhiên + stochastic climbing lặp. Các arm: IQL, hysteretic, return-CVaR, RAC dạng bảng, BQL dạng bảng, phase-one-hot, ECO-Q dạng bảng. Bước này cho biết ECO-Q có sống sót hay không, trước khi viết bản JAX.
3. Nếu E0 qua được: cài ECO-Q bằng cách sửa `rac_rnn.py` (labeler cấp pha + khám phá theo pha), rồi chạy MPP P=1 và Pursuit.
