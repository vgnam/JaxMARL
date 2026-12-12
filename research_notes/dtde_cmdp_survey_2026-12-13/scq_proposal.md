# SCQ: Stationarizing-Context Q-learning

*Đề xuất 2026-12-13. Chỉ gồm động lực, phương pháp và phân tích lý thuyết; chưa bàn đến thí nghiệm.*

**Ý tưởng một câu:** với một agent phi tập trung, non-stationarity đến từ chỗ *MDP cục bộ do đồng đội cảm sinh* thay đổi theo quá trình huấn luyện. Nếu agent gắn cho mỗi transition một context là thống kê đủ của MDP cục bộ ấy, ước lượng **chỉ từ các episode trước đó**, thì Q(h, c, a) trở thành nghiệm của một *contextual MDP dừng*. Lời giải không còn bị lệch bởi hỗn hợp replay cũ, và có thể gộp dữ liệu giữa các "thời kỳ" theo đúng metric.

---

## 1. Thiết lập và ký hiệu

- Dec-POMDP hợp tác với reward chung r. Agent i chỉ thấy lịch sử cục bộ $h_t = (o_0, a_0, r_0, \dots, o_t)$ của mình: không có mixer, không giao tiếp, không chia sẻ tham số.
- Ở bước huấn luyện thứ k (gọi là **thời kỳ k**), đồng đội dùng chính sách $\pi^k_{-i}$ (có thể phụ thuộc lịch sử, đã gồm cả khám phá).
- **Kernel cục bộ cảm sinh** của thời kỳ k là
  $$P_k(o_{t+1}, r_t \mid h_t, a_t) = \sum_{s,\,h^{-i}} b_k(s, h^{-i} \mid h_t)\sum_{a_{-i}} \pi^k_{-i}(a_{-i}\mid h^{-i})\, P(s'\mid s,a)\,O_i(o_{t+1}\mid s')\,\mathbb 1[r_t = R(s,a)].$$
  Ở đây $b_k$ là hậu nghiệm về trạng thái và lịch sử đồng đội khi biết $h_t$.
- $M_k = \langle \mathcal H, A_i, P_k\rangle$ là **MDP trên lịch sử** của agent i ở thời kỳ k. Đặt $V_{\max} = R_{\max}/(1-\gamma)$ và $C_\gamma = 2(R_{\max}+\gamma V_{\max})/(1-\gamma)$.

---

## 2. Động lực: non-stationarity ở chỗ nào, và vì sao các cách hiện có chưa đủ

### 2.1 Hai bổ đề nền

**Bổ đề 1 (tương đương giá trị cục bộ).** Với mọi chính sách μ của agent i, phân phối quỹ đạo $(o,a,r)_{0:T}$ dưới (môi trường, $\pi^k_{-i}$, μ) bằng phân phối dưới ($M_k$, μ). Do đó
$$Q^*_i(\cdot\,;\pi^k_{-i}) = Q^*_{M_k}.$$
*Chứng minh.* Khai triển quy tắc chuỗi: $P(o_{0:T}, a_{0:T}, r_{0:T}) = \prod_t \mu(a_t\mid h_t)\,P_k(o_{t+1}, r_t\mid h_t, a_t)$. Return là hàm của quỹ đạo này. ∎

*Hệ quả 1a.* Hai chính sách đồng đội cảm sinh cùng một kernel cục bộ thì **vừa không phân biệt được bằng dữ liệu cục bộ, vừa không liên quan** đến Q của agent i. Vì vậy agent i không cần mô hình hoá đồng đội: chỉ cần nắm được $P_k$. Đây là cơ sở để học context hoàn toàn cục bộ.

**Bổ đề 2 (kernel bất biến với chính sách của chính agent).** $P_k(o', r\mid h, a)$ không phụ thuộc chính sách μ của agent i.
*Chứng minh.* $b_k(s, h^{-i}\mid h_t) = P(h_t, s, h^{-i}) / P(h_t)$. Mọi thừa số $\mu(a_\tau\mid h_\tau)$ xuất hiện ở cả tử và mẫu vì các $a_\tau$ đều nằm trong $h_t$, nên chúng triệt tiêu. ∎

*Hệ quả 2a.* Một mục tiêu học context dạng **dự đoán có điều kiện** $p(o', r\mid h, a, c)$ tự động không thưởng cho việc mã hoá hành vi khám phá của chính agent. CORRO cũng nhắm tới điều này, nhưng phải dùng negative do CVAE sinh. Bản audit đã chỉ ra đó là nguồn gốc của shortcut trong CC-RAC.

### 2.2 IQL với replay hội tụ về một MDP "ma"

Replay chứa transition từ nhiều thời kỳ $k \in \mathcal K$ với trọng số $w_k$. Gọi $d_k$ là phân phối thăm (h, a) ở thời kỳ k.

**Mệnh đề 3 (điểm bất động hỗn hợp).** Toán tử mục tiêu (dạng quần thể) của fitted Q trên replay là
$$\bar T Q(h,a) = \sum_k \omega_k(h,a)\,[T_k Q](h,a), \qquad \omega_k(h,a) = \frac{w_k d_k(h,a)}{\sum_j w_j d_j(h,a)}.$$
$\bar T$ là γ-contraction, nên có điểm bất động duy nhất $\bar Q = Q^*_{\bar M}$, trong đó $\bar M$ có kernel $\bar P = \sum_k \omega_k P_k$. Hơn nữa
$$\|\bar Q - Q^*_{\text{now}}\|_\infty \;\le\; \frac{1}{1-\gamma}\,\max_{h,a}\big|(\bar T - T_{\text{now}})Q^*_{\text{now}}(h,a)\big| \;\le\; C_\gamma\,\max_{h,a}\sum_k \omega_k(h,a)\,\mathrm{TV}\big(P_k, P_{\text{now}}\big)(h,a).$$
*Chứng minh.* $\|\bar Q - Q^*_{\text{now}}\| \le \|\bar T\bar Q - \bar T Q^*_{\text{now}}\| + \|\bar T Q^*_{\text{now}} - T_{\text{now}} Q^*_{\text{now}}\| \le \gamma\|\bar Q - Q^*_{\text{now}}\| + \Delta$. Sau đó dùng $|(T_k - T_{\text{now}})Q| \le 2\,\mathrm{TV}\cdot(R_{\max} + \gamma\|Q\|)$. ∎

**Hệ quả 3a (thế lưỡng nan replay–non-stationarity).** Giả sử kernel trôi với tốc độ $\mathrm{TV}(P_k, P_{k'}) \le \delta |k-k'|$ và buffer phủ A bước cập nhật. Khi đó độ lệch có cỡ $C_\gamma\,\delta A/2$.
- Muốn giảm độ lệch thì phải thu nhỏ buffer, và phương sai tăng theo.
- Đây chính là lý do Foerster et al. (2017) phải tắt replay hoặc dùng fingerprint.
- Độ lệch này **không giảm khi có thêm dữ liệu**, chỉ giảm khi bỏ bớt dữ liệu.

**Ví dụ 3b (lệch hằng số, chọn hành động không phải best response của bất kỳ đồng đội nào).** Payoff của agent i:
- (x, x) = (y, y) = 10;
- (x, y) = (y, x) = −20;
- hành động an toàn z cho 5 với mọi hành động của đồng đội.

Đồng đội vừa chuyển quy ước từ x sang y, và buffer chứa mỗi thời kỳ một nửa. Khi đó $\bar Q(x) = \bar Q(y) = -5 < \bar Q(z) = 5$, nên agent chọn z, trong khi best response hiện tại là y (10). Thêm nữa, việc agent chơi z lại đẩy đồng đội đi về phía z. Đó là **miscoordination do chính hỗn hợp replay gây ra**, không phải do khám phá.

### 2.3 Vì sao các context hiện có không sửa được

**Mệnh đề 4 (context trong episode bất lực).** Nếu $c_t = f(h_t)$ thì $\mathbb E[y\mid h, a, c] = \mathbb E[y\mid h, a]$, nên điểm bất động vẫn là $\bar Q$.
- Điều này áp dụng cho belief HMM của CAC, context tiền tố của CC-RAC, cửa sổ k bước của DAC và cả bản thân GRU.
- Thời kỳ k nói chung không nhận dạng được từ $h_t$: game ma trận có $I(k; h) = 0$, và với episode ngắn hay ít tương tác thì $I(k; h)$ nhỏ.
- Context hữu ích phải mang **thông tin từ episode khác** (điều kiện A/B trong README §1).

**Mệnh đề 5 (context hindsight lệch).** Giả sử context của transition t chứa phần tương lai của chính episode đó: return (RAC) hay embedding quỹ đạo (HC-RAC).
- Khi đó $\mathbb E[y\mid h, a, c] \ne T_k Q(h,a)$: c đã "biết" một phần nhiễu sẽ đến.
- Lúc hành động không có c đó, nên RAC phải dùng max qua bank, tức hindsight optimisation. Độ lệch là giá trị thông tin hoàn hảo về nhiễu môi trường (README §1, K2).
- Như vậy context của RAC xử lý relative overgeneralisation chứ **không xử lý non-stationarity**: return bin trộn mọi thời kỳ có cùng return.

**Fingerprint** (Foerster 2017: ε và chỉ số vòng lặp) là một context ngoại sinh, nhưng metric của nó là *thời gian*:
- nó không gộp được dữ liệu giữa các thời kỳ có kernel giống nhau nhưng cách xa nhau về thời gian (quy ước dao động rồi quay lại, hay các plateau);
- tại "now" nó phải ngoại suy ở biên dữ liệu (Mệnh đề 8 nói rõ hơn).

**Kết luận động lực.** Cần một context có đủ bốn tính chất:
- (i) **ngoại sinh**: tính từ các episode *trước*, không chứa episode hiện tại, để tránh lệch hindsight ở Mệnh đề 5;
- (ii) **liên episode**, để vượt qua Mệnh đề 4;
- (iii) **đủ cho kernel cảm sinh** $P_k$, nhờ Bổ đề 1 nên chỉ cần kernel, không cần chính sách đồng đội;
- (iv) có **metric gần với khoảng cách giữa các kernel**, để gộp dữ liệu đúng chỗ (Mệnh đề 8).

Ngoài ra, Q phải được bootstrap **nhất quán theo thời kỳ**.

---

## 3. Phương pháp SCQ

Khung giống RAC/HC-RAC: Q-twin có context đọc qua hypernetwork. Có ba khác biệt: context là gì, cách bootstrap, và cách hành động.

### 3.1 Context thời kỳ (era context)
1. **Tóm tắt episode.** Với mỗi episode đã kết thúc e của agent i, tính $u_e = \mathrm{Enc}_\psi(\{(o_t, a_t, r_t, o_{t+1})\}_{t\in e})$ bằng một set encoder (MLP theo transition + attention pooling).
2. **Context thời kỳ.** $c_k = \mathrm{Agg}_\psi(\{u_e : e \in \mathcal W_k\})$, với $\mathcal W_k$ là các episode **đã kết thúc trong W bước cập nhật trước k**.
   - Các episode của bước k trở đi bị loại, nên c không bao giờ chứa episode của chính transition đang học.
   - Với nhiều env chạy song song, mọi lane ở cùng bước cập nhật dùng chung chính sách. Vì vậy $\mathcal W_k$ gộp các lane của agent i, và vẫn hoàn toàn cục bộ với agent i.
3. Mỗi transition lưu chỉ số thời kỳ k. Bank thô của các thời kỳ được giữ lại để **tính lại $c_k$ bằng encoder hiện tại** (target encoder cho bootstrap), tránh context cũ theo encoder.

### 3.2 Q-twin nhất quán theo thời kỳ
$$y = r + \gamma\,Q_{\bar\theta}\big(h', c_k, \arg\max_{a'} Q_\theta(h', c_k, a')\big), \qquad \mathcal L_{TD} = \big(Q_\theta(h, c_k, a) - y\big)^2.$$
Điểm then chốt: **cùng một $c_k$ ở cả hai vế**. Mỗi transition được học như một bước của MDP thời kỳ k, không phải của MDP "now" và không phải của hỗn hợp.

### 3.3 Học encoder
$$\mathcal L = \mathcal L_{TD} + \beta\,\mathcal L_{\text{pred}}, \qquad \mathcal L_{\text{pred}} = -\log p_\phi\big(r, \Delta o \mid h, a, c_k\big).$$
- $\mathcal L_{\text{pred}}$ được tính trên transition của các episode thuộc thời kỳ k nhưng **không nằm trong $\mathcal W_k$** (held-out), để c phải tổng quát hoá *kernel* chứ không nhớ episode.
- Gradient TD đi qua c, nên c chỉ cần *value-equivalent* (Grimm et al. 2020): nó chỉ cần giữ lại phần của kernel ảnh hưởng tới backup. $\mathcal L_{\text{pred}}$ đóng vai trò tăng tốc và chống sụp.
- Không cần negative, CVAE hay đối kháng với chính sách của mình: Hệ quả 2a đảm bảo mục tiêu có điều kiện (h, a) bất biến với μ.

### 3.4 Hành động
- Agent hành động bằng $Q_\theta(h, \hat c_{\text{now}}, a)$ với ε-greedy, trong đó $\hat c_{\text{now}} = c_K$ là context tính từ W bước gần nhất.
- Tuỳ chọn **dự báo trôi**: $\hat c = c_K + \eta\,(c_K - c_{K-\Delta})$ hoặc một mô hình $g_\varsigma(c_{K-\Delta:K})$ kiểu LILAC, để hành động theo nơi đồng đội *sắp* tới.
- Khi thực thi sau huấn luyện, đồng đội đã dừng nên context là hằng $c_{\text{final}}$. Không cần giao tiếp và không tốn thêm chi phí.

### 3.5 Quan hệ với RAC, và một mở rộng tuỳ chọn cho relative overgeneralisation
| | RAC | HC-RAC | **SCQ** |
|---|---|---|---|
| Context | return bin của chính episode (hindsight) | return + embedding quỹ đạo của chính episode | tóm tắt các episode *trước*, cấp thời kỳ |
| Giải quyết | relative overgeneralisation (lạc quan) | như RAC | **non-stationarity** |
| Train/act | train với c hindsight, act qua max (không nhất quán) | như RAC | train với $c_k$, act với $c_{\text{now}}$ (nhất quán) |
| Lệch theo nhiễu | có (Mệnh đề 5) | có | không (Định lý 6) |

*Mở rộng tuỳ chọn:* lạc quan qua bank thời kỳ, $Q^+(h,a) = \max_{c\in\mathcal B} Q(h, c, a)$, để chọn "thời kỳ đồng đội tốt nhất" (giống BQL).
- Vì c ngoại sinh nên phép max này không đuổi theo vận may.
- Nhưng nó giả định đồng đội có thể quay lại hành vi cũ.
- Phần này tách khỏi đóng góp chính.

---

## 4. Phân tích lý thuyết

**Giả thiết.**
- (A1) **Đủ (xấp xỉ):** tồn tại ánh xạ G sao cho $\sup_{h,a}\mathrm{TV}(P_k, G(c_k)) \le \varepsilon_{\text{suf}}$.
- (A2) **Ngoại sinh:** khi biết chính sách của thời kỳ, các episode độc lập có điều kiện; $c_k$ chỉ dùng episode trước bước cập nhật của transition.
- (A3) **Trôi chậm:** $\mathrm{TV}(P_k, P_{k'}) \le \delta |k - k'|$ (chỉ dùng trong Mệnh đề 8).

**Định lý 6 (điểm bất động của SCQ).** Xét toán tử ngữ cảnh nhất quán theo thời kỳ $(\mathcal T Q)(h, c, a) = \sum_{k: c_k = c}\omega_k(h,a)\,[T_k Q(\cdot, c, \cdot)](h,a)$.
- (a) Dưới (A2), $\mathbb E[y\mid h, a, c_k] = T_k Q(h, a)$, nên fitted-Q trên replay có toán tử quần thể đúng bằng $\mathcal T$.
- (b) Với mỗi c, $\mathcal T$ là γ-contraction trên lát $Q(\cdot, c, \cdot)$. Dưới (A1) với $\varepsilon_{\text{suf}} = 0$, điểm bất động thoả $Q(\cdot, c_k, \cdot) = Q^*_{M_k}$ cho mọi thời kỳ có trong replay. Nói riêng, $Q(\cdot, c_{\text{now}}, \cdot) = Q^*_{M_{\text{now}}}$ là best response với đồng đội hiện tại (Bổ đề 1), **bất kể buffer lớn đến đâu**.
- (c) Với $\varepsilon_{\text{suf}} > 0$: $\|Q(\cdot, c_{\text{now}}, \cdot) - Q^*_{\text{now}}\|_\infty \le C_\gamma\,\varepsilon_{\text{suf}}$.

*Chứng minh.*
- (a) Theo (A2), $c_k$ độc lập với $(r, o')$ của transition khi biết thời kỳ và (h, a), nên phép điều kiện hoá không làm thay đổi kỳ vọng có điều kiện.
- (b) Mọi thời kỳ chung một context có cùng $P_k$, nên trong lát c, tổng lồi của các $T_k$ chính là một toán tử Bellman duy nhất của $M_k$.
- (c) Áp dụng lập luận của Mệnh đề 3 với $\max\sum\omega\,\mathrm{TV} \le \varepsilon_{\text{suf}}$. ∎

*So sánh trực tiếp:* với IQL, độ lệch ở Mệnh đề 3 là $C_\gamma \sum_k\omega_k\mathrm{TV}(P_k, P_{\text{now}})$. Với SCQ, nó chỉ còn $C_\gamma\varepsilon_{\text{suf}}$ và không phụ thuộc tuổi buffer. **Thế lưỡng nan ở Hệ quả 3a được tháo gỡ:** buffer có thể lớn mà không gây lệch.

**Mệnh đề 7 (context là bắt buộc).** Giả sử $I(k; h) = 0$ (game ma trận) hoặc $c = f(h)$. Khi đó mọi Q không có context ngoại sinh đều hội tụ về $\bar Q$ (Mệnh đề 3–4), còn SCQ hội tụ về $Q^*_{\text{now}}$. Trong Ví dụ 3b, khoảng cách là 5 ở hành động được chọn, và ở mức chính sách là chọn z thay vì y.
⇒ Bỏ context thì SCQ rơi về IQL và **điểm bất động thay đổi thật sự**, không chỉ tốc độ học. Đây là tiêu chí "context cần thiết" ở dạng hình thức.

**Mệnh đề 8 (gộp dữ liệu theo metric kernel, so với recency và fingerprint).** Theo bổ đề mô phỏng, $\|Q^*_k - Q^*_{k'}\|_\infty \le C_\gamma\,\sup\mathrm{TV}(P_k, P_{k'})$, tức $Q^*$ là $C_\gamma$-Lipschitz theo metric kernel $d_P$. Giả sử ước lượng tại $c_{\text{now}}$ gộp các thời kỳ trong quả cầu bán kính ρ (một lớp hàm Lipschitz theo c với $d(c_k, c_{k'}) \asymp d_P$ làm điều này một cách ngầm định). Khi đó
$$\text{err}(\rho) \lesssim C_\gamma\,\rho + \sigma/\sqrt{n_P(\rho)},$$
với $n_P(\rho)$ là số mẫu của các thời kỳ cách "now" không quá ρ theo $d_P$.
- Recency weighting và fingerprint dùng quả cầu *thời gian* tuổi A. Theo (A3), quả cầu này nằm trong quả cầu kernel bán kính δA, nên $n_P(\delta A) \ge n_{\text{time}}(A)$, và cận của SCQ **không bao giờ kém hơn**.
- Bất đẳng thức là chặt khi kernel **quay lại**: quy ước dao động (hiện tượng thường gặp khi các agent cùng học), plateau dài, hoặc đồng đội trở về chính sách cũ sau khi khám phá. IQL tương ứng với bán kính vô hạn: lệch lớn nhất, phương sai nhỏ nhất.
- Vậy ba cách là ba lựa chọn "bandwidth": IQL dùng bandwidth vô hạn, recency/fingerprint dùng bandwidth thời gian, còn SCQ dùng bandwidth theo kernel. Riêng bandwidth kernel là đúng metric, vì nó là metric mà Q* Lipschitz theo.

**Mệnh đề 9 (chọn cửa sổ W).** $c_K$ ước lượng kernel từ W bước cập nhật, mỗi bước có n_u transition.
- Sai số thống kê có cỡ $\sqrt{d/(W n_u)}$, với d là độ phức tạp của lớp kernel.
- Độ trễ có cỡ $\delta W/2$.
- Tổng nhỏ nhất tại $W^* = \big(\sqrt{d/n_u}/\delta\big)^{2/3}$, cho sai số $\propto \delta^{1/3}(d/n_u)^{1/3}$.
- Dự báo trôi bậc một (§3.4) đưa độ trễ từ $O(\delta W)$ về $O(\dot\delta W^2)$ khi quỹ đạo kernel trơn. Khi đó $W^*$ lớn hơn và sai số nhỏ hơn.
- Hệ quả thực hành: W nên giảm khi đồng đội còn thay đổi nhanh (đầu quá trình học, ε lớn) và tăng khi họ hội tụ. Một quy tắc thích nghi theo độ thay đổi đo được $\|c_K - c_{K-\Delta}\|$ có cơ sở từ chính cận này.

**Mệnh đề 10 (bất biến với khám phá của chính mình).** Theo Bổ đề 2, nghiệm tối ưu quần thể của $\mathcal L_{\text{pred}}$ là $p_\phi(\cdot\mid h, a, c_k) = P_k$, và nó không phụ thuộc μ. Do đó mọi thông tin về μ trong c đều không làm giảm $\mathcal L_{\text{pred}}$ ở tối ưu, và có thể bị loại bằng một bottleneck (ví dụ chặn thông tin của c) mà không mất tính đủ.
*Lưu ý trung thực:* tập (h, a) được thăm vẫn phụ thuộc μ, nên khi dung lượng hữu hạn, encoder có thể vô tình mã hoá μ. Bottleneck là cần thiết; nó không phải phép thuật.

**Nhận xét 11 (động học khi mọi agent cùng dùng SCQ).**
- Mỗi agent bám theo best response của mình với kernel hiện tại. Nếu chính sách chung hội tụ, mọi $c_k$ hội tụ, và theo Định lý 6 mỗi Q hội tụ về best response với giới hạn. Điểm dừng vì thế là cân bằng Nash trong lớp chính sách.
- SCQ **không chọn cân bằng**: relative overgeneralisation là bài toán khác, xem mở rộng ở §3.5.
- Cái SCQ loại bỏ là các điểm dừng giả và các vòng miscoordination sinh ra từ hỗn hợp replay (Ví dụ 3b). IQL có thể bị kéo về đó trong giai đoạn chuyển tiếp ngay cả khi điểm cân bằng thật là tốt.
- Một định lý hội tụ hai thang thời gian đầy đủ cần giả định chính sách đồng đội Lipschitz theo số cập nhật (A3) và tỉ lệ học của Q nhanh hơn δ. Phần này để mở.

---

## 5. Giới hạn đã biết (về lý thuyết)
1. **Phép đồng nhất "thời kỳ = bước cập nhật"** cần mọi env lane dùng cùng chính sách tại một bước. Điều này đúng trong JaxMARL, nhưng tốc độ trôi δ thực tế phụ thuộc lịch cập nhật.
2. **(A1) không tự đúng.** Một kernel trên lịch sử là đối tượng vô hạn chiều, còn c hữu hạn chiều. Hiệu quả của SCQ phụ thuộc vào việc phần kernel quan trọng cho giá trị có số chiều thấp hay không; tương đương giá trị giúp ở đây, vì chỉ cần phần ảnh hưởng tới backup.
3. **Nhận dạng được:** một thay đổi của đồng đội không làm đổi $P_k$ tại các (h, a) được thăm thì không phát hiện được. Theo Hệ quả 1a nó cũng không ảnh hưởng tới Q tại các điểm đó, nhưng có thể ảnh hưởng tới Q tại (h, a) hiếm được thăm.
4. **SCQ không giải relative overgeneralisation.** Nó giải non-stationarity; muốn giải cả hai thì phải ghép thêm một toán tử lạc quan (§3.5).
5. **Định vị độ mới.**
   - Gần nhất là fingerprint (Foerster 2017: context ngoại sinh, metric thời gian, không học) và LILAC/LILI (latent liên episode, nhưng với một đối tác cố định hoặc phản ứng, không phải value-based DTDE cùng học).
   - DAC và RAC dùng context trong episode hoặc hindsight, nên rơi vào Mệnh đề 4–5.
   - MA2QL tạo tính dừng bằng cách đóng băng đồng đội, khiến mỗi agent chỉ học khoảng 1/n thời gian; SCQ xử lý non-stationarity mà không đóng băng ai.
   - Bản khảo sát `lit_cmdp.md` (Idea 1) đánh giá hướng này là "moderate". Phần đóng góp mạnh nhất là bộ lý thuyết: Bổ đề 1–2, Mệnh đề 3–5, 7–8.
