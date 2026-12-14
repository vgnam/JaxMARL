# MPP-C: benchmark có va chạm để tách TFQ khỏi Friend-Q

*Tài liệu thiết kế. Phần "Kết quả thử" ở cuối là số đã chạy; mọi phần khác là thiết kế và dự đoán, chưa chạy.*

## 1. TFQ khác Friend-Q ở đâu

Trên MPP-D, TFQ hoà với Friend-Q trên hành động suy ra (28.76 so với 28.17, 16 seed, `experiments/tabular_mpp/`). Lý do nằm ở chính định nghĩa:

- **Cùng một nhãn.** "Friend-Q trên hành động suy ra" suy hành động đồng đội từ Δvị trí và coi bước bị chặn là đứng yên. Nhãn đó chính là tác động x' của TFQ. Hai phương pháp học **cùng một bảng** Q(s, a_i, x').
- **Mọi cách suy hành động từ vị trí đều là một hàm của tác động.** Vì vậy không có luật va chạm nào làm hai bảng này khác nhau.

TFQ chỉ khác Friend-Q ở ba chỗ. Mỗi chỗ ứng với một núm chỉnh của benchmark:

| # | Khác biệt | So với | Núm chỉnh |
|---|---|---|---|
| D1 | **Lấy max trên tập nào.** Friend-Q lấy max trên cả 25 cặp (a', x''). TFQ chỉ lấy max trên các cặp khả thi chung (count gate). Cặp không khả thi không bao giờ được thăm, nên giá trị của nó không bao giờ được dữ liệu sửa. | Friend-Q suy ra | K3 (độ dời giá trị), K1 (mật độ va chạm) |
| D2 | **Chọn cân bằng khi hoà.** Friend-Q không đảm bảo hai agent chọn cùng một tối ưu (Littman 2001 đã nêu). TFQ có quy ước cấu hình. | Cả hai bản Friend-Q | K2 (luật tranh ô đối xứng) |
| D3 | **Gộp nhiều-một.** Nhiều hành động thật cho cùng một tác động. Friend-Q trên hành động thật học 25 ô mỗi trạng thái; TFQ học ít ô hơn. | Friend-Q hành động thật | K1 (bản đồ hẹp) |

Ngoài ra có một chỗ TFQ **thua** Friend-Q hành động thật, và benchmark phải đo cả chỗ này:

| # | Khác biệt | Núm chỉnh |
|---|---|---|
| D4 | **Nhiễu trên di chuyển của đồng đội.** Friend-Q hành động thật lấy kỳ vọng theo nhiễu, nên đúng. TFQ lấy max trên tác động, tức là giả định đồng đội "chọn được" kết quả trượt, nên lệch Δ_sup (Định lý 4(iv)). | K4 (xác suất trượt) |

## 2. Vì sao MPP-D chưa tách được D1

Đo chính xác trên bảng kinematics của MPP-D (script trong phiên làm việc, tính từ `World.config_table`):

| Đại lượng | 4×4 | 5×5 |
|---|---|---|
| Số cấu hình chung phân biệt mỗi trạng thái (trên 25 hành động chung) | 13.4 | 15.8 |
| Cặp (a_i, x') không khả thi, agent 0 | 28.0% | 21.3% |
| Trong đó do tường hoặc ô con mồi (biết được chỉ từ s) | 24.0% | 18.7% |
| Chỉ do va chạm (phụ thuộc a_i), toàn bộ trạng thái | 4.0% | 2.7% |
| Chỉ do va chạm, khi hai predator cách nhau ≤ 2 | 8.2% | 7.8% |
| Trạng thái gần nhau có ít nhất một cặp như vậy, agent 0 / agent 1 | 98% / 41% | 99% / 39% |

Đọc bảng:
- Cặp không khả thi **có nhiều** (hơn một phần tư), và ở vùng gần con mồi, nơi quyết định capture, gần như trạng thái nào cũng có cặp chỉ do va chạm tạo ra.
- Nhưng trên MPP-D chúng **vô hại**: Q khởi tạo bằng 0, return hầu hết dương, nên giá trị 0 của cặp chưa thăm luôn thấp hơn giá trị thật. Phép max không bao giờ chọn chúng.
- Agent 0 có nhiều cặp không khả thi hơn agent 1 vì luật ưu tiên của QTRAN: agent 0 đi trước nên luôn thắng khi tranh ô, do đó không bao giờ thấy "đồng đội vào ô mà tôi cũng vào".

Vậy để D1 lộ ra, cần làm giá trị của cặp chưa thăm **cao hơn** giá trị thật.

## 3. Thiết kế MPP-C

Nền là MPP-D (2 predator, 1 con mồi, luật QTRAN, thêm luật chặn bước vào ô con mồi). Thêm bốn núm chỉnh độc lập. Mặc định của cả bốn trả về đúng MPP-D.

### K1. Bản đồ (`map`): mật độ va chạm và mức gộp

```
open (chuẩn QTRAN/DAC)   door                     ring
. . . . .                . . # . .                . . . . .
. . . . .                . . # . .                . # # # .
. . . . .                . . . . .  <- cửa        . # # # .
. . . . .                . . # . .                . # # # .
. . . . .                . . # . .                . . . . .
```

- **door:** tường dọc chia đôi lưới, cửa rộng một ô. Con mồi đi ngẫu nhiên qua lại hai phòng. Hai predator phải lần lượt qua cửa: tranh ô, chặn nhau, đi nối đuôi.
- **ring:** hành lang vòng rộng một ô (16 ô). Con mồi trong hành lang chỉ có hai ô kề, nên capture bắt buộc là gọng kìm từ hai phía. Hai predator không vượt qua nhau được. Đây là bản đồ có RO mạnh nhất và mức gộp cao nhất: mỗi agent chỉ có khoảng 3 tác động thật trên 5 hành động.

Đại lượng báo cáo cho mỗi bản đồ, tính chính xác như bảng ở §2: tỷ lệ gộp, tỷ lệ cặp không khả thi do tường, tỷ lệ chỉ do va chạm.

### K2. Luật tranh ô (`contest`): chọn cân bằng

- **priority** (QTRAN): agent chỉ số nhỏ thắng. Môi trường tự phá đối xứng.
- **symmetric:** hai predator cùng nhắm một ô thì **cả hai bị chặn**. Khi đó "tôi đi, bạn nhường" và "bạn đi, tôi nhường" có giá trị bằng nhau đúng tuyệt đối. Đây là bài toán chọn cân bằng. Nếu cả hai cùng chọn "tôi đi" thì cả hai bị chặn, trạng thái không đổi, và Friend-Q vẫn tin đồng đội sẽ nhường: có nguy cơ kẹt lặp.

### K3. Độ dời giá trị (`reward_shift`, `q_init`): cặp chưa thăm thành lạc quan

- **`reward_shift = c`:** cộng hằng số c vào reward mỗi bước. Episode có độ dài cố định, nên chính sách tối ưu **không đổi**; chỉ có mọi giá trị dời đi c/(1−γ).
- Với c = −1, mọi giá trị thật đều âm, còn cặp không khả thi giữ nguyên giá trị khởi tạo 0, tức là cao hơn mọi giá trị thật.
- Phép thử: một phương pháp đúng phải **bất biến** với c. ~~TFQ có gate nên bất biến theo cấu trúc. Friend-Q suy ra thì không.~~ **Dự đoán này sai, xem §9:** mọi phương pháp, kể cả IQL, đều sập khi c = −1.
- `q_init` là cùng phép thử nhìn từ phía khởi tạo (dùng cho ablation).

Núm này trong dạng bảng đóng vai thay thế cho **sai số ngoại suy** của mạng neural: với xấp xỉ hàm, giá trị tại cặp chưa từng thấy là tuỳ ý và không điều khiển được bằng khởi tạo.

### K4. Trượt (`slip` = δ): phép thử ngược

- Mỗi bước, với xác suất δ, hành động của một predator bị thay bằng một bước ngẫu nhiên. (F2) bị vi phạm có kiểm soát.
- δ ∈ {0, 0.1, 0.2}.
- Mục đích: đo độ lệch Δ_sup của TFQ so với Friend-Q hành động thật, và kiểm tra chặn của Định lý 4(iv).

### Nhiễu kết quả (đã có trong v4, không mới)
Xác suất capture q < 1 và hành động xổ số. Các núm này tách TFQ khỏi hysteretic, lenient, BQL; chúng không liên quan đến Friend-Q.

## 4. Thang baseline

Từ yếu đến mạnh về thông tin được dùng. Mục đích là cô lập **đúng thành phần nào** tạo khác biệt.

| # | Phương pháp | Biết gì | Vai trò |
|---|---|---|---|
| 1 | Friend-Q hành động thật | Thấy hành động đồng đội (vi phạm ràng buộc quan sát) | Mốc trên về thông tin |
| 2 | Friend-Q suy ra | Vị trí; max trên 25 cặp | Đối thủ chính |
| 3 | Friend-Q suy ra + mặt nạ tường | Thêm: biết đồng đội bị tường/con mồi chặn hướng nào | Bản "mạnh" mà reviewer sẽ đòi |
| 4 | Friend-Q suy ra + khởi tạo bi quan | Q ban đầu = cận dưới | Ablation: cách sửa một dòng trong dạng bảng |
| 5 | **TFQ** (count gate) | Vị trí; gate học từ dữ liệu | Phương pháp |
| 6 | TFQ với F chính xác | Thêm: kinematics đã biết | Mốc trên của gate |
| 7 | TFQ + quy ước cấu hình | Như 5, thêm quy ước | Chỉ cho K2 |
| – | IQL, hysteretic | – | Tham chiếu |

`tabular_mpp.py` đã có các mục 1, 2, 3, 4, 5, 7.

## 5. Dự đoán

| Cấu hình | Friend-Q thật (1) | Friend-Q suy ra (2) | + mặt nạ tường (3) | + bi quan (4) | TFQ (5) |
|---|---|---|---|---|---|
| MPP-D gốc | hoà | hoà (**đã đo**) | hoà | hoà | hoà (**đã đo**) |
| K3: shift = −1 | bất biến (mọi cặp hành động đều thăm được) | **sập** | sai ở vùng gần nhau | hoà TFQ | **bất biến** |
| K1: door, ring (shift 0) | chậm hơn (AUC), cuối cùng hoà | hoà | hoà | hoà | nhanh hơn (1) |
| K1 + K3 | bất biến | sập nặng hơn | sai nhiều hơn (va chạm dày hơn) | hoà TFQ | bất biến |
| K2: symmetric | kẹt lặp ở trạng thái hoà | kẹt lặp | kẹt lặp | kẹt lặp | (5) kẹt lặp; (7) **chưa rõ** |
| K4: slip > 0 | **đúng** | lệch như TFQ | lệch | lệch | **lệch Δ_sup** |

Hai điểm cần nói thẳng:
- **Hàng K3, cột (4):** trong dạng bảng, khởi tạo bi quan nhiều khả năng **hoà TFQ**. Gate và khởi tạo bi quan cùng làm một việc: không cho cặp chưa thăm thắng phép max. Nếu vậy, dạng bảng chỉ minh hoạ cơ chế; khẳng định "gate cần thiết" phải được chứng minh ở bản neural, nơi không có khởi tạo theo từng ô.
- **Hàng K2, cột (7):** trên MPP-D, quy ước với η = 0.05 làm kết quả **tệ đi** (14.05 so với 28.76). Chưa rõ nguyên nhân; chẩn đoán đang chạy (§8). Chưa nên xây K2 trước khi hiểu điều này.

## 6. Đo lường

- **Return greedy theo % tối ưu** (VI horizon hữu hạn; cần mở rộng VI cho K1, K2, K4).
- **AUC** của đường học: hiệu quả mẫu (cho D3).
- **Tỷ lệ bóng ma:** tỷ lệ lần bootstrap và lần chọn hành động mà cặp đạt max có N = 0. Đo trực tiếp D1.
- **Overestimation:** max Q trừ return thực tế, theo trạng thái gần/xa.
- **Bất biến theo shift:** |return(c = 0) − return(c = −1)|.
- **Tỷ lệ tranh ô thất bại** và **tỷ lệ kẹt lặp** (số bước liên tiếp trạng thái predator không đổi do cả hai bị chặn). Đo D2.
- **Độ lệch theo δ:** return(TFQ) − return(Friend-Q thật) theo slip. Đo D4.

## 7. Điều kiện huỷ

1. Nếu (3) hoặc (4) hoà TFQ ở **mọi** cấu hình dạng bảng: gate không phải đóng góp ở dạng bảng. Chuyển khẳng định sang bản neural; nếu ở đó Friend-Q suy ra với mặt nạ khả thi cũng hoà, thì TFQ **là** Friend-Q trên tác động có ràng buộc support, và paper phải gọi đúng tên như vậy.
2. Nếu quy ước (7) không thắng argmax thuần trên K2: bỏ quy ước khỏi phương pháp.
3. Nếu TFQ thua Friend-Q hành động thật quá chặn Định lý 4(iv) trên K4: định lý hoặc cài đặt sai.

## 8. Phản biện dự kiến

- **"Chỉ cần khởi tạo bi quan."** Đúng trong dạng bảng. Trả lời: với xấp xỉ hàm không có khởi tạo theo ô; các cặp không khả thi là **ngoài phân phối vĩnh viễn**, khám phá bao nhiêu cũng không thăm được. Đây là vấn đề hành động ngoài phân phối của offline RL (BCQ, CQL), nhưng xuất hiện trong học online, vì "hành động" mở rộng (a', x'') chứa phần agent không điều khiển được. Count gate là ràng buộc support kiểu BCQ.
- **"Dùng mặt nạ khả thi là xong."** Mặt nạ theo từng agent (tường) không đủ: khả thi do va chạm phụ thuộc a_i (§2). Mặt nạ khả thi **chung** thì chính là TFQ với F chính xác.
- **"Quy ước từ điển đã có từ Boutilier (1996)."** Đúng (theo trí nhớ, chưa kiểm tra lại). Quy ước không nên được trình bày như đóng góp mới.
- **"Friend-Q hành động thật vẫn tốt hơn."** Đúng khi thấy được hành động, và đúng hơn TFQ khi có trượt. TFQ dành cho setting không thấy hành động.

## 9. Kết quả thử (K3 trên MPP-D 4×4, P = 1.0): dự đoán ở §5 sai

16 seed, 20k episode, γ = 0.99, α = 0.1, return đã trừ phần dịch. Tối ưu 34.22.

| | shift 0 | shift −1 |
|---|---|---|
| TFQ (count gate) | 28.76 | −29.94 |
| Friend-Q hành động thật | 28.72 | −26.25 |
| Friend-Q suy ra | 28.17 | −26.93 |
| Friend-Q suy ra + mặt nạ tường | – | −30.66 |
| Friend-Q suy ra + khởi tạo −300 | – | −7.37 |
| hysteretic β = 0.01 | 25.33 | −22.79 |
| IQL | 7.47 | −26.15 |

- **K3 không tách được họ Friend.** IQL và hysteretic không có cặp không khả thi nào mà vẫn sập. Hàng K3 trong bảng §5 sai ở mọi cột.
- **Nguyên nhân thật (đo ở vòng lặp 2, `loop2/atfq_v1.md` mục O3):** với γ = 0.99, mức giá trị là r̄/(1−γ), lớn gấp khoảng 80 lần chênh lệch giữa các lựa chọn (33.55 so với 0.41 khi shift = 0). Bảng khởi tạo 0 cần khoảng 1/(α(1−γ)) = 1000 lần thăm mỗi ô để leo tới mức đó; trong lúc leo, greedy chọn theo số lần thăm. Dịch reward chỉ đổi dấu và độ lớn của hiện tượng này.
- **Hệ quả cho benchmark:** K3 nên bỏ khỏi danh sách núm tách biệt. Thay vào đó, mọi phương pháp cần reward centering (hoặc γ nhỏ hơn) để phép so không bị hiện tượng này chi phối. Các số ở cột "shift 0" cũng chịu ảnh hưởng và cần chạy lại có centering.

## 10. Thứ tự triển khai đề xuất

1. ~~K3 trên MPP-D hiện có.~~ Đã thử, bị bác (§9).
2. Chẩn đoán vì sao quy ước làm kết quả tệ đi (đang chạy với η = 0 và η = 0.005).
3. K1: thêm bản đồ có tường vào `World` và VI; chạy lại thang baseline.
4. K4: thêm slip; so với chặn Định lý 4(iv).
5. K2: chỉ làm sau khi bước 2 có kết luận.
6. Bản neural trên `ModifiedPredatorPrey` với các tham số mới.
