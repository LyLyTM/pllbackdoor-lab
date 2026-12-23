# pllbackdoor-lab

Census exact cho câu hỏi: học nhãn một phần (partial-label learning,
PLL) dễ bị tấn công backdoor tới mức nào khi kẻ tấn công chỉ đầu độc
các mẫu mà tập nhãn ứng viên chứa nhãn đích, và phòng thủ "thêm nhãn
phụ giống nhau vào tập ứng viên của mẫu nghi đầu độc" (label confusion)
thực sự mua được gì, trả giá gì?

Điểm xuất phát là abstract của Wei, Xu, Zhang, Lin, Lyu, Yang & Feng,
*Defending Against Partial-Label Backdoor Attacks via Feature
Regularization and Label Confusion* (arXiv:2612.37313, nộp
22/12/2026): kẻ tấn công chọn lớp đích rồi chỉ đầu độc mẫu có tập ứng
viên chứa lớp đích; khung FRLC gồm loss nhất quán cân bằng (điều hòa
đặc trưng) và thêm vài nhãn phụ giống nhau vào tập ứng viên của mẫu
nghi đầu độc để phá ánh xạ duy nhất mà backdoor khai thác (khẳng định
của tác giả).

Lab này **chỉ đọc abstract**, không tái lập phương pháp, loss hay thực
nghiệm của tác giả. Thay vào đó lab tự định nghĩa mô hình đồ chơi
tường minh và tính exact bằng `Fraction`, thư viện chuẩn thuần:

- `K` lớp; mỗi mẫu có nhãn thật `y` và tập ứng viên `S` chứa `y`, mỗi
  nhãn sai vào `S` độc lập với xác suất `rho`.
- Kẻ tấn công chỉ đầu độc mẫu có `t in S`, `y != t` (nhãn đích không
  bao giờ nằm ngoài tập ứng viên nên giám sát tập ứng viên đơn thuần
  không gắn cờ được).
- Giải mơ hồ nhãn (disambiguation) chọn nhãn trong `S` với xác suất tỉ
  lệ trọng số: nhãn thật trọng số `a` (bằng chứng đặc trưng), nhãn sai
  khác trọng số 1, trigger nhân trọng số nhãn đích với `b`.
- Label confusion: mẫu nghi đầu độc được thêm `m` nhãn phụ trọng số
  `w_aux`; bản "giống nhau" dồn khối lượng vào một lớp, bản "phân
  biệt" rải đều. Phát hiện không hoàn hảo: xác suất bắt `p_det`, báo
  động giả `fpr`.
- Điều hòa đặc trưng mô hình hoá thành co hệ số trigger `b/(1+lambda)`,
  bằng chứng thật co chậm hơn `a/(1+lambda/4)` nhưng vẫn co.

## Phát hiện chính (benchmark 8 bảng, chạy tức thì)

- **Tập ứng viên tự nó chặn trần tỉ lệ đầu độc.** Pool đủ điều kiện là
  `(1 - 1/K)·rho` của toàn bộ dữ liệu: `K=10, rho=0,10` pool chỉ 9%
  nên ngân sách đầu độc 10% là bất khả thi; muốn đầu độc 5% toàn dữ
  liệu phải chạm 55,56% pool (`rho=0,10`) hay 27,78% (`rho=0,20`).
  Ngược lại nhãn đích bị phồng trong giám sát ứng viên ngay cả khi
  sạch: `K=10, rho=0,20`, tỉ lệ thật 10% nhưng `P(t in S) = 28%`.
- **Chọn lọc để lại dấu vết kích thước.** Điều kiện hoá `t in S` (với
  `y != t`) dịch `E|S|` đúng +1; khoảng cách TV giữa phân phối kích
  thước t-trong/t-ngoài là 0,3355 (`K=10, rho=0,20`), 0,2297
  (`K=20, rho=0,20`) — một kiểm toán kích thước tập ứng viên có tín
  hiệu thật, dù yếu dần khi `K` lớn.
- **Trigger phải thắng tổng trọng số còn lại.** `P(chọn đích) = 50%`
  đúng khi `b = a + |S| - 2`; đạt 90% cần `b` gấp 9 lần thế (ví dụ
  `|S|=4, a=2`: `b=4` cho 50%, `b=36` cho 90%). Tập ứng viên càng lớn
  càng là phòng thủ thụ động: `b=8, a=2` cho `P(đích)` 80,00% ở
  `|S|=2` nhưng chỉ 50,00% ở `|S|=8`.
- **Label confusion nâng ngưỡng trigger tuyến tính nhưng hiệu quả
  hyperbol.** Thêm `m` nhãn phụ nâng `b` cần cho 50% đúng `+m`; nhưng
  đẩy `P(đích)` từ 66,67% xuống ≤50%/25%/10% (`|S|=4, a=2, b=8`) cần
  `m = 4/20/68` — mỗi nấc giảm sâu đắt gấp nhiều lần.
- **Nhãn phụ giống nhau tạo một lớp sai trội mới.** Với `m=8`, khối
  lượng phụ 40,00% dồn vào một lớp duy nhất, ngang đúng khối lượng
  đích 40,00% (phòng thủ thay một lớp sai trội bằng một lớp sai trội
  khác); rải thành nhãn phân biệt thì mỗi lớp phụ chỉ 5,00%. Cái giá
  pha loãng trên mẫu sạch bị báo động giả: `P(chọn thật)` 40,00% →
  15,38% (`m=8`) → 2,74% (`m=68`).
- **Báo động giả phải tính theo dân số, không theo từng mẫu.** Hoà
  vốn từng-mẫu cho phép `fpr` tới 0,867 (`p_det=0,8, m=8`), nhưng
  trọng số dân số ở tỉ lệ đầu độc 1%/5%/10% chỉ còn
  0,009/0,046/0,096 — mẫu sạch đông hơn áp đảo nên detector phải rất
  sạch mới đáng dùng.
- **Điều hòa đặc trưng có vùng quá tay.** `lambda=2` đưa `P(đích)`
  66,67% → 44,44% với `P(thật|sạch)` 40,00% → 30,77%; `lambda=8` bằng
  chứng thật `a=0,667 < 1` (thua cả nhãn sai thường) và `P(thật)` còn
  18,18%. Kết hợp vừa phải thắng từng cái mạnh: `lambda=2 + m=4`
  (`p_det=0,8, fpr=0,05`) cho `P(đích)=30,22%`, `P(thật)=30,03%`.
- **Tự huấn luyện biến ngưỡng thành vách basin.** Làm sắc lặp lại
  (log-odds nhân đôi mỗi vòng) có điểm cố định bất ổn tại `q0=1/2`:
  `q0=0,45` sụp còn 0,167 sau 3 vòng, `q0=0,55` bão hoà 0,833. Label
  confusion chỉ cần đẩy `q0` qua 1/2 là đổi hẳn kết cục dài hạn:
  `m=2` (`q0=0,571`) còn 0,909 sau 3 vòng, `m=6` (`q0=0,444`) còn
  0,144, `m=8` còn 0,038 — giá trị của phòng thủ nằm ở việc qua
  ngưỡng, không ở mức giảm tức thời.
- **Kẻ tấn công chọn tập nhỏ thắng đậm nhưng lộ dấu.** Census exact
  (`K=8, rho=1/4`, giải mơ hồ đều, ngân sách 5% dân số `y != t`):
  chọn tập ứng viên nhỏ nhất trước cho `P(chọn đích)` trung bình
  48,16% so với 31,43% chọn ngẫu nhiên và 20,08% chọn tập lớn; nhưng
  TV kích thước so với pool đủ điều kiện là 0,7119 (ngẫu nhiên: 0) —
  hiệu quả và tàng hình đánh đổi trực tiếp qua phân phối kích thước.

## Chạy

```bash
python3 -m unittest discover -s tests   # 25 test
python3 -m benchmarks.bench             # 8 bảng exact
```

## English summary

Exact census lab inspired by the abstract of arXiv:2612.37313
(partial-label backdoor attacks and the FRLC defence). A self-defined
toy model — candidate sets with iid false labels, weighted label
disambiguation, trigger boost, identical-vs-distinct auxiliary labels,
imperfect detection, feature-regularization shrinkage, self-training
sharpening, and an exact census of attacker selection strategies — is
computed with rational arithmetic. Headlines: the candidate set caps
the poison rate at `(1-1/K)·rho`; selection leaves a size footprint
(TV up to 0.34); label confusion raises the required trigger boost
linearly in `m` but suppressing the target is hyperbolic in `m`
(4/20/68 auxiliary labels for 50%/25%/10%); identical auxiliary labels
concentrate into a new dominant wrong class; population-weighted
breakeven false-positive rates are ~20x stricter than per-example ones;
and under self-training the defence only has to push the target share
across the unstable `q0 = 1/2` basin threshold to flip the long-run
outcome. This lab reads only the abstract and does not reproduce the
authors' method or experiments.
