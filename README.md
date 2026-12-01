# Lab N17 · Từ mạng nơ-ron thô đến CNN, rồi làm nó tốt hơn

Một đường thẳng, bốn bước, cùng một bộ dữ liệu MNIST (chữ số viết tay 28×28):

![Bốn bước của lab: mạng thô, CNN, kiểm tra, cải tiến, diffusion tùy chọn](docs/img/path.png)

Mỗi bước bạn viết một đoạn code nhỏ, chạy một lệnh train, và có thêm một dòng số đo trong `results.csv`.
Bạn chọn model bằng tập **val**, chạy **3 seed** cho kết luận cuối, và viết một trang báo cáo có số.

Mọi thứ chạy trên CPU laptop: mạng thô train trong 1 giây, CNN khoảng 10 giây.
Hướng dẫn tương tác (mở bằng trình duyệt, chạy offline): [`guide/index.html`](guide/index.html).

## Bước 0 · Cài đặt (10 phút)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python tests/test_todos.py      # lúc đầu: 6 FAIL, vì bạn chưa viết TODO nào
```

Lần chạy `train.py` đầu tiên tự tải MNIST vào `data/`.

## Bước 1 · Mạng nơ-ron thô (25 phút)

File `tinyarch/raw.py`. Không `nn.Linear`, không optimizer: chỉ tensor và autograd.

| TODO | Bạn viết | Test |
|---|---|---|
| 1a `forward` | duỗi ảnh thành 784 số → `relu(x·W1 + b1)·W2 + b2` | đúng shape (B, 10) và đúng công thức |
| 1b `cross_entropy` | trung bình của −log p(nhãn đúng), dùng `logsumexp` | khớp `F.cross_entropy`; không ra `inf` khi logits lớn |
| 1c `sgd_step` | `w ← w − lr·grad`, rồi xoá grad | một bước trên ví dụ tính tay |

```bash
python tests/test_todos.py                 # 3 test test_1_* phải PASS
python train.py --model raw_mlp            # 2 epoch, vài giây
python train.py --model raw_mlp --seed 1   # rồi --seed 2: ba seed để có trung bình ± độ lệch chuẩn
```

Vòng train nằm trong `train.py` (hàm `train_raw`): forward → loss → `backward()` → `sgd_step`. Đọc nó:
bốn dòng đó là toàn bộ việc "học".

## Bước 2 · CNN và kiểm tra nó (30 phút)

![conv = unfold + nhân ma trận: một ô 3×3 thành một cột, cùng một kernel nhân với mọi cột](docs/img/conv_unfold.png)

File `tinyarch/conv.py`. TODO-2 `conv2d`: dùng `F.unfold` cắt ảnh thành các ô 3×3, rồi nhân **cùng một**
kernel với mọi ô (đó là weight sharing). Cẩn thận: bias có shape (C_out,), phải thành (C_out, 1) để cộng vào
(B, C_out, L). Class `CNN` đã ráp sẵn từ conv của bạn:
conv 3×3 → ReLU → pool → conv 3×3 → ReLU → pool → flatten → 10 lớp. 9,098 tham số, ít hơn mạng thô (50,890)
khoảng 5.6 lần.

```bash
python tests/test_todos.py                 # test_2_* PASS
python train.py --model cnn --seed 0       # rồi --seed 1, --seed 2
python train.py --model raw_mlp --permute  # shuffle test
python train.py --model cnn --permute
python summary.py                          # bảng tóm tắt
```

Mỗi lần chạy ghi một dòng vào `results.csv`: `val_acc`, `val_shift4` (val khi chữ số dịch phải 4 pixel), `test_acc`,
`shift2_acc` / `shift4_acc` (như trên nhưng trên tập test, chỉ để báo cáo), `p50_ms` / `p95_ms` (latency batch 1 trên CPU), `params`, `train_s`.

![Cùng một chữ số: ảnh gốc, dịch phải 4 pixel, và xáo pixel theo một hoán vị cố định](docs/img/tests.png)

Kiểm tra CNN bằng ba câu hỏi:
1. **Ít tham số hơn, có tốt hơn không?** So `raw_mlp` với `cnn` ở `val_acc` và `params`.
2. **Xáo pixel** (`--permute`: mọi ảnh xáo theo cùng một hoán vị cố định). Model nào mất nhiều hơn? Vì sao?
3. **Dịch chữ số** 4 pixel (`val_shift4`): CNN giữ được bao nhiêu? Đây là điểm yếu bạn sẽ sửa ở Bước 3.

## Bước 3 · Cải tiến: đổi một núm, hoặc đổi kiến trúc (45 phút)

Mục tiêu: robot đọc chữ số trên biển báo, và chữ số không phải lúc nào cũng nằm giữa khung hình.
**Tăng `val_shift4`, mà `val_acc` không tụt quá 0.5 điểm so với CNN gốc.** Chọn bằng tập val; `shift4_acc` trên test chỉ
để báo cáo. Khi thử (seed 0), so với CNN gốc seed 0: cùng seed là cùng tập val. Kết luận cuối so trung bình 3 seed.

Trước hết viết TODO-3 `random_shift` trong `tinyarch/data.py` (augmentation: dịch mỗi ảnh train một khoảng
ngẫu nhiên). Sau đó thử, **mỗi lần đổi một thứ**, theo một trong hai hướng.

![random_shift: mỗi ảnh train dịch một khoảng ngẫu nhiên, phần lộ ra tô màu nền](docs/img/augment.png)

**Hướng A · giữ CNN, đổi một núm** (so với cấu hình gốc `w8-flatten`):

| Núm | Lệnh | Ý tưởng |
|---|---|---|
| augmentation | `--augment 2` | cho model thấy chữ số lệch ngay lúc train (TODO-3); dùng được cho mọi model |
| head | `--head gap` | lấy trung bình toàn ảnh thay vì flatten: quên vị trí. Xem cột params trước khi kết luận! |
| BatchNorm | `--bn` | chuẩn hoá sau mỗi conv |
| rộng hơn | `--width 16` | gấp đôi số kênh (đếm lại tham số!) |
| train lâu hơn | `--epochs 4` | gấp đôi thời gian train |
| dropout | `--dropout 0.2` | tắt ngẫu nhiên một phần đặc trưng lúc train |

**Hướng B · đổi kiến trúc** (các họ của bài giảng, cùng cỡ 13k–25k tham số):

![Cùng một ảnh, bốn cách đọc: MLP duỗi thành hàng, CNN trượt ô 3×3, RNN/LSTM/Mamba đọc từng hàng, ViT chia patch 4×4](docs/img/how_models_read.png)


| Model | Đọc ảnh thế nào | Cần viết | Phần bài giảng |
|---|---|---|---|
| `rnn`, `lstm`, `gru` | 28 hàng, mỗi bước một hàng 28 pixel; trả lời sau hàng cuối | không | 03 |
| `cnn_attn` | conv stem → 7×7 = 49 vị trí → 1 block self-attention | TODO-A `attention()` | 04 |
| `vit` | patch 4×4 → 49 token, 2 block, không conv | TODO-A `attention()` | 05 |
| `mamba` | 28 hàng, 2 block selective scan; chậm (vòng lặp Python), thử `--seeds 0` trước | TODO-M `selective_scan()` | 06 |

TODO-A nằm ở `tinyarch/attention.py`, TODO-M ở `tinyarch/mamba.py`; kiểm tra bằng `python tests/test_extra.py`.

```bash
python train.py --model cnn --augment 2
python train.py --model lstm                       # hoặc: python run_all.py --models rnn lstm gru --seeds 0
python train.py --model lstm --augment 2           # kiến trúc mới + augmentation = đổi hai thứ: chạy sau khi đã đo từng thứ
python summary.py
```

Thử ít nhất 3 thay đổi (seed 0), trong đó **ít nhất một kiến trúc khác CNN**. Chọn cái tốt nhất **theo val**, có thể ghép
2 thay đổi đã thắng (ví dụ `--augment 2 --width 16`, hoặc `--model lstm --augment 2`), rồi chạy nó thêm `--seed 1` và
`--seed 2`. Chênh nhau ít hơn độ lệch chuẩn giữa các seed thì chưa nói được cái nào hơn. So kiến trúc nhớ nhìn cả
`params`, `p95_ms` và `train_s`, không chỉ accuracy.

## Bước 4 · Diffusion (tùy chọn, điểm cộng)

Cùng U-Net tí hon học **sinh** chữ số thay vì đọc chúng. Viết TODO-D1 `q_sample()` và TODO-D2 `diffusion_loss()` trong
`tinyarch/diffusion.py` (test: `tests/test_extra.py`), rồi:

```bash
python diffuse.py --epochs 3      # GPU laptop ~2 phút; CPU ~9 phút (hoặc --n-train 20000) → samples_200/20/5.png, diffusion.csv
```

![Ảnh sinh bởi U-Net tí hon ở 200, 20 và 5 lần gọi mạng](docs/img/diffusion.png)

So ảnh và thời gian ở 200 / 20 / 5 lần gọi mạng: thời gian sinh ảnh tỉ lệ với số lần gọi. Ảnh trên là một lần chạy mẫu;
ảnh của bạn sẽ khác.

## Nộp

`results.csv` + một trang báo cáo (`report.md`). Trước khi nộp, chạy `python verify.py --rerun 2`: in PASS / FAIL từng
mục và train lại 2 dòng ngẫu nhiên để chắc CSV khớp code (giảng viên chạy đúng lệnh này). Lỡ chạy một lệnh hai lần:
mở `results.csv` và xoá dòng thừa.

Báo cáo trả lời, mỗi câu **có số từ CSV của bạn** (trung bình ± độ lệch chuẩn khi có 3 seed):
1. Mạng thô vs CNN: accuracy và số tham số. Vì sao CNN ít tham số hơn mà vẫn tốt?
2. Shuffle test: model nào mất nhiều hơn, và điều đó nói gì về giả định của CNN?
3. Bước 3: bảng các thay đổi đã thử (`val_acc`, `val_shift4`, params, p95_ms, train_s). Thay đổi nào giúp chịu dịch, đổi lại
   mất gì? Kiến trúc khác CNN (RNN/LSTM/attention/Mamba) thắng hay thua CNN ở đây, và vì sao?
4. Đề xuất: cấu hình bạn chọn cho robot, với số đo 3 seed, và một rủi ro còn lại.

## Chấm điểm

| Điểm | Nội dung |
|---|---|
| 30 | TODO-1a/b/c, TODO-2, TODO-3 qua `tests/test_todos.py` |
| 15 | `results.csv` đủ các mục `verify.py` kiểm tra, do code của bạn sinh ra |
| 15 | Bước 3 làm đúng cách: mỗi dòng đổi một thứ, có ít nhất một kiến trúc khác CNN, chọn bằng val, cấu hình chọn có 3 seed |
| 40 | báo cáo: bốn câu, có số, có đề xuất và rủi ro |
| +10 | Bước 4 (tùy chọn) |
| trần 60 | chọn cấu hình theo `test_acc`, hoặc một dòng CSV chạy lại không khớp |

## Quy tắc

- So sánh và chọn bằng **`val_acc`**; `test_acc` chỉ để báo cáo cuối.
- `results.csv` phải do chính code của bạn sinh ra (giảng viên chạy lại một dòng bất kỳ).
- Mọi lần chạy cùng `--n-train` (mặc định: toàn bộ 55,000 ảnh). Máy chậm: cả lớp dùng `--n-train 20000`.
