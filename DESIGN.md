## 1. Nguyên tắc

| Hình trong icon | Ý nghĩa | Dùng trong UI |
|---|---|---|
| Khung ngắm 4 góc | Vùng làm việc, vật được quét | Vùng thả ảnh, vùng chọn trong viewport, trạng thái trống |
| Marker ArUco | Đo đạc, tỉ lệ thật, độ chính xác | Marker ID, dữ liệu hiệu chỉnh, số đo |
| Tia quét lime | Đang xử lý, tiến độ, trạng thái đang chạy | Tiến độ job, vùng đang quét |
| Nét liền / nét gạch | Đã quét / chưa quét | Bước xong / bước chờ, mesh đã dựng / chưa dựng |

- **Tỉ lệ màu:** 60% trung tính (Ink, trắng), 30% Scan Blue, tối đa 10% cho Lime và Coral cộng lại.
- **Lime chỉ dùng trên nền xanh hoặc nền tối.** Không bao giờ đặt lime trên nền sáng.
- **Một màu hành động** là Scan Blue. Lime là tín hiệu, không phải nút bấm.

---

## 2. Màu cốt lõi

| Tên | Hex | HSL | Vai trò |
|---|---|---|---|
| **Scan Blue** | `#2349F0` | `229 87% 54%` | Nền icon, hành động chính, link, focus |
| **Paper White** | `#FFFFFF` | `0 0% 100%` | Khung ngắm, marker, bề mặt card |
| **Scan Lime** | `#C8FF3E` | `77 100% 62%` | Tia quét, tiến độ, đang chạy, đã quét |
| **Signal Coral** | `#FF7A59` | `12 100% 67%` | Marker ID / góc 0, trục X, cảnh báo nhẹ |
| **Ink** | `#141821` | `222 25% 10%` | Chữ chính, bề mặt tối |

---

## 3. Thang màu

Các thang được dựng trong không gian màu OKLCH và giữ hue của màu gốc. Ink là xám pha một chút hue xanh (266°). Màu gốc in **đậm**.

| Bậc | Blue | Lime | Coral | Ink |
|---|---|---|---|---|
| 50 | `#F3F7FF` | `#F4FFE4` | `#FFF4F1` | `#F8FAFF` |
| 100 | `#E2EBFF` | `#E5FFBB` | `#FFE4DE` | `#F0F3FC` |
| 200 | `#C8D9FF` | `#D1FF73` | `#FFC9BB` | `#E2E6EF` |
| 300 | `#A0BCFF` | **`#C8FF3E`** | `#FFA28A` | `#D0D4DC` |
| 400 | `#7199FF` | `#B2E23B` | **`#FF7A59`** | `#9EA1A9` |
| 500 | `#4372FF` | `#9CC637` | `#CF6045` | `#71747C` |
| 600 | **`#2349F0`** | `#7FA031` | `#AC4E37` | `#515560` |
| 700 | `#1937CE` | `#637C2A` | `#8B3D29` | `#3B404A` |
| 800 | `#142D94` | `#4B5D23` | `#6C2C1C` | `#252932` |
| 900 | `#0B1E67` | `#36431C` | `#511E11` | `#141821` |
| 950 | `#040F3E` | `#222A15` | `#350F06` | `#0A0D15` |

**Red** (chỉ dùng cho lỗi):

| 50 | 100 | 400 | 500 | 600 | 700 | 950 |
|---|---|---|---|---|---|---|
| `#FFF2F0` | `#FFE2DF` | `#EF6661` | `#EA3C3F` | `#CC272E` | `#A92227` | `#310D0C` |

---

## 4. Token ngữ nghĩa (CSS, định dạng shadcn)

```css
@layer base {
  :root {
    --background: 223 100% 99%;          /* ink-50   #F8FAFF */
    --foreground: 222 25% 10%;           /* ink-900  #141821 */
    --card: 0 0% 100%;
    --card-foreground: 222 25% 10%;
    --popover: 0 0% 100%;
    --popover-foreground: 222 25% 10%;

    --primary: 229 87% 54%;              /* blue-600 #2349F0 */
    --primary-foreground: 0 0% 100%;
    --secondary: 220 100% 98%;           /* blue-50  #F3F7FF */
    --secondary-foreground: 228 76% 33%; /* blue-800 #142D94 */
    --accent: 221 100% 94%;              /* blue-100 #E2EBFF */
    --accent-foreground: 228 76% 33%;
    --muted: 225 67% 96%;                /* ink-100  #F0F3FC */
    --muted-foreground: 224 8% 35%;      /* ink-600  #515560 */

    --destructive: 357 68% 48%;          /* red-600  #CC272E */
    --destructive-foreground: 0 0% 100%;
    --destructive-muted: 8 100% 97%;     /* red-50   #FFF2F0 */

    --border: 222 29% 91%;               /* ink-200  #E2E6EF */
    --input: 222 6% 58%;                 /* #8E929B, 3.12:1 trên trắng */
    --ring: 229 87% 54%;
    --radius: 8px;

    --scan: 77 100% 62%;                 /* lime-300 #C8FF3E */
    --scan-foreground: 224 35% 6%;       /* ink-950  #0A0D15 */
    --signal: 12 100% 67%;               /* coral-400 #FF7A59 */
    --signal-foreground: 224 35% 6%;
    --success: 79 45% 25%;               /* lime-800 #4B5D23 */
    --success-muted: 84 100% 95%;        /* lime-50  #F4FFE4 */
    --warning: 12 54% 35%;               /* coral-700 #8B3D29 */
    --warning-muted: 13 100% 97%;        /* coral-50 #FFF4F1 */
    --viewport: 224 35% 6%;              /* ink-950, nền viewport 3D */
  }

  .dark {
    --background: 224 35% 6%;            /* ink-950 */
    --foreground: 223 100% 99%;          /* ink-50 */
    --card: 222 25% 10%;                 /* ink-900 */
    --card-foreground: 223 100% 99%;
    --popover: 222 25% 10%;
    --popover-foreground: 223 100% 99%;

    --primary: 223 100% 72%;             /* blue-400 #7199FF */
    --primary-foreground: 224 35% 6%;
    --secondary: 222 15% 17%;            /* ink-800 */
    --secondary-foreground: 223 100% 99%;
    --accent: 228 81% 22%;               /* blue-900 #0B1E67 */
    --accent-foreground: 221 100% 89%;   /* blue-200 #C8D9FF */
    --muted: 222 15% 17%;
    --muted-foreground: 224 6% 64%;      /* ink-400 #9EA1A9 */

    --destructive: 2 82% 66%;            /* red-400 #EF6661 */
    --destructive-foreground: 224 35% 6%;
    --destructive-muted: 2 61% 12%;      /* red-950 #310D0C */

    --border: 222 15% 17%;               /* ink-800 */
    --input: 220 7% 41%;                 /* #60656F, 3.03:1 trên ink-900 */
    --ring: 223 100% 72%;

    --success: 77 100% 62%;              /* lime-300 làm chữ trên nền tối */
    --success-muted: 83 33% 12%;         /* lime-950 #222A15 */
    --warning: 12 100% 77%;              /* coral-300 #FFA28A */
    --warning-muted: 11 80% 12%;         /* coral-950 #350F06 */
  }
}
```

---

## 5. Tailwind (`theme.extend`)

```js
colors: {
  border: "hsl(var(--border))",
  input: "hsl(var(--input))",
  ring: "hsl(var(--ring))",
  background: "hsl(var(--background))",
  foreground: "hsl(var(--foreground))",
  primary: { DEFAULT: "hsl(var(--primary))", foreground: "hsl(var(--primary-foreground))" },
  secondary: { DEFAULT: "hsl(var(--secondary))", foreground: "hsl(var(--secondary-foregrou
  accent: { DEFAULT: "hsl(var(--accent))", foreground: "hsl(var(--accent-foreground))" },
  muted: { DEFAULT: "hsl(var(--muted))", foreground: "hsl(var(--muted-foreground))" },
  destructive: { DEFAULT: "hsl(var(--destructive))", foreground: "hsl(var(--destructive-foreground))", muted: "hsl(var(--destructive-muted))" },
  card: { DEFAULT: "hsl(var(--card))", foreground: "hsl(var(--card-foreground))" },
  popover: { DEFAULT: "hsl(var(--popover))", foreground: "hsl(var(--popover-foreground))" },
  scan: { DEFAULT: "hsl(var(--scan))", foreground: "hsl(var(--scan-foreground))" },
  signal: { DEFAULT: "hsl(var(--signal))", foreground: "hsl(var(--signal-foreground))" },
  success: { DEFAULT: "hsl(var(--success))", muted: "hsl(var(--success-muted))" },
  warning: { DEFAULT: "hsl(var(--warning))", muted: "hsl(var(--warning-muted))" },
  viewport: "hsl(var(--viewport))",
  brand: {
    blue:  { 50: "#F3F7FF", 100: "#E2EBFF", 200: "#C8D9FF", 300: "#A0BCFF", 400: "#7199FF", 500: "#4372FF", 600: "#2349F0", 700: "#1937CE", 800: "#142D94", 900: "#0B1E67", 950: "#040F3E" },
    lime:  { 50: "#F4FFE4", 100: "#E5FFBB", 200: "#D1FF73", 300: "#C8FF3E", 400: "#B2E23B", 500: "#9CC637", 600: "#7FA031", 700: "#637C2A", 800: "#4B5D23", 900: "#36431C", 950: "#222A15" },
    coral: { 50: "#FFF4F1", 100: "#FFE4DE", 200: "#FFC9BB", 300: "#FFA28A", 400: "#FF7A59"C4E37", 700: "#8B3D29", 800: "#6C2C1C", 900: "#511E11", 950: "#350F06" },
    ink:   { 50: "#F8FAFF", 100: "#F0F3FC", 200: "#E2E6EF", 300: "#D0D4DC", 400: "#9EA1A9", 500: "#71747C", 600: "#515560", 700: "#3B404A", 800: "#252932", 900: "#141821", 950: "#0A0D15" },
    red:   { 50: "#FFF2F0", 100: "#FFE2DF", 400: "#EF6661", 500: "#EA3C3F", 600: "#CC272E", 700: "#A92227", 950: "#310D0C" },
  },
},
fontFamily: {
  display: ['"Space Grotesk"', "Inter", "system-ui", "sans-serif"],
  sans: ["Inter", "-apple-system", "BlinkMacSystemFont", '"Segoe UI"', "Arial", "sans-serif"],
  mono: ['"JetBrains Mono"', "ui-monospace", "SFMono-Regular", "monospace"],
},
borderRadius: { sm: "6px", md: "8px", lg: "12px", xl: "16px", icon: "22%" },
```

Bật dark mode bằng class: `darkMode: ["class"]`, gắn class `.dark` lên `<html>`.

---

## 6. Quy tắc dùng màu

**Nên:**
- Chữ trên nền Scan Blue luôn là trắng.
- Lime chỉ đặt trên `blue-600` (5.43:1) hoặc `ink-900`/`ink-950` (≥15:1).
- Dùng Coral cho marker ID, góc 0 của marker, trục X và cảnh báo nhẹ.
- Lỗi luôn dùng Red, không dùng Coral.
- Chữ phụ trên nền trắng tối thiểu là `ink-500` (4.68:1).
- Chữ "thành công" trên nền sáng dùng `lime-800`.

**Không:**
- Không dùng lime trên nền trắng hoặc nền sáng (chỉ 1.18:1).
- Không dùng `coral-400` làm chữ trên nền trắng (2.57:1).
- Không dùng nhiều hơn một màu nhấn trong cùng một khối (lime hoặc coral, không cả hai).
- Không dùng gradient ngoài vệt sáng phía trên tia quét (lime, độ mờ 0 → 42%).

---

## 7. Tương phản (WCAG 2.x)

Ngưỡng: chữ thường cần ≥ 4.5, chữ lớn và thành phần UI cần ≥ 3.0.

| Cặp (chữ / nền) | Tỉ lệ | Kết quả |
|---|---|---|
| ink-900 / white | 17.76 | ✓ |
| ink-600 / white | 7.45 | ✓ |
| ink-600 / ink-100 | 6.72 | ✓ |
| ink-500 / white | 4.68 | ✓ AA |
| white / blue-600 | 6.40 | ✓ |
| blue-700 / blue-50 | 7.89 | ✓ |
| ink-950 / lime-300 | 16.49 | ✓ |
| lime-300 / blue-600 (icon) | 5.43 | ✓ |
| lime-800 / lime-50 | 7.02 | ✓ |
| coral-700 / coral-50 | 6.96 | ✓ |
| white / red-600 | 5.39 | ✓ |
| red-700 / red-50 | 6.52 | ✓ |
| viền input `#8E929B` / white | 3.12 | ✓ UI |
| lime-300 / white | 1.18 | ✗ cấm |
| coral-400 / white | 2.57 | ✗ cấm làm chữ |
| **Dark:** ink-50 / ink-950 | 18.60 | ✓ |
| ink-400 / ink-900 | 6.87 | ✓ |
| ink-400 / ink-800 | 5.63 | ✓ |
| ink-950 / blue-400 | 7.12 | ✓ |
| blue-400 / ink-900 (link) | 6.51 | ✓ |
| lime-300 / ink-900 | 15.08 | ✓ |
| coral-400 / ink-900 | 6.92 | ✓ |
| ink-950 / red-400 | 6.24 | ✓ |
| viền input `#60656F` / ink-900 | 3.03 | ✓ UI |

---

## 8. Typography

| Vai trò | Font | Weight | Dùng cho |
|---|---|---|---|
| Display | Space Grotesk | 500, 600 | Tiêu đề, số lớn |
| UI | Inter | 400, 500, 600 | Toàn bộ giao diện |
| Data | JetBrains Mono | 400, 500 | mm, toạ độ, marker ID, job ID |

Cả 3 font đều có subset tiếng Việt trên Google Fonts.

```html
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&family=Space+Grotesk:wght@500;600&display=swap" rel="stylesheet">
```

| Token | Size / line-height | Weight | Font | Ghi chú |
|---|---|---|---|---|
| display | 48 / 1.05 | 600 | Space Grotesk | tracking −0.02em |
| h1 | 30 / 1.2 | 600 | Space Grotesk | tracking −0.02em |
| h2 | 24 / 1.25 | 600 | Space Grotesk | |
| h3 | 19 / 1.3 | 600 | Inter | |
| body | 15 / 1.55 | 400 | Inter | cỡ chữ mặc định của app |
| small | 13 / 1.45 | 400 | Inter | |
| eyebrow | 12 / 1.4 | 500 | Inter | IN HOA, tracking 0.08em |
| data | 13 / 1.45 | 400 | JetBrains Mono | `font-variant-numeric: tabular-nums` |

Số đo luôn kèm đơn vị, có khoảng trắng: `30 mm`, `0.42 px`.

---

## 9. Khoảng cách, bo góc, nét, đổ bóng, chuyển động

- **Spacing** (bước 4px): `4 · 8 · 12 · 16 · 24 · 32 · 48 · 64`
- **Bo góc:**
  - 6px: badge, chip
  - 8px: button, input
  - 12px: card
  - 16px: dialog, panel
  - 22%: chỉ dùng cho app icon (rx 112/512)
- **Nét** (suy từ icon):
  - Khung ngắm dày bằng 4.3% kích thước khối, đầu nét tròn.
  - Tia quét dày bằng 2.5% kích thước khối.
  - Trong UI: viền 1px, focus ring 2px với offset 2px, khung ngắm 2px (khối ≤ 32px) hoặc 3
- **Đổ bóng** (ưu tiên giao diện phẳng):
  - `shadow-sm: 0 1px 2px rgb(10 13 21 / .06)`
  - `shadow-md: 0 8px 24px rgb(10 13 21 / .12)`, chỉ cho popover và dialog.
  - Dark mode dùng viền `ink-800`, không dùng bóng.
- **Chuyển động:**
  - Hover 120ms, panel 200ms, easing `cubic-bezier(.2, .8, .2, 1)`.
  - Tia quét chạy 1.8s, `linear`.
  - Luôn tôn trọng `prefers-reduced-motion`.

---

| Token | Size / line-height | Weight | Font | Ghi chú |
|---|---|---|---|---|
| display | 48 / 1.05 | 600 | Space Grotesk | tracking −0.02em |
| h1 | 30 / 1.2 | 600 | Space Grotesk | tracking −0.02em |
| h2 | 24 / 1.25 | 600 | Space Grotesk | |
| h3 | 19 / 1.3 | 600 | Inter | |
| body | 15 / 1.55 | 400 | Inter | cỡ chữ mặc định của app |
| small | 13 / 1.45 | 400 | Inter | |
| eyebrow | 12 / 1.4 | 500 | Inter | IN HOA, tracking 0.08em |
| data | 13 / 1.45 | 400 | JetBrains Mono | `font-variant-numeric: tabular-nums` |

Số đo luôn kèm đơn vị, có khoảng trắng: `30 mm`, `0.42 px`.

---

## 9. Khoảng cách, bo góc, nét, đổ bóng, chuyển động

- **Spacing** (bước 4px): `4 · 8 · 12 · 16 · 24 · 32 · 48 · 64`
- **Bo góc:**
  - 6px: badge, chip
  - 8px: button, input
  - 12px: card
  - 16px: dialog, panel
  - 22%: chỉ dùng cho app icon (rx 112/512)
- **Nét** (suy từ icon):
  - Khung ngắm dày bằng 4.3% kích thước khối, đầu nét tròn.
  - Tia quét dày bằng 2.5% kích thước khối.
  - Trong UI: viền 1px, focus ring 2px với offset 2px, khung ngắm 2px (khối ≤ 32px) hoặc 3px (khối ≥ 64px).
- **Đổ bóng** (ưu tiên giao diện phẳng):
  - `shadow-sm: 0 1px 2px rgb(10 13 21 / .06)`
  - `shadow-md: 0 8px 24px rgb(10 13 21 / .12)`, chỉ cho popover và dialog.
  - Dark mode dùng viền `ink-800`, không dùng bóng.
- **Chuyển động:**
  - Hover 120ms, panel 200ms, easing `cubic-bezier(.2, .8, .2, 1)`.
  - Tia quét chạy 1.8s, `linear`.
  - Luôn tôn trọng `prefers-reduced-motion`.

---

## 10. Họa tiết

### Khung ngắm

```css
.viewfinder {
  --vf-c: hsl(var(--primary)); --vf-len: 16px; --vf-w: 2px;
  background:
    linear-gradient(var(--vf-c) 0 0) left top / var(--vf-len) var(--vf-w) no-repeat,
    linear-gradient(var(--vf-c) 0 0) left top / var(--vf-w) var(--vf-len) no-repeat,
    linear-gradient(var(--vf-c) 0 0) right top / var(--vf-len) var(--vf-w) no-repeat,
    linear-gradient(var(--vf-c) 0 0) right top / var(--vf-w) var(--vf-len) no-repeat,
    linear-gradient(var(--vf-c) 0 0) left bottom / var(--vf-len) var(--vf-w) no-repeat,
    linear-gradient(var(--vf-c) 0 0) left bottom / var(--vf-w) var(--vf-len) no-repeat,
    linear-gradient(var(--vf-c) 0 0) right bottom / var(--vf-len) var(--vf-w) no-repeat,
    linear-gradient(var(--vf-c) 0 0) right bottom / var(--vf-w) var(--vf-len) no-repeat;
}
```

Dùng cho: vùng thả ảnh, ảnh scan đang được chọn, trạng thái trống của viewport.

### Tia quét (tiến độ đang chạy)

```css
.scan-sweep { position: relative; overflow: hidden; background: hsl(var(--viewport)); }
.scan-sweep::after {
  content: ""; position: absolute; inset-inline: 0; top: -40px; height: 40px;
  background: linear-gradient(to bottom, hsl(var(--scan) / 0), hsl(var(--scan) / .42));
  border-bottom: 2px solid hsl(var(--scan));
  animation: scan-sweep 1.8s linear infinite;
}
@keyframes scan-sweep { from { top: -40px; } to { top: 100%; } }
@media (prefers-reduced-motion: reduce) {
  .scan-sweep::after { animation: none; top: calc(50% - 40px); }
}
```

Chỉ dùng trên nền tối hoặc nền xanh. Trên nền sáng, thay lime bằng `hsl(var(--primary))`.

### Liền và gạch

```css
.is-done    { border: 1px solid hsl(var(--border)); }
.is-pending { border: 1px dashed hsl(var(--input)); }
.is-active  { border: 1px solid hsl(var(--ring)); box-shadow: 0 0 0 3px hsl(var(--ring) / .15); }
```

Áp dụng cho stepper pipeline, thẻ ảnh đầu vào và lớp mesh trong viewport.

### Marker

- Chỉ vẽ marker khi hiển thị dữ liệu marker thật: marker ID hoặc board hiệu chỉnh.
- Lấy đúng bit pattern từ dictionary OpenCV, không tự vẽ bit.
- Không dùng marker làm hoa văn trang trí.

---

## 11. Component

| Component | Light | Dark | Kích thước |
|---|---|---|---|
| Button primary | blue-600, chữ trắng · hover blue-700 · active blue-800 | blue-400, chữ  h 36 (sm 32, lg 44) · px 16 · radius 8 · Inter 500 14px |
| Button secondary | trắng, viền `--input`, chữ ink-900 · hover ink-50 | ink-800, chữ ink-50 | như trên |
| Button destructive | red-600, chữ trắng | red-400, chữ ink-950 | như trên |
| Input | trắng, viền `#8E929B` · focus ring 2px blue-600 | ink-900, viền `#60656F` · ring8 · Inter 15px |
| Card | trắng, viền ink-200 | ink-900, viền ink-800 | radius 12 · padding 24 |
| Dialog / Popover | trắng, shadow-md | ink-900, viền ink-800 | radius 16 |

**Badge trạng thái:**

| Trạng thái | Light (nền / chữ) | Dark (nền / chữ) | Dấu hiệu |
|---|---|---|---|
| Đã quét / Xong | lime-50 / lime-800 | lime-950 / lime-300 | Chấm liền |
| Đang chạy | blue-50 / blue-700 | blue-900 / blue-200 | Tia quét chạy |
| Chờ | ink-100 / ink-600 | ink-800 / ink-400 | Viền gạch |
| Cảnh báo | coral-50 / coral-700 | coral-950 / coral-300 | |
| Lỗi | red-50 / red-700 | red-950 / red-400 | |

---

## 12. Viewport 3D

| Phần tử | Màu |
|---|---|
| Nền | ink-950 `#0A0D15` (chế độ trình chiếu: blue-950 `#040F3E`) |
| Lưới sàn | ink-800 `#252932` |
| Mesh đã dựng | ink-50, độ mờ 90%, nét liền |
| Vùng chưa quét | ink-400, nét gạch |
| Vùng chọn / đang quét | lime-300 |
| Marker phát hiện được | viền lime-300, góc 0 coral-400 |
| Trục toạ độ | X coral-400 · Y lime-300 · Z blue-400 (thứ tự đỏ-lục-lam như OpenCV) |
| Nhãn đo | JetBrains Mono, chữ ink-50 trên nền ink-900 độ mờ 90% |
