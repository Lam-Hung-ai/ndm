import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.unicode_minus'] = False

plt.figure(figsize=(10, 6))
ax = plt.gca()

x_freezing = [0, 30, 50]
y_freezing = [1, 1, 0]

x_cool = [30, 50, 70]
y_cool = [0, 1, 0]

x_warm = [50, 70, 90]
y_warm = [0, 1, 0]

x_hot = [70, 90, 110]
y_hot = [0, 1, 1]

plt.plot(x_freezing, y_freezing, color='blue', linewidth=3)
plt.plot(x_cool, y_cool, color='deepskyblue', linewidth=3)
plt.plot(x_warm, y_warm, color='gold', linewidth=3)
plt.plot(x_hot, y_hot, color='red', linewidth=3)

plt.text(15, 1.05, 'Rất lạnh', fontsize=14, ha='center', fontweight='bold')
plt.text(50, 1.05, 'Lạnh', fontsize=14, ha='center', fontweight='bold')
plt.text(70, 1.05, 'Ấm', fontsize=14, ha='center', fontweight='bold')
plt.text(100, 1.05, 'Nóng', fontsize=14, ha='center', fontweight='bold')

plt.title('Nhãn mờ', fontsize=16, fontweight='bold', pad=20)

plt.xlabel('Nhiệt độ (°F)', fontsize=14)

plt.xlim(-5, 115)
plt.ylim(-0.1, 1.25)

plt.xticks([10, 30, 50, 70, 90, 110], fontsize=12)
plt.yticks([0, 1], fontsize=12)

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(1.5)
ax.spines['bottom'].set_linewidth(1.5)
ax.spines['left'].set_position(('data', 0))

output_filename = 'bieu_do_nhan_mo_nhiet_do.png'
plt.savefig(output_filename)

print(f"Đã lưu hình ảnh vào '{output_filename}'")