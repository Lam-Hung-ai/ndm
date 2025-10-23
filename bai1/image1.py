import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['font.family'] = 'sans-serif'

plt.figure(figsize=(10, 6))
ax = plt.gca()

x_sunny = [0, 20, 40]
y_sunny = [1, 1, 0]

x_partly_cloudy = [20, 50, 80]
y_partly_cloudy = [0, 1, 0]

x_overcast = [60, 80, 100]
y_overcast = [0, 1, 1]


plt.plot(x_sunny, y_sunny, color='goldenrod', linewidth=3)
plt.plot(x_partly_cloudy, y_partly_cloudy, color='olivedrab', linewidth=3)
plt.plot(x_overcast, y_overcast, color='darkslateblue', linewidth=3)


plt.text(10, 1.05, 'Trời nắng', fontsize=14, ha='center', fontweight='bold')
plt.text(50, 1.05, 'Ít mây', fontsize=14, ha='center', fontweight='bold')
plt.text(90, 1.05, 'Nhiều mây', fontsize=14, ha='center', fontweight='bold')

plt.title('Nhãn mờ', fontsize=16, fontweight='bold', pad=20)

plt.xlabel('Độ che phủ mây (%)', fontsize=14)

plt.xlim(-5, 105) 
plt.ylim(-0.1, 1.25) 

plt.xticks([0, 20, 40, 60, 80, 100], fontsize=12)
plt.yticks([0, 1], fontsize=12)

ax.spines['top'].set_visible(False)   
ax.spines['right'].set_visible(False) 
ax.spines['left'].set_linewidth(1.5)
ax.spines['bottom'].set_linewidth(1.5)
ax.spines['left'].set_position(('data', 0))

output_filename = 'bieu_do_nhan_mo_che_phu_may.png'
plt.savefig(output_filename)

print(f"Đã lưu hình ảnh vào '{output_filename}'")