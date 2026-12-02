"""Ve so do kien truc 4 tang cho bao cao: python scripts/report/arch.py"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams["font.family"]="DejaVu Sans"
fig,ax=plt.subplots(figsize=(10,12.2)); ax.set_xlim(0,100); ax.set_ylim(0,122); ax.axis("off")
def box(x,y,w,h,t,s=None,fc="#FFFFFF",ec="#444441",ls="-",fs=10.5,bold=True):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.3,rounding_size=1.2",fc=fc,ec=ec,lw=0.9,ls=ls))
    if s: ax.text(x+w/2,y+h*0.64,t,ha="center",va="center",fontsize=fs,weight="bold" if bold else None); ax.text(x+w/2,y+h*0.3,s,ha="center",va="center",fontsize=8.8,color="#444441")
    else: ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=fs,weight="bold" if bold else None)
def group(y,h,title,fc,ec):
    ax.add_patch(FancyBboxPatch((2,y),96,h,boxstyle="round,pad=0.4,rounding_size=2.5",fc=fc,ec=ec,lw=1))
    ax.text(4,y+h-2.6,title,fontsize=11.5,weight="bold",color=ec,va="center")
def arrow(y1,y2,x=50): ax.annotate("",xy=(x,y2),xytext=(x,y1),arrowprops=dict(arrowstyle="-|>",lw=1.2,color="#444441"))
box(30,113,40,7,"Đầu vào","Ảnh scan/chụp lại + thông tin gia đình",fc="#F1EFE8")
arrow(112.6,108.6)
group(90,18,"Tầng 1 · Phân tích ảnh","#E1F5EE","#0F6E56")
for i,(t,s) in enumerate([("Đánh giá chất lượng","sáng, tương phản, nhiễu, độ nét"),("Phổ Fourier","phát hiện lưới in tuần hoàn"),("Mask khuyết điểm","top-hat/black-hat + liên thông")]):
    box(5+i*31.5,92,28,10,t,s)
arrow(89.6,85.6)
group(50,35,"Tầng 2 · Lõi xử lý ảnh tự cài đặt (chế độ --no-ai)","#EEEDFE","#3C3489")
row1=[("Khử lưới in","lọc notch FFT"),("Khử nhiễu","lọc song phương"),("Vá vết hỏng","FMM Telea / khuếch tán")]
row2=[("Tăng cường","CLAHE + gamma"),("Tô màu","tối ưu hóa Levin + preset"),("Tái tạo ×2","bicubic + IBP + unsharp")]
for i,(t,s) in enumerate(row1): box(5+i*31.5,68.5,28,10,t,s)
for i,(t,s) in enumerate(row2): box(5+i*31.5,53,28,10,t,s)
for i in range(2):
    ax.annotate("",xy=(5+(i+1)*31.5-0.2,73.5),xytext=(5+i*31.5+28.3,73.5),arrowprops=dict(arrowstyle="-|>",lw=1,color="#3C3489"))
    ax.annotate("",xy=(5+(i+1)*31.5-0.2,58),xytext=(5+i*31.5+28.3,58),arrowprops=dict(arrowstyle="-|>",lw=1,color="#3C3489"))
ax.annotate("",xy=(19,63.4),xytext=(82,68.1),arrowprops=dict(arrowstyle="-|>",lw=1,color="#3C3489",connectionstyle="arc3,rad=0.0"))
arrow(49.6,45.6)
box(2,36,96,9,"Tầng 3 · Plugin AI tùy chọn (chỉ dùng để so sánh, tắt bằng --no-ai)","GFPGAN / CodeFormer · Caffe Colorization / DeOldify · Real-ESRGAN",fc="#FFFFFF",ls="--")
arrow(35.6,25.1)
group(8,16.5,"Tầng 4 · Kiểm duyệt và xuất bản","#E1F5EE","#0F6E56")
for i,(t,s) in enumerate([("Người kiểm duyệt","draft → reviewed → approved"),("Đánh giá định lượng","PSNR, SSIM, entropy, benchmark"),("Xuất in + nguồn gốc","PNG/TIFF, DPI, ICC, sidecar JSON")]):
    box(5+i*31.5,10,28,10,t,s)
box(30,0.5,40,5.5,"Di ảnh đã được gia đình duyệt",fc="#F1EFE8",fs=10)
arrow(9.6,6.3)
from pathlib import Path
out = Path(__file__).resolve().parents[2] / "docs" / "report" / "figures"; out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "fig_arch.png", dpi=200, bbox_inches="tight"); print("ok")
