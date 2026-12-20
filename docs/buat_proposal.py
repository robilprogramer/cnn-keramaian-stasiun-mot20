from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.pagesizes import A4
from pathlib import Path

for key,file in [('R','segoeui'),('B','segoeuib')]:
    pdfmetrics.registerFont(TTFont(key,'C:/Windows/Fonts/'+file+'.ttf'))
W,H=A4
c=canvas.Canvas('Proposal-CNN-Stasiun.pdf',pagesize=A4)
c.setTitle('Klasifikasi keramaian stasiun dengan CNN')
c.setAuthor('Kelompok Computer Vision')
navy='#102D42'
teal='#00685F'
grey='#40596A'
rule='#C5D6D7'
def rect(x,t,w,h,color):
    c.setFillColor(HexColor(color))
    c.rect(x,H-t-h,w,h,stroke=0,fill=1)
def txt(x,t,s,z=10.5,b='R',color=navy):
    c.setFillColor(HexColor(color))
    c.setFont(b,z)
    c.drawString(x,H-t,s)
    return pdfmetrics.stringWidth(s,b,z)
def para(x,t,w,s,z=10.5,step=14.5):
    line=''
    for word in s.split():
        if pdfmetrics.stringWidth((line+' '+word).strip(),'R',z)>w:
            txt(x,t,line,z,'R',grey)
            t+=step
            line=''
        line=(line+' '+word).strip()
    txt(x,t,line,z,'R',grey)
    return t
def heading(t,n,label):
    txt(34,t,n,11,'B',teal)
    txt(58,t,label,14,'B')
def link(x,t,s,url):
    width=txt(x,t,s,8.5,'B',teal)
    c.linkURL(url,(x,H-t-3,x+width,H-t+10),relative=0,thickness=0)
rect(0,0,W,134,navy)
rect(34,22,20,3,'#65DFC4')
txt(61,27,'PROPOSAL  /  COMPUTER VISION                                    TUGAS 3     •     KELOMPOK 4 ORANG',9,'B','#94E9DB')
txt(33,64,'Klasifikasi keramaian stasiun dengan CNN',24,'B','#FFFFFF')
txt(34,92,'Bisakah satu foto membedakan suasana lengang, sedang, dan padat?',13,'B','#FFFFFF')
txt(34,114,'Kami menguji apakah blok konvolusi ketiga membantu CNN mengenali kondisi padat.',11,'R','#DBE9EE')
heading(161,'01','Tiga kondisi pada kamera yang sama')
for i,(label,caption,num,threshold,count,color) in enumerate([
    ('Lengang','33 orang','2.767','≤ 48 orang','1.068','#00695B'),
    ('Sedang','54 orang','867','49–58 orang','1.078','#8D5200'),
    ('Padat','101 orang','1.927','≥ 59 orang','1.065','#A73332')]):
    x=34+i*179
    c.drawImage('contoh/'+label.lower()+'.jpg',x,H-270,169,95.0625)
    rect(x,270,169,3,color)
    txt(x,291,label,12,'B',color)
    txt(x+69,291,caption,11,'B')
    txt(x,307,'MOT20-02  /  frame '+num,9,'R',grey)
    txt(x,325,threshold+'   •   '+count+' frame',9.5,'B')
para(34,348,527,'Kami mengubah anotasi per orang pada MOT20-01 dan MOT20-02 menjadi satu label untuk setiap gambar. Kami menghitung pejalan kaki dan orang diam. Ambang membagi 3.211 frame menjadi tiga kelompok yang hampir seimbang. “Lengang” bersifat relatif terhadap dua rekaman ini.',10.5)
rect(34,393,527,1,rule)
heading(421,'02','Cara CNN mengambil keputusan')
para(34,442,527,'Model menerima gambar RGB 144 × 256 piksel. Nomor frame dan nama video ditutup. Kami membandingkan dua blok (16 dan 32 filter) dengan tiga blok (tambahan 64 filter) yang dilatih dari awal.')
for i,(name,body) in enumerate([
    ('Konvolusi','Filter 3 × 3 mengenali tepi dan pola kerumunan. BatchNorm dan ReLU membantu proses belajar.'),
    ('Pooling','Max pooling 2 × 2 meringkas pola lokal. Rata-rata per kanal merangkum hasil blok terakhir.'),
    ('Dense','32 unit menggabungkan ciri. Dropout 30% saat latihan. Softmax memberi skor tiga kelas.')]):
    x=34+i*179
    rect(x,472,169,96,'#ECF5F4')
    txt(x+9,491,str(i+1)+'   '+name,10.5,'B',teal)
    para(x+9,508,151,body,9.4,12.4)
heading(596,'03','Cara menilai hasil')
para(34,617,527,'Dari setiap lima frame kami ambil satu gambar. MOT20-02 menyediakan 447 gambar latih dan 70 validasi. Kami sisihkan 40 gambar sebagai jeda. Seluruh 86 sampel MOT20-01 menjadi data uji terpisah.')
para(34,657,527,'Pilih model berdasarkan macro-F1 validasi. Uji sekali dan laporkan akurasi, macro-F1, serta matriks kebingungan. Dari tujuh gambar uji padat, berapa yang dikenali dan berapa yang keliru disebut lengang?')
rect(34,685,527,1,rule)
heading(710,'04','Kontribusi kelompok dan bahan diskusi')
para(34,730,527,'Kami mengadaptasi alur klasifikasi MobileNetV2 dari GitHub milik anggota. Empat peran mencakup audit label, penyiapan gambar, pelatihan CNN, serta evaluasi dan demo. Pastikan dataset turunan dan rujukan GitHub ini sesuai dengan arahan dosen.',10.2,14)
rect(34,778,527,1,rule)
txt(34,797,'Sumber gambar dan anotasi  •  Dendorfer dkk. (2020), MOT20. Tiga cuplikan dan label turunan dibagikan dengan CC BY-NC-SA 3.0.',8,'R',grey)
link(34,816,'Dataset MOT20','https://motchallenge.net/data/MOT20/')
link(125,816,'Lisensi','https://creativecommons.org/licenses/by-nc-sa/3.0/')
link(180,816,'Notebook awal','https://github.com/robilprogramer/proyek-klasifikasi-gambar/blob/0baed01e78a40127b72922c35048f962d0944b4f/Template_Submission_Akhir.ipynb')
link(270,816,'Proyek GitHub','https://github.com/robilprogramer/cnn-keramaian-stasiun-mot20')
txt(426,816,'26 DES 2026    /    00.00',9,'B',navy)
c.showPage()
c.save()
