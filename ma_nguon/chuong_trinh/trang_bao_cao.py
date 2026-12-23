"""Các trang trình bày V1.0; không sửa dữ liệu, tham số hay mô hình."""
import json
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from ma_nguon.du_lieu import ROOT,doc_json,doc_anh,duong_dan_anh,ma_hash
from ma_nguon.xu_ly_anh import cat_roi,tien_xu_ly,dac_trung,ve_ket_qua
from ma_nguon.mo_hinh import du_doan

ARCHIVE=ROOT/'ket_qua/pklot_test_20261223_002417_113290'
HINH=ROOT/'tai_lieu/hinh'
NAMES={'hog_svm':'HOG + SVM'}


def _kpi_card(col,label,value,sub='',accent='#0284C7'):
    col.markdown(f"""
    <div class="sp-kpi" style="border-left: 4px solid {accent};">
        <div class="sp-kpi-label">{label}</div>
        <div class="sp-kpi-val" style="color: {accent};">{value}</div>
        <div class="sp-kpi-sub">{sub}</div>
    </div>
    """,unsafe_allow_html=True)


def gioi_thieu():
    st.header('📌 Smart Parking | Kết quả tham chiếu bộ 1.000 ảnh')
    st.caption('Dự án cuối kỳ môn Xử lí ảnh số – quản lý chỗ đỗ xe từ camera cố định')
    with st.container(border=True):
        st.markdown('**Mục tiêu:** phân loại từng ô đỗ đã định nghĩa thành **Trống**, **Có xe** hoặc **Chưa xác định**; thống kê mức sử dụng bãi, kiểm thử và xuất kết quả. Không nhận diện biển số, không đếm xe ngoài ROI (vùng quan tâm).')
    k1,k2,k3,k4=st.columns(4)
    _kpi_card(k1,'Ảnh PKLot','1.000','600 Train · 200 Val · 200 Test','#0284C7')
    _kpi_card(k2,'ROI / ảnh','28','Camera UFPR04 cố định','#0284C7')
    _kpi_card(k3,'Accuracy','99,16%','Trên 200 ảnh Test','#16A34A')
    _kpi_card(k4,'Đúng toàn bãi','85,87%','158/184 ảnh đủ nhãn','#16A34A')
    st.write('')
    st.caption('Kết quả lưu từ Test (kiểm thử) 200 ảnh UFPR04; đúng toàn bãi tính trên 184 ảnh đủ nhãn. Không phải kết quả chạy mới.')
    if (HINH/'actual.jpg').is_file(): st.image(str(HINH/'actual.jpg'),caption='Ảnh kết quả PKLot trong báo cáo đã lưu.',use_container_width=True)
    with st.container(border=True):
        st.subheader('Quy trình xử lý')
        st.markdown('1. **Ảnh + Sơ đồ ROI** → Cắt ROI & chỉnh phối cảnh về `128 × 128`\n2. **Tiền xử lý** → Ảnh xám + lọc `Gaussian 3 × 3`\n3. **Trích xuất đặc trưng** → Vector `HOG` 8.100 chiều\n4. **Phân loại** → `Linear SVM (C = 0.01)` → **Trống / Có xe / Chưa xác định**\n5. **Hiển thị** → Vẽ khung màu lên ảnh, thống kê KPI và xuất PNG/CSV/ZIP.')
    st.info('Chọn chức năng bên thanh điều hướng trái để minh họa từng bước, xem kết quả lưu, hoặc thực hiện nhận diện trực tiếp.')


def minh_hoa(mf,md,data,cfg,kind,load_model):
    st.header('🔬 Minh họa thuật toán trên từng ô đỗ')
    with st.container(border=True):
        c1,c2,c3=st.columns(3)
        split=c1.selectbox('Tập ảnh minh họa',['test','validation','train'],format_func=lambda x:{'test':'Test (kiểm thử)','validation':'Validation (hiệu chỉnh)','train':'Train (huấn luyện)'}[x])
        fs=[f for f in data['frames'] if f['split']==split]
        cameras=sorted({f['camera'] for f in fs})
        if len(cameras)>1:
            cam=c2.selectbox('Camera minh họa',cameras)
            fs=[f for f in fs if f['camera']==cam]
        else:
            c2.selectbox('Camera minh họa',cameras or ['UFPR04'],disabled=True)
        if not fs: st.info('Tập này chưa có ảnh.'); return
        f=fs[c3.selectbox('Chọn ảnh',range(len(fs)),format_func=lambda i:f"{fs[i]['date']} | {fs[i]['id']}")]
        a=doc_anh(duong_dan_anh(mf,f))
        if a.shape[:2]!=(f['height'],f['width']): raise ValueError('Kích thước ảnh không khớp sơ đồ.')
        s=f['slots'][st.selectbox('Chọn ROI (ô đỗ)',range(len(f['slots'])),format_func=lambda i:str(f['slots'][i]['id']))]
    mkey='hog_svm'; p=md/f'{mkey}.joblib'; h=ma_hash(p)
    if h!=cfg['models'][mkey]['sha256']: raise ValueError('Mô hình không khớp SHA-256.')
    m=load_model(str(p),h)

    with st.container(border=True):
        st.subheader('1. ROI (vùng quan tâm) và chỉnh phối cảnh')
        marked=ve_ket_qua(a,[dict(id=s['id'],poly=s['poly'],pred=-1)])
        roi=cat_roi(a,s['poly']); c1,c2=st.columns([2,1]); c1.image(cv2.cvtColor(marked,cv2.COLOR_BGR2RGB),caption='Vị trí ROI đang xem (vàng chỉ để chọn vùng)',use_container_width=True); c2.image(cv2.cvtColor(roi,cv2.COLOR_BGR2RGB),caption='ROI 128 × 128 pixel',use_container_width=True)
        st.code('roi = cat_roi(a, s["poly"])  # warpPerspective: biến đổi phối cảnh',language='python')

    with st.container(border=True):
        st.subheader('2. Preprocessing (tiền xử lý)')
        gray=tien_xu_ly(roi,'goc'); clahe=tien_xu_ly(roi,'clahe'); gauss=tien_xu_ly(roi,'gaussian')
        for c,im,l in zip(st.columns(3),[gray,clahe,gauss],['Ảnh xám','CLAHE (cân bằng histogram cục bộ giới hạn tương phản)','Gaussian (lọc làm trơn)']): c.image(im,caption=l,use_container_width=True)
        st.caption(f"Mô hình đang dùng mode = {m['mode']}; ba ảnh trên chỉ để so sánh. Không tự đổi tiền xử lý đã khóa.")
        fig,ax=plt.subplots(figsize=(8,2.6))
        fig.patch.set_facecolor('#FFFFFF'); ax.set_facecolor('#FFFFFF')
        for im,l,col in [(gray,'Ảnh xám','#64748B'),(clahe,'CLAHE','#0284C7'),(gauss,'Gaussian','#16A34A')]:
            ax.plot(np.bincount(im.ravel(),minlength=256),label=l,color=col)
        ax.set(xlabel='Mức xám',ylabel='Số pixel',xlim=(0,255)); ax.grid(alpha=0.25,color='#CBD5E1'); ax.legend(); fig.tight_layout(); st.pyplot(fig); plt.close(fig)

    with st.container(border=True):
        st.subheader('3. HOG (biểu đồ phân bố hướng gradient)')
        g=tien_xu_ly(roi,m['mode']); hog,_=dac_trung(roi,m['mode'])
        gx=cv2.Sobel(g,cv2.CV_32F,1,0,ksize=1); gy=cv2.Sobel(g,cv2.CV_32F,0,1,ksize=1); mag=cv2.magnitude(gx,gy)
        c1,c2=st.columns(2); c1.image(cv2.normalize(mag,None,0,255,cv2.NORM_MINMAX).astype(np.uint8),caption='Minh họa độ lớn gradient, không phải vector HOG',use_container_width=True)
        with c2:
            fig,ax=plt.subplots(figsize=(5,2.5))
            fig.patch.set_facecolor('#FFFFFF'); ax.set_facecolor('#FFFFFF')
            ax.bar(np.arange(36),hog[:36],color='#0284C7'); ax.set(xlabel='Chỉ số phần tử',ylabel='Giá trị',title='36 phần tử đầu của HOG thật'); ax.grid(axis='y',alpha=0.25,color='#CBD5E1'); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
        st.code('HOG = cv2.HOGDescriptor((128,128),(16,16),(8,8),(8,8),9)\nhog = HOG.compute(g).ravel()',language='python'); st.write(f'Vector có {hog.size:,} phần tử. 15 × 15 khối × 4 ô con × 9 hướng.')

    with st.container(border=True):
        st.subheader('4. Classification (phân loại)')
        r=du_doan(a,[s],m,margin=0.)[0]; truth={0:'Trống',1:'Có xe',None:'Không có nhãn'}; state={0:'Trống',1:'Có xe',-1:'Chưa xác định'}
        for c,l,v in zip(st.columns(3),['Dự đoán','Nhãn chuẩn','Khoảng cách tới ngưỡng'],[state[r['pred']],truth.get(s.get('y'),'Không có nhãn'),f"{r['distance']:.4f}"]): c.metric(l,v)
        st.code('distance = score - threshold\npred = 1 if distance >= 0 else 0',language='python'); st.caption('SVM sử dụng decision_function (hàm quyết định). Điểm quyết định không phải xác suất. Nhãn chuẩn chỉ dùng để đối chiếu sau dự đoán.')


def ket_qua_luu():
    st.header('📈 Kết quả thực nghiệm đã lưu – PKLot 1.000 ảnh')
    st.info('Đây là kết quả Test (kiểm thử) đã lưu từ lần chạy 200 ảnh, không phải một lần chạy mới.')
    raw=doc_json(ARCHIVE/'tong_hop.json'); df=pd.DataFrame(raw['results']).set_index('method'); m=df.loc['hog_svm']
    k1,k2,k3,k4=st.columns(4)
    _kpi_card(k1,'Accuracy',f'{m.accuracy:.2%}','5.531/5.578 ô đúng','#0284C7')
    _kpi_card(k2,'Macro F1',f'{m.macro_f1:.2%}','Trung bình 2 lớp','#16A34A')
    _kpi_card(k3,'Đúng toàn bãi',f'{m.exact_slots:.2%}','158/184 ảnh đủ nhãn','#0284C7')
    _kpi_card(k4,'MAE chỗ trống',f'{m.mae_free:.3f} ô','Sai số tuyệt đối TB','#D97706')
    st.write('')
    st.caption('5.531/5.578 ô đúng; 47 ô sai; 22 ô không có nhãn xác định. 158/184 ảnh đủ nhãn đúng toàn bãi.')
    fields={'accuracy':'Accuracy (độ chính xác)','precision':'Precision (độ chuẩn xác)','recall':'Recall (độ bao phủ có xe)','recall_trong':'Recall ô trống','f1':'F1','macro_f1':'Macro F1','exact_count':'Đếm đúng','exact_slots':'Đúng toàn bãi'}
    tab=df.loc[['hog_svm'],list(fields)].rename(columns=fields).rename(index=NAMES); st.dataframe(tab.map(lambda x:f'{x:.2%}'),use_container_width=True)
    with st.container(border=True):
        fig,ax=plt.subplots(figsize=(10,4))
        fig.patch.set_facecolor('#FFFFFF'); ax.set_facecolor('#FFFFFF')
        (tab.T*100).plot.bar(ax=ax,rot=20,legend=False,color='#0284C7')
        ax.set_ylim(0,105); ax.set_ylabel('Tỷ lệ (%)'); ax.set_title('HOG + SVM – Test'); ax.grid(axis='y',alpha=.25,color='#CBD5E1')
        for s_name in ('top','right'): ax.spines[s_name].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig); plt.close(fig)
    with st.container(border=True):
        st.subheader('Confusion Matrix (ma trận nhầm lẫn) – HOG + SVM')
        st.dataframe(pd.DataFrame([[int(m.tn),int(m.fp)],[int(m.fn),int(m.tp)]],index=['Thực tế trống','Thực tế có xe'],columns=['Dự đoán trống','Dự đoán có xe']),use_container_width=True)
        st.write('32 ô có xe bị báo trống; 15 ô trống bị báo có xe. Giới hạn: chỉ 28 ROI đã khai báo của camera UFPR04; không suy rộng sang mọi bãi đỗ.')
    imgs=sorted((ARCHIVE/'anh_doi_chieu').rglob('hog_svm*.jpg'))
    if imgs:
        p=st.selectbox('Ảnh đối chiếu đã lưu',imgs,format_func=lambda x:x.name); st.image(str(p),caption='Ảnh đối chiếu nhãn chuẩn và dự đoán đã lưu',use_container_width=True)
    cols=st.columns(3)
    for idx,name in enumerate(['tong_hop.csv','chi_tiet.csv','cau_hinh_da_dung.json']):
        p=ARCHIVE/name
        if name.endswith('.csv'):
            source=pd.read_csv(p,encoding='utf-8-sig')
            payload=source.loc[source['method']=='hog_svm'].to_csv(index=False).encode('utf-8-sig')
        else:
            config=doc_json(p)
            config=dict(config,models={'hog_svm':config['models']['hog_svm']})
            payload=json.dumps(config,ensure_ascii=False,indent=2).encode('utf-8')
        cols[idx].download_button(f'⬇️ Tải {name}',payload,name,key='archive_'+name,use_container_width=True)


def huong_dan():
    st.header('📖 Hướng dẫn sử dụng')
    with st.container(border=True):
        st.markdown((ROOT/'README.md').read_text(encoding='utf-8'))
