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

ARCHIVE=ROOT/'ket_qua/pklot_test_20261204_001631_248119'
HINH=ROOT/'tai_lieu/hinh'
NAMES={'hog_svm':'HOG + SVM'}


def gioi_thieu():
    st.header('Smart Parking | Kết quả tham chiếu bộ 1.000 ảnh')
    st.caption('Dự án cuối kỳ môn Xử lí ảnh số – quản lý chỗ đỗ xe từ camera cố định')
    st.markdown('**Mục tiêu:** phân loại từng ô đỗ đã định nghĩa thành trống, có xe hoặc chưa xác định; thống kê mức sử dụng bãi, kiểm thử và xuất kết quả. Không nhận diện biển số, không đếm xe ngoài ROI (vùng quan tâm).')
    for c,l,v in zip(st.columns(4),['Ảnh PKLot','ROI (vùng quan tâm)','Accuracy (độ chính xác)','Đúng toàn bãi'],['1.000','28','99,16%','85,87%']): c.metric(l,v)
    st.caption('Kết quả lưu từ Test (kiểm thử) 200 ảnh UFPR04; đúng toàn bãi tính trên 184 ảnh đủ nhãn. Không phải kết quả chạy mới.')
    if (HINH/'actual.jpg').is_file(): st.image(str(HINH/'actual.jpg'),caption='Ảnh kết quả PKLot trong báo cáo đã lưu.',use_container_width=True)
    st.subheader('Quy trình xử lý')
    st.markdown('Ảnh + sơ đồ ROI → Cắt ROI, chỉnh phối cảnh → Ảnh xám và tiền xử lý → HOG → SVM → Trống / Có xe / Chưa xác định → Vẽ ROI, thống kê, xuất kết quả.')
    st.markdown('600 Train (huấn luyện) → 200 Validation (hiệu chỉnh) → 200 Test (kiểm thử). Tách theo ngày chụp. Cấu hình chính: Gaussian 3 × 3, HOG (biểu đồ phân bố hướng gradient), Linear SVM (máy vector hỗ trợ tuyến tính), C = 0.01.')
    st.info('Chọn chức năng bên trái để minh họa từng bước, xem kết quả lưu, hoặc thực hiện nhận diện trực tiếp.')


def minh_hoa(mf,md,data,cfg,kind,load_model):
    st.header('Minh họa thuật toán trên từng ô đỗ')
    split=st.selectbox('Tập ảnh minh họa',['test','validation','train'],format_func=lambda x:{'test':'Test (kiểm thử)','validation':'Validation (hiệu chỉnh)','train':'Train (huấn luyện)'}[x])
    fs=[f for f in data['frames'] if f['split']==split]
    cameras=sorted({f['camera'] for f in fs})
    if len(cameras)>1:
        cam=st.selectbox('Camera minh họa',cameras)
        fs=[f for f in fs if f['camera']==cam]
    if not fs: st.info('Tập này chưa có ảnh.'); return
    f=fs[st.selectbox('Chọn ảnh',range(len(fs)),format_func=lambda i:f"{fs[i]['date']} | {fs[i]['id']}")]
    a=doc_anh(duong_dan_anh(mf,f))
    if a.shape[:2]!=(f['height'],f['width']): raise ValueError('Kích thước ảnh không khớp sơ đồ.')
    s=f['slots'][st.selectbox('Chọn ROI (ô đỗ)',range(len(f['slots'])),format_func=lambda i:str(f['slots'][i]['id']))]
    mkey='hog_svm'; p=md/f'{mkey}.joblib'; h=ma_hash(p)
    if h!=cfg['models'][mkey]['sha256']: raise ValueError('Mô hình không khớp SHA-256.')
    m=load_model(str(p),h)
    st.subheader('1. ROI (vùng quan tâm) và chỉnh phối cảnh')
    marked=ve_ket_qua(a,[dict(id=s['id'],poly=s['poly'],pred=-1)])
    roi=cat_roi(a,s['poly']); c1,c2=st.columns([2,1]); c1.image(cv2.cvtColor(marked,cv2.COLOR_BGR2RGB),caption='Vị trí ROI đang xem (vàng chỉ để chọn vùng)',use_container_width=True); c2.image(cv2.cvtColor(roi,cv2.COLOR_BGR2RGB),caption='ROI 128 × 128 pixel',use_container_width=True)
    st.code('roi = cat_roi(a, s["poly"])  # warpPerspective: biến đổi phối cảnh',language='python')
    st.subheader('2. Preprocessing (tiền xử lý)')
    gray=tien_xu_ly(roi,'goc'); clahe=tien_xu_ly(roi,'clahe'); gauss=tien_xu_ly(roi,'gaussian')
    for c,im,l in zip(st.columns(3),[gray,clahe,gauss],['Ảnh xám','CLAHE (cân bằng histogram cục bộ giới hạn tương phản)','Gaussian (lọc làm trơn)']): c.image(im,caption=l,use_container_width=True)
    st.caption(f"Mô hình đang dùng mode = {m['mode']}; ba ảnh trên chỉ để so sánh. Không tự đổi tiền xử lý đã khóa.")
    fig,ax=plt.subplots(figsize=(8,2.6));
    for im,l in [(gray,'Ảnh xám'),(clahe,'CLAHE'),(gauss,'Gaussian')]: ax.plot(np.bincount(im.ravel(),minlength=256),label=l)
    ax.set(xlabel='Mức xám',ylabel='Số pixel',xlim=(0,255)); ax.legend(); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    st.subheader('3. HOG (biểu đồ phân bố hướng gradient)')
    g=tien_xu_ly(roi,m['mode']); hog,_=dac_trung(roi,m['mode'])
    gx=cv2.Sobel(g,cv2.CV_32F,1,0,ksize=1); gy=cv2.Sobel(g,cv2.CV_32F,0,1,ksize=1); mag=cv2.magnitude(gx,gy)
    c1,c2=st.columns(2); c1.image(cv2.normalize(mag,None,0,255,cv2.NORM_MINMAX).astype(np.uint8),caption='Minh họa độ lớn gradient, không phải vector HOG',use_container_width=True)
    with c2:
        fig,ax=plt.subplots(figsize=(5,2.5)); ax.bar(np.arange(36),hog[:36]); ax.set(xlabel='Chỉ số phần tử',ylabel='Giá trị',title='36 phần tử đầu của HOG thật'); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    st.code('HOG = cv2.HOGDescriptor((128,128),(16,16),(8,8),(8,8),9)\nhog = HOG.compute(g).ravel()',language='python'); st.write(f'Vector có {hog.size:,} phần tử. 15 × 15 khối × 4 ô con × 9 hướng.')
    st.subheader('4. Classification (phân loại)')
    r=du_doan(a,[s],m,margin=0.)[0]; truth={0:'Trống',1:'Có xe',None:'Không có nhãn'}; state={0:'Trống',1:'Có xe',-1:'Chưa xác định'}
    for c,l,v in zip(st.columns(3),['Dự đoán','Nhãn chuẩn','Khoảng cách tới ngưỡng'],[state[r['pred']],truth.get(s.get('y'),'Không có nhãn'),f"{r['distance']:.4f}"]): c.metric(l,v)
    st.code('distance = score - threshold\npred = 1 if distance >= 0 else 0',language='python'); st.caption('SVM sử dụng decision_function (hàm quyết định). Điểm quyết định không phải xác suất. Nhãn chuẩn chỉ dùng để đối chiếu sau dự đoán.')


def ket_qua_luu():
    st.header('Kết quả thực nghiệm đã lưu – PKLot 1.000 ảnh')
    st.info('Đây là kết quả Test (kiểm thử) đã lưu từ lần chạy 200 ảnh, không phải một lần chạy mới.')
    raw=doc_json(ARCHIVE/'tong_hop.json'); df=pd.DataFrame(raw['results']).set_index('method'); m=df.loc['hog_svm']
    for c,l,v in zip(st.columns(4),['Accuracy (độ chính xác)','Macro F1 (F1 trung bình hai lớp)','Đúng toàn bãi','MAE (sai số tuyệt đối TB)'],[f'{m.accuracy:.2%}',f'{m.macro_f1:.2%}',f'{m.exact_slots:.2%}',f'{m.mae_free:.3f} ô']): c.metric(l,v)
    st.caption('5.531/5.578 ô đúng; 47 ô sai; 22 ô không có nhãn xác định. 158/184 ảnh đủ nhãn đúng toàn bãi.')
    fields={'accuracy':'Accuracy (độ chính xác)','precision':'Precision (độ chuẩn xác)','recall':'Recall (độ bao phủ có xe)','recall_trong':'Recall ô trống','f1':'F1','macro_f1':'Macro F1','exact_count':'Đếm đúng','exact_slots':'Đúng toàn bãi'}
    tab=df.loc[['hog_svm'],list(fields)].rename(columns=fields).rename(index=NAMES); st.dataframe(tab.map(lambda x:f'{x:.2%}'),use_container_width=True)
    fig,ax=plt.subplots(figsize=(10,4))
    (tab.T*100).plot.bar(ax=ax,rot=20,legend=False,color='#087e8b')
    ax.set_ylim(0,100); ax.set_ylabel('Tỷ lệ (%)'); ax.set_title('HOG + SVM – Test'); ax.grid(axis='y',alpha=.25); fig.tight_layout()
    st.pyplot(fig); plt.close(fig)
    st.subheader('Confusion Matrix (ma trận nhầm lẫn) – HOG + SVM')
    st.dataframe(pd.DataFrame([[int(m.tn),int(m.fp)],[int(m.fn),int(m.tp)]],index=['Thực tế trống','Thực tế có xe'],columns=['Dự đoán trống','Dự đoán có xe']))
    st.write('32 ô có xe bị báo trống; 15 ô trống bị báo có xe. Giới hạn: chỉ 28 ROI đã khai báo của camera UFPR04; không suy rộng sang mọi bãi đỗ.')
    imgs=sorted((ARCHIVE/'anh_doi_chieu').rglob('hog_svm*.jpg'))
    if imgs:
        p=st.selectbox('Ảnh đối chiếu đã lưu',imgs,format_func=lambda x:x.name); st.image(str(p),caption='Ảnh đối chiếu nhãn chuẩn và dự đoán đã lưu',use_container_width=True)
    for name in ['tong_hop.csv','chi_tiet.csv','cau_hinh_da_dung.json']:
        p=ARCHIVE/name
        if name.endswith('.csv'):
            source=pd.read_csv(p,encoding='utf-8-sig')
            payload=source.loc[source['method']=='hog_svm'].to_csv(index=False).encode('utf-8-sig')
        else:
            config=doc_json(p)
            config=dict(config,models={'hog_svm':config['models']['hog_svm']})
            payload=json.dumps(config,ensure_ascii=False,indent=2).encode('utf-8')
        st.download_button(f'Tải {name}',payload,name,key='archive_'+name)


def huong_dan():
    st.header('Hướng dẫn sử dụng')
    st.markdown((ROOT/'README.md').read_text(encoding='utf-8'))
