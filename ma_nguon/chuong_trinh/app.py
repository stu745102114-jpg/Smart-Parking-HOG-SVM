"""Giao diện tiếng Việt. Chỉ phân loại trạng thái ô, không nhận dạng biển số hay người."""
import json, time, io, zipfile
import cv2, numpy as np, pandas as pd, joblib, matplotlib.pyplot as plt, streamlit as st
from ma_nguon.du_lieu import ROOT,doc_json,doc_anh,duong_dan_anh,hop_le,ma_hash
from ma_nguon.xu_ly_anh import ve_ket_qua,cat_roi,tien_xu_ly
from ma_nguon.mo_hinh import du_doan
from ma_nguon.danh_gia import chi_so
from giao_dien_hang_loat import trang_hang_loat
from trang_bao_cao import gioi_thieu,minh_hoa,ket_qua_luu,huong_dan

st.set_page_config(page_title='Smart Parking | V1.2',page_icon='🅿️',layout='wide')

st.markdown("""
<style>
    .stApp { background-color: #F8FAFC; color: #0F172A; }
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
    .sp-banner {
        background: linear-gradient(135deg, #FFFFFF 0%, #F0F9FF 100%);
        border: 1px solid #BAE6FD;
        border-left: 5px solid #0284C7;
        border-radius: 12px;
        padding: 1.1rem 1.4rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }
    .sp-banner h1 {
        margin: 0;
        font-size: 1.65rem;
        font-weight: 700;
        color: #0F172A;
    }
    .sp-banner p {
        margin: 0.3rem 0 0.6rem 0;
        color: #475569;
        font-size: 0.95rem;
    }
    .sp-legend { display: flex; flex-wrap: wrap; gap: 0.6rem; align-items: center; }
    .sp-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
    }
    .sp-pill-free { background: #DCFCE7; color: #166534; border: 1px solid #86EFAC; }
    .sp-pill-busy { background: #FEE2E2; color: #991B1B; border: 1px solid #FCA5A5; }
    .sp-pill-unk  { background: #FEF3C7; color: #92400E; border: 1px solid #FDE68A; }
    .sp-pill-info { background: #E0F2FE; color: #075985; border: 1px solid #BAE6FD; }
    .sp-kpi {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.9rem 1.1rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .sp-kpi-label { font-size: 0.82rem; color: #64748B; font-weight: 600; margin-bottom: 0.25rem; }
    .sp-kpi-val { font-size: 1.65rem; font-weight: 700; color: #0F172A; line-height: 1.2; }
    .sp-kpi-sub { font-size: 0.8rem; color: #64748B; margin-top: 0.2rem; }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    }
    .stButton > button[kind="primary"] {
        background-color: #0284C7;
        border-color: #0284C7;
        border-radius: 8px;
        font-weight: 600;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #0369A1;
        border-color: #0369A1;
    }
</style>
""",unsafe_allow_html=True)

st.markdown("""
<div class="sp-banner">
    <h1>🅿️ Smart Parking V1.2 — Quản lý chỗ đỗ xe thông minh</h1>
    <p>Phân tích trạng thái từng vị trí đỗ xe từ camera cố định bằng HOG + Linear SVM (chỉ phản ánh thời điểm chụp).</p>
    <div class="sp-legend">
        <span class="sp-pill sp-pill-free">🟢 Trống (#16A34A)</span>
        <span class="sp-pill sp-pill-busy">🔴 Đã có xe (#DC2626)</span>
        <span class="sp-pill sp-pill-unk">🟡 Chưa chắc chắn (#D97706)</span>
        <span class="sp-pill sp-pill-info">📷 Yêu cầu đúng góc camera & sơ đồ ROI</span>
    </div>
</div>
""",unsafe_allow_html=True)

def show(a,caption=''): st.image(cv2.cvtColor(a,cv2.COLOR_BGR2RGB),caption=caption,use_container_width=True)

def kpi_card(col,label,value,sub='',accent='#0284C7'):
    col.markdown(f"""
    <div class="sp-kpi" style="border-left: 4px solid {accent};">
        <div class="sp-kpi-label">{label}</div>
        <div class="sp-kpi-val" style="color: {accent};">{value}</div>
        <div class="sp-kpi-sub">{sub}</div>
    </div>
    """,unsafe_allow_html=True)

@st.cache_resource
def load_model(path,signature): return joblib.load(path)

kind='pklot_1000'
st.sidebar.markdown('### 🎛️ Bảng điều khiển')
st.sidebar.caption('Dữ liệu: PKLot · Camera UFPR04 · 1.000 ảnh')
tasks=['Giới thiệu dự án','Phân tích một ảnh','Kiểm thử hàng loạt','Minh họa thuật toán']
tasks+=['Kết quả thực nghiệm đã lưu (1.000 ảnh)','Hướng dẫn sử dụng']
task=st.sidebar.radio('Chức năng',tasks)
mf=ROOT/'du_lieu'/kind/'nhan.json'; md=ROOT/'mo_hinh'/kind
if task=='Kết quả thực nghiệm đã lưu (1.000 ảnh)':
    ket_qua_luu(); st.stop()
if task=='Hướng dẫn sử dụng':
    huong_dan(); st.stop()
if task=='Giới thiệu dự án':
    gioi_thieu(); st.stop()
if not mf.is_file() or not (md/'cau_hinh.json').is_file():
    st.error('Thiếu dữ liệu hoặc mô hình tương ứng. Kiểm tra '+str(mf)+' và '+str(md))
    st.info('Sao chép nguyên thư mục du_lieu/pklot_1000 từ bản cũ, rồi chọn 2 để kiểm tra.')
    st.stop()
try:
    data=doc_json(mf); cfg=doc_json(md/'cau_hinh.json')
    if cfg['manifest_sha256']!=ma_hash(mf): raise ValueError('Manifest không khớp mô hình đã khóa. Không tự huấn luyện hay ghi đè.')
    counts={sp:sum(f['split']==sp for f in data['frames']) for sp in ('train','validation','test')}
    st.sidebar.divider()
    st.sidebar.caption(f"📊 Train: {counts['train']} | Val: {counts['validation']} | Test: {counts['test']}")
    if task=='Minh họa thuật toán':
        minh_hoa(mf,md,data,cfg,kind,load_model); st.stop()
    if task=='Kiểm thử hàng loạt':
        trang_hang_loat(mf,md,data,cfg,kind,load_model)
        st.stop()
    method='hog_svm'
    model_path=md/f'{method}.joblib'; sign=ma_hash(model_path)
    if sign!=cfg['models'][method]['sha256']: raise ValueError('Mô hình không khớp cấu hình đã khóa.')
    m=load_model(str(model_path),sign)
except Exception as e: st.error(str(e)); st.stop()

st.sidebar.caption(f'⚙️ Cấu hình: {m["name"]}')
margin=st.sidebar.number_input('Biên không chắc chắn (0 = tắt)',min_value=0.,max_value=5.,value=0.,step=.01,help='Khoảng cách tới ngưỡng quyết định, không phải xác suất.')

with st.container(border=True):
    st.subheader('1. Chọn ảnh & sơ đồ ô đỗ (ROI)')
    source=st.radio('Nguồn ảnh',['Ảnh có sẵn trong dự án','Ảnh tải từ máy'],horizontal=True)
    try:
        frames=data['frames']; f=None
        if source.startswith('Ảnh có'):
            c_sp,c_cam,c_img=st.columns([1,1,2])
            split=c_sp.selectbox('Tập ảnh',['train','validation','test'],index=1)
            fs=[r for r in frames if r['split']==split]
            cameras=sorted({r['camera'] for r in fs})
            if len(cameras)>1:
                cam=c_cam.selectbox('Camera',cameras); fs=[r for r in fs if r['camera']==cam]
            else:
                c_cam.selectbox('Camera',cameras or ['UFPR04'],disabled=True)
            if not fs: st.info('Tập này chưa có ảnh.'); st.stop()
            f=fs[c_img.selectbox('Chọn ảnh',range(len(fs)),format_func=lambda i:f'{fs[i]["date"]} | {fs[i]["camera"]} | {fs[i]["id"]}')]
            a=doc_anh(duong_dan_anh(mf,f)); slots=f['slots']; layout=dict(width=f['width'],height=f['height'],camera=f['camera'],slots=[{k:s[k] for k in ('id','poly')} for s in slots])
        else:
            uploaded=st.file_uploader('Tải ảnh bãi đỗ xe (JPG / PNG / BMP)',type=['jpg','jpeg','png','bmp'])
            if not uploaded: st.stop()
            a=cv2.imdecode(np.frombuffer(uploaded.getvalue(),np.uint8),cv2.IMREAD_COLOR)
            if a is None: raise ValueError('Ảnh không hợp lệ')
            h,w=a.shape[:2]; cameras=sorted({r['camera'] for r in frames}); cam=st.selectbox('Camera của ảnh tải lên',cameras) if len(cameras)>1 else cameras[0]; refs=[r for r in frames if r['camera']==cam]; ref=refs[st.selectbox('Chọn ảnh tham chiếu ROI',range(len(refs)),format_func=lambda i:f"{refs[i]['date']} | {refs[i]['id']}")]; template=dict(width=ref['width'],height=ref['height'],camera=ref['camera'],slots=[{k:s[k] for k in ('id','poly')} for s in ref['slots']])
            st.download_button('Tải sơ đồ JSON mẫu để chỉnh sửa',json.dumps(template,ensure_ascii=False,indent=2),'so_do_o_do.json','application/json')
            mode=st.radio('Sơ đồ ô đỗ',['Dùng sơ đồ camera mẫu','Nạp JSON riêng','Nhập tọa độ 4 góc'],horizontal=True)
            if mode=='Dùng sơ đồ camera mẫu': layout=template; show(doc_anh(duong_dan_anh(mf,ref)),'Ảnh tham chiếu góc camera')
            elif mode=='Nạp JSON riêng':
                j=st.file_uploader('Sơ đồ JSON',type=['json'])
                if not j: st.stop()
                layout=json.loads(j.getvalue().decode('utf-8-sig'))
            else:
                st.caption('Mỗi dòng: ID,x1,y1,x2,y2,x3,y3,x4,y4. Tọa độ pixel từ góc trên trái. Ví dụ: A01,10,20,100,20,100,150,10,150')
                text=st.text_area('Các ô đỗ'); slots=[]
                for line in text.splitlines():
                    if not line.strip(): continue
                    v=line.split(',')
                    if len(v)!=9: raise ValueError('Mỗi dòng cần ID và 8 tọa độ')
                    pts=list(map(float,v[1:])); slots.append(dict(id=v[0].strip(),poly=[pts[i:i+2] for i in range(0,8,2)]))
                if not slots: st.stop()
                layout=dict(width=w,height=h,camera='tu_khai_bao',slots=slots)
            if (layout['height'],layout['width'])!=(h,w): raise ValueError('Kích thước ảnh khác sơ đồ. Không tự co giãn ROI vì có thể sai góc camera.')
            slots=layout['slots']
            if not slots or len({s['id'] for s in slots})!=len(slots) or any(not hop_le(s['poly'],w,h) for s in slots): raise ValueError('Sơ đồ có ROI không hợp lệ hoặc ID trùng')
            st.warning('Chỉ sử dụng nếu camera và sơ đồ khớp. Camera mới cần kiểm thử riêng.')
            if not st.checkbox('Tôi đã kiểm tra ảnh đúng sơ đồ và góc camera'): st.stop()
    except Exception as e:
        st.error(f'Không xử lý được: {e}'); st.stop()

try:
    preview=ve_ket_qua(a,[dict(id=s['id'],poly=s['poly'],pred=-1) for s in slots])
    with st.container(border=True):
        st.subheader('2. Đối chiếu ảnh đầu vào & sơ đồ ROI')
        c1,c2=st.columns(2)
        with c1: show(a,'Ảnh đầu vào')
        with c2: show(preview,'Sơ đồ ô đỗ – chưa phân loại')
        b1,b2=st.columns([1,3])
        run_btn=b1.button('🔍 Phân tích bãi đỗ',type='primary',use_container_width=True)
        b2.download_button('💾 Lưu sơ đồ hiện tại (JSON)',json.dumps(layout,ensure_ascii=False,indent=2),'so_do_o_do.json','application/json')
    if run_btn:
        with st.spinner('Đang phân tích từng ô đỗ...'):
            t=time.perf_counter(); rr=du_doan(a,slots,m,margin); ms=(time.perf_counter()-t)*1000
        st.session_state['parking_result']=(rr,ms,method,kind,margin,hash(a.tobytes()),sign,json.dumps(layout,sort_keys=True))
    res=st.session_state.get('parking_result')
    if res and res[2:]==(method,kind,margin,hash(a.tobytes()),sign,json.dumps(layout,sort_keys=True)):
        rr,ms=res[:2]; counts={k:sum(x['pred']==k for x in rr) for k in (-1,0,1)}; out=ve_ket_qua(a,rr)
        total=len(rr)
        st.subheader('3. Kết quả phân tích bãi đỗ')
        k1,k2,k3,k4=st.columns(4)
        kpi_card(k1,'Tổng số ô',total,'100% vị trí ROI','#0284C7')
        kpi_card(k2,'Còn trống',counts[0],f'{counts[0]/total:.1%} sức chứa','#16A34A')
        kpi_card(k3,'Đã có xe',counts[1],f'{counts[1]/total:.1%} đã lấp đầy','#DC2626')
        kpi_card(k4,'Chưa chắc chắn',counts[-1],f'Xử lý trong {ms:.1f} ms','#D97706')

        st.write('')
        col_img,col_chart=st.columns([3,2])
        with col_img:
            with st.container(border=True):
                show(out,'Ảnh kết quả nhận diện – ID từng ô')
                if f is not None:
                    gt={s['id']:s['y'] for s in slots}; met=chi_so([dict(x,frame=f['id'],y=gt[x['id']]) for x in rr]) if any(v in (0,1) for v in gt.values()) else None
                    st.caption(f'Đối chiếu nhãn ảnh đang xem: Accuracy {met["accuracy"]:.1%}. Không phải đánh giá toàn tập.' if met else 'Ảnh không có nhãn trạng thái hợp lệ để đánh giá.')
        with col_chart:
            with st.container(border=True):
                st.markdown('**Thống kê trạng thái chỗ đỗ**')
                fig,ax=plt.subplots(figsize=(5,3.2))
                fig.patch.set_facecolor('#FFFFFF'); ax.set_facecolor('#FFFFFF')
                labels=['Trống','Có xe','Chưa chắc']
                vals=[counts[0],counts[1],counts[-1]]
                bar_colors=['#16A34A','#DC2626','#D97706']
                bars=ax.bar(labels,vals,color=bar_colors,width=0.55)
                ax.set_ylim(0,max(vals+[1])*1.2)
                ax.set_ylabel('Số ô'); ax.grid(axis='y',alpha=0.25,color='#CBD5E1'); ax.set_axisbelow(True)
                for b in bars:
                    h_val=b.get_height()
                    ax.text(b.get_x()+b.get_width()/2,h_val+0.3,f'{int(h_val)}',ha='center',va='bottom',fontsize=10,fontweight='bold',color='#0F172A')
                for s_name in ('top','right'): ax.spines[s_name].set_visible(False)
                fig.tight_layout(); st.pyplot(fig); plt.close(fig)

        with st.container(border=True):
            st.markdown('**Chi tiết từng vị trí đỗ xe**')
            loc=st.radio('Lọc trạng thái',['Tất cả','Trống','Có xe','Chưa chắc chắn'],horizontal=True)
            state_map={0:'🟢 Trống',1:'🔴 Có xe',-1:'🟡 Chưa chắc chắn'}
            plain_map={0:'Trống',1:'Có xe',-1:'Chưa chắc chắn'}
            df_raw=pd.DataFrame([{'ID':r['id'],'Trạng thái':plain_map[r['pred']],'Hiển thị':state_map[r['pred']],'Điểm quyết định':round(r['score'],4),'Khoảng cách tới ngưỡng':round(r['distance'],4)} for r in rr])
            df_view=df_raw if loc=='Tất cả' else df_raw[df_raw['Trạng thái']==loc]
            st.dataframe(df_view[['ID','Hiển thị','Điểm quyết định','Khoảng cách tới ngưỡng']].rename(columns={'Hiển thị':'Trạng thái'}),use_container_width=True,hide_index=True)

        with st.expander('🔬 Xem ROI và ảnh tiền xử lý'):
            i=st.selectbox('Ô cần xem',range(len(slots)),format_func=lambda i:slots[i]['id']); roi=cat_roi(a,slots[i]['poly']); cols=st.columns(2)
            with cols[0]: show(roi,'ROI chuẩn hóa 128 × 128')
            with cols[1]: st.image(tien_xu_ly(roi,m['mode']),caption='Ảnh xám/tiền xử lý')

        csv=df_raw.drop(columns=['Hiển thị']).to_csv(index=False).encode('utf-8-sig'); png=cv2.imencode('.png',out)[1].tobytes(); buf=io.BytesIO()
        with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z: z.writestr('ket_qua.png',png); z.writestr('thong_ke.csv',csv); z.writestr('so_do.json',json.dumps(layout,ensure_ascii=False)); z.writestr('thong_tin.json',json.dumps(dict(dataset=kind,method=m['name'],margin=margin,ms=ms)))
        c1,c2,c3=st.columns(3); c1.download_button('🖼️ Tải ảnh PNG',png,'ket_qua.png','image/png',use_container_width=True); c2.download_button('📄 Tải CSV',csv,'thong_ke.csv','text/csv',use_container_width=True); c3.download_button('📦 Tải ZIP kết quả',buf.getvalue(),'ket_qua.zip','application/zip',use_container_width=True)
except Exception as e: st.error(f'Không xử lý được: {e}')
