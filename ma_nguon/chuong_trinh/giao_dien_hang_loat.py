"""Trang Streamlit kiểm thử hàng loạt, không sửa mô hình/dữ liệu."""
import json
import cv2
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from ma_nguon.du_lieu import ma_hash,kiem_tra_manifest
from xu_ly_hang_loat import chay_hang_loat,anh_doi_chieu,csv_bytes,zip_ket_qua

NAMES={'hog_svm':'HOG + SVM'}
STATES={0:'Trống',1:'Có xe',-1:'Chưa xác định'}


def _kpi_card(col,label,value,sub='',accent='#0284C7'):
    col.markdown(f"""
    <div class="sp-kpi" style="border-left: 4px solid {accent};">
        <div class="sp-kpi-label">{label}</div>
        <div class="sp-kpi-val" style="color: {accent};">{value}</div>
        <div class="sp-kpi-sub">{sub}</div>
    </div>
    """,unsafe_allow_html=True)


def trang_hang_loat(mf,md,data,cfg,kind,load_model):
    st.header('📊 Kiểm thử và thống kê hàng loạt')
    st.caption('Dùng mô hình đã khóa, biên không chắc chắn = 0 như kiểm thử CMD. Không huấn luyện lại.')
    kiem_tra_manifest(data)
    with st.container(border=True):
        split=st.radio('Tập đánh giá',['test','validation','train'],horizontal=True,format_func=lambda s:{'test':'Test – kiểm thử','validation':'Validation – hiệu chỉnh','train':'Train – huấn luyện'}[s])
        if split!='test': st.warning('Kết quả này không phải kết quả Test độc lập.')
        cameras=sorted({f['camera'] for f in data['frames'] if f['split']==split})
        c_cam,c_n=st.columns(2)
        camera=c_cam.selectbox('Camera kiểm thử',['Tất cả']+cameras) if len(cameras)>1 else 'Tất cả'
        if len(cameras)<=1: c_cam.selectbox('Camera kiểm thử',['Tất cả'],disabled=True)
        all_frames=[f for f in data['frames'] if f['split']==split and (camera=='Tất cả' or f['camera']==camera)]
        if not all_frames: st.warning('Tập ảnh rỗng.'); return
        opts=sorted(set([n for n in (10,20,50,100) if n<len(all_frames)]+[len(all_frames)]))
        n=c_n.selectbox('Số ảnh cần chạy',opts,index=len(opts)-1,format_func=lambda n:f'Toàn bộ ({n} ảnh)' if n==len(all_frames) else f'{n} ảnh')
        methods=['hog_svm']
        frames=all_frames[:n]
        if n<len(all_frames): st.info('Chạy các ảnh đầu tiên theo thứ tự manifest, không chọn theo kết quả. Số liệu chỉ đại diện lượt này.')
        context=dict(dataset=kind,camera=camera,split=split,n_frames=n,total_frames=len(all_frames),margin=0,methods=methods,manifest_sha256=ma_hash(mf),models={k:cfg['models'][k]['sha256'] for k in methods})
        sig=json.dumps(context,sort_keys=True)
        a,b,c=st.columns(3); a.metric('Ảnh được chọn',n); b.metric('Lượt ROI',sum(len(f['slots']) for f in frames)); c.metric('Thuật toán','HOG + SVM')
        run_batch=st.button('🚀 Chạy kiểm thử hàng loạt',type='primary',disabled=not methods)
    if run_batch:
        st.session_state.pop('batch_result',None); st.session_state.pop('batch_zip',None)
        bar=st.progress(0.); msg=st.empty()
        def report(done,total,m,fid):
            bar.progress(done/total); msg.caption(f'{NAMES.get(m,m)} • {done}/{total} lượt ảnh • {fid}')
        models={}
        for k in methods:
            p=md/f'{k}.joblib'; h=ma_hash(p)
            if h!=cfg['models'][k]['sha256']: raise ValueError(f'Mô hình {k} không khớp SHA-256 đã khóa.')
            models[k]=load_model(str(p),h)
        result=chay_hang_loat(mf,frames,models,report)
        st.session_state['batch_result']=(sig,result)
        st.success(f'Đã xử lý {n}/{n} ảnh bằng HOG + SVM.')
    saved=st.session_state.get('batch_result')
    if not saved or saved[0]!=sig: return
    result=saved[1]; summary=pd.DataFrame(result['summary']); per=pd.DataFrame(result['per_image']); details=pd.DataFrame(result['details'])
    st.subheader('Kết quả thực nghiệm')
    main='hog_svm'
    m=summary[summary.method==main].iloc[0]
    def pct(v): return f'{v:.2%}' if pd.notna(v) else 'Không có'
    st.caption(f'{NAMES.get(main,main)} | {split.upper()} | {n} ảnh')
    k1,k2,k3,k4=st.columns(4)
    _kpi_card(k1,'Accuracy',pct(m.accuracy),f'{int(m.tp+m.tn):,}/{int(m.n_slots):,} ô đúng','#0284C7')
    _kpi_card(k2,'Macro F1',pct(m.macro_f1),'Trung bình 2 lớp','#16A34A')
    _kpi_card(k3,'Đúng toàn bộ bãi',pct(m.exact_slots),f'{int(m.n_frames_complete)}/{n} ảnh đủ nhãn','#0284C7')
    _kpi_card(k4,'MAE chỗ trống',f'{m.mae_free:.3f} ô' if pd.notna(m.mae_free) else 'Không có',f'{m.mean_ms:.2f} ms/ảnh','#D97706')
    st.write('')
    st.info('Accuracy tính trên các ô có nhãn 0/1. Đếm đúng và đúng toàn bộ bãi chỉ tính trên ảnh đủ nhãn. Không suy rộng kết quả sang camera khác.')
    fields={'accuracy':'Accuracy','precision':'Precision','recall':'Recall có xe','recall_trong':'Recall trống','f1':'F1','macro_f1':'Macro F1','exact_count':'Đếm đúng','exact_slots':'Đúng toàn bãi','mae_free':'MAE (ô)','mean_ms':'ms/ảnh'}
    tab=summary.set_index('method')[list(fields)].rename(columns=fields)
    tab.index=[NAMES.get(x,x) for x in tab.index]
    pcols=list(fields.values())[:8]
    display=tab.copy()
    for k in pcols: display[k]=display[k].map(pct)
    for k in list(fields.values())[8:]: display[k]=display[k].map(lambda v:f'{v:.3f}' if pd.notna(v) else 'Không có')
    st.dataframe(display,use_container_width=True)

    with st.container(border=True):
        fig, ax = plt.subplots(figsize=(12, 4.5))
        fig.patch.set_facecolor('#FFFFFF'); ax.set_facecolor('#FFFFFF')
        (tab[pcols].T * 100).plot(kind='bar', stacked=False, ax=ax, width=0.65, color='#0284C7')
        ax.set_ylim(0, 108)
        ax.set_ylabel('Tỷ lệ (%)')
        ax.set_xlabel('')
        ax.tick_params(axis='x', labelrotation=20)
        ax.grid(axis='y', alpha=0.25, color='#CBD5E1')
        ax.set_axisbelow(True)
        for s_name in ('top','right'): ax.spines[s_name].set_visible(False)
        ax.set_title('Biểu đồ chỉ số HOG + SVM (%)'); ax.get_legend().remove()
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    method=main
    v=summary[summary.method==method].iloc[0]
    sub=per[per.method==method].copy(); valid=details[(details.method==method)&details.y.isin([0,1])].copy(); valid['correct']=valid.y==valid.pred
    c_left,c_right=st.columns(2)
    with c_left:
        with st.container(border=True):
            st.subheader('Ma trận nhầm lẫn')
            mat=pd.DataFrame([[int(v.tn),int(v.fp),int(v.unknown_free)],[int(v.fn),int(v.tp),int(v.unknown_busy)]],index=['Thực tế: Trống','Thực tế: Có xe'],columns=['Dự đoán: Trống','Dự đoán: Có xe','Dự đoán: Chưa rõ'])
            st.dataframe(mat,use_container_width=True)
            st.caption('Nhãn thực tế chưa rõ không đưa vào ma trận.')
    with c_right:
        with st.container(border=True):
            st.subheader('Độ chính xác theo camera & thời tiết')
            by_camera=valid.groupby('camera').correct.agg(['size','sum','mean']).rename(columns={'size':'Ô đủ nhãn','sum':'Ô đúng','mean':'Accuracy'})
            by_camera['Accuracy']=by_camera['Accuracy'].map(pct); st.dataframe(by_camera,use_container_width=True)
            weather=valid.groupby('weather').correct.agg(['size','sum','mean']).rename(columns={'size':'Ô đủ nhãn','sum':'Ô đúng','mean':'Accuracy'})
            weather['Accuracy']=weather['Accuracy'].map(pct); st.dataframe(weather,use_container_width=True)

    valid['camera_slot']=valid['camera'].astype(str)+' / '+valid['id'].astype(str)
    by_slot=valid[~valid.correct].groupby('camera_slot').size().sort_values(ascending=False).rename('Số lỗi')
    if len(by_slot):
        with st.container(border=True):
            st.markdown('**Thống kê vị trí ô bị sai nhiều nhất**')
            st.bar_chart(by_slot,color='#DC2626')
    else: st.caption('Không có ô sai trong lượt này.')

    with st.container(border=True):
        st.subheader('Xem từng ảnh và trường hợp sai')
        filter_err=st.radio('Lọc ảnh',['Tất cả','Đúng toàn bộ','Có lỗi','Thiếu nhãn'],horizontal=True)
        view={'Tất cả':sub,'Đúng toàn bộ':sub[sub.complete & (sub.errors==0)],'Có lỗi':sub[sub.complete & (sub.errors>0)],'Thiếu nhãn':sub[~sub.complete]}[filter_err]
        view=view.sort_values(['errors','frame'],ascending=[False,True])
        st.dataframe(view.drop(columns=['method']),use_container_width=True,hide_index=True)
        if not view.empty:
            fids=view.frame.tolist(); selected=st.selectbox('Chọn ảnh đối chiếu',fids,format_func=lambda f:f'{f} | sai {int(view.loc[view.frame==f,"errors"].iloc[0])} ô')
            frame=next(f for f in frames if f['id']==selected)
            rows=[r for r in result['details'] if r['method']==method and r['frame']==selected]
            images=anh_doi_chieu(mf,frame,rows)
            for col,img,cap in zip(st.columns(3),images,['Ảnh gốc','Nhãn chuẩn','Dự đoán']): col.image(cv2.cvtColor(img,cv2.COLOR_BGR2RGB),caption=cap,use_container_width=True)
            df=pd.DataFrame([{'ID':r['id'],'Nhãn chuẩn':STATES.get(r['y'],'Không có nhãn'),'Dự đoán':STATES[r['pred']],'Đánh giá':('Không chấm' if r['y'] not in (0,1) else 'Đúng' if r['y']==r['pred'] else 'Sai'),'Điểm quyết định':r['score']} for r in rows]); st.dataframe(df,hide_index=True,use_container_width=True)

    st.subheader('Xuất kết quả lượt kiểm thử')
    a,b,c=st.columns(3)
    a.download_button('📄 Tải tổng hợp CSV',csv_bytes(result['summary']),'tong_hop.csv','text/csv',use_container_width=True)
    b.download_button('📄 Tải chi tiết từng ô',csv_bytes(result['details']),'chi_tiet.csv','text/csv',use_container_width=True)
    c.download_button('📄 Tải thống kê từng ảnh',csv_bytes(result['per_image']),'theo_anh.csv','text/csv',use_container_width=True)
    if st.button('📦 Tạo ZIP kết quả và toàn bộ ảnh'):
        with st.spinner('Đang tạo ZIP...'):
            st.session_state['batch_zip']=(sig,zip_ket_qua(result,context,dict(cfg,models={'hog_svm':cfg['models']['hog_svm']}),mf,frames))
    z=st.session_state.get('batch_zip')
    if z and z[0]==sig: st.download_button('⬇️ Tải ZIP kết quả',z[1],f'{kind}_{split}_{n}_anh.zip','application/zip')
