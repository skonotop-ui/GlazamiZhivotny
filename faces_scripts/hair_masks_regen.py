import cv2, numpy as np
import swap_faces as sf
BROW=[70,63,105,66,107,336,296,334,293,300,383]
def radial_expand(ov,k_top,k_side,k_bot):
    c=ov.mean(axis=0); Hf=ov[:,1].max()-ov[:,1].min(); out=[]
    for p in ov:
        dy=(p[1]-c[1])/(Hf/2)
        k=k_side+(k_top-k_side)*(-dy) if dy<0 else k_side+(k_bot-k_side)*dy
        out.append(c+(p-c)*k)
    return np.array(out)
def base_vars(im):
    pts=sf.landmarks(im); ov=sf.oval_points(pts).reshape(-1,2)
    x0,y0=ov.min(axis=0); x1,y1=ov.max(axis=0); Wf,Hf=x1-x0,y1-y0
    browy=min(pts[i][1] for i in BROW); chin=pts[152][1]
    return pts,ov,x0,y0,x1,y1,Wf,Hf,browy,chin
# ---- seat8 color mask (final params) ----
im8=cv2.imread('faces_input/11_woman_curly_grey.jpg')
pts,ov,x0,y0,x1,y1,Wf,Hf,browy,chin=base_vars(im8)
Hh,Ww=im8.shape[:2]
oval=np.zeros((Hh,Ww),np.uint8); cv2.fillPoly(oval,[ov.reshape(-1,1,2).astype(np.int32)],255)
oval_er=cv2.erode(oval,np.ones((11,11),np.uint8))
mx=im8.max(axis=2).astype(int); mn=im8.min(axis=2).astype(int); chroma=mx-mn
hsv=cv2.cvtColor(im8,cv2.COLOR_BGR2HSV); h,s,v=cv2.split(hsv)
exp=radial_expand(ov,1.95,1.80,1.12)
region=np.zeros((Hh,Ww),np.uint8); cv2.fillPoly(region,[exp.reshape(-1,1,2).astype(np.int32)],255)
haircol=(((chroma<42)&(v<238)&(v>25))).astype(np.uint8)*255
hair=np.minimum(region,haircol)
yy=np.arange(Hh)[:,None]
hair[((oval_er>0)&(yy>browy-Hf*0.03))]=0
hair[int(chin+Hf*0.02):,:]=0
ccol=np.zeros((Hh,Ww),bool); ccol[:,int(x0-Wf*0.04):int(x1+Wf*0.04)]=True
hair[((yy>chin-Hf*0.25)&ccol)]=0
for ei in (234,454):
    ex,ey=pts[ei]; cv2.ellipse(hair,(int(ex),int(ey)),(int(Wf*0.07),int(Hf*0.08)),0,0,360,0,-1)
hair=cv2.morphologyEx(hair,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
hair=cv2.morphologyEx(hair,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
n,lab,stats,_=cv2.connectedComponentsWithStats(hair,8)
oval_dil=cv2.dilate(oval,np.ones((25,25),np.uint8)); keep=np.zeros_like(hair)
for i in range(1,n):
    comp=(lab==i)
    if stats[i,cv2.CC_STAT_AREA]>600 and (comp&(oval_dil>0)).sum()>150: keep[comp]=255
cv2.imwrite('/tmp/hairmask5_crop8.png',keep); cv2.imwrite('faces_output/masks/hairmask_crop8.png',keep)
print("mask8 px",int((keep>0).sum()))
# ---- seat9 color mask (final) ----
im9=cv2.imread('faces_input/07_woman_redblonde_black.jpg')
pts,ov,x0,y0,x1,y1,Wf,Hf,browy,chin=base_vars(im9)
Hh,Ww=im9.shape[:2]
oval=np.zeros((Hh,Ww),np.uint8); cv2.fillPoly(oval,[ov.reshape(-1,1,2).astype(np.int32)],255)
oval_er=cv2.erode(oval,np.ones((11,11),np.uint8))
b,g,r=cv2.split(im9); hsv=cv2.cvtColor(im9,cv2.COLOR_BGR2HSV); h,s,v=cv2.split(hsv)
exp=radial_expand(ov,1.62,1.52,1.30)
region=np.zeros((Hh,Ww),np.uint8); cv2.fillPoly(region,[exp.reshape(-1,1,2).astype(np.int32)],255)
ybot=int(y1+Hf*0.52)
left=np.array([[x0-Wf*0.30,y0+Hf*0.12],[x0+Wf*0.10,y0+Hf*0.12],[x0+Wf*0.04,ybot-Hf*0.20],[x0-Wf*0.06,ybot]],np.int32)
right=np.array([[x1-Wf*0.10,y0+Hf*0.12],[x1+Wf*0.30,y0+Hf*0.12],[x1+Wf*0.06,ybot],[x1-Wf*0.04,ybot-Hf*0.20]],np.int32)
cv2.fillPoly(region,[left,right],255)
haircol=(((r.astype(int)-b.astype(int)>26)&(s>66)&(v<228))|((v>60)&(v<190)&(s>42)&(h<30)&((r.astype(int)-b.astype(int))>20))).astype(np.uint8)*255
hair=np.minimum(region,haircol); yy=np.arange(Hh)[:,None]
hair[((oval_er>0)&(yy>browy+Hf*0.01))]=0
center=np.zeros((Hh,Ww),bool); center[:,int(x0+Wf*0.18):int(x1-Wf*0.18)]=True
hair[((yy>chin-Hf*0.10)&center)]=0
for ei in (234,454):
    ex,ey=pts[ei]; cv2.ellipse(hair,(int(ex),int(ey)),(int(Wf*0.07),int(Hf*0.08)),0,0,360,0,-1)
hair=cv2.morphologyEx(hair,cv2.MORPH_CLOSE,np.ones((13,13),np.uint8))
hair=cv2.morphologyEx(hair,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
n,lab,stats,_=cv2.connectedComponentsWithStats(hair,8); keep=np.zeros_like(hair)
for i in range(1,n):
    comp=(lab==i)
    if stats[i,cv2.CC_STAT_AREA]>600 and (comp&(oval_dil>0)).sum()>150: keep[comp]=255
color9=keep
print("color9 px",int((color9>0).sum()))
# ---- seat9 solid expanded ----
cx,cy=int((x0+x1)/2), int(y0+Hf*0.30)
solid=np.zeros((Hh,Ww),np.uint8)
cv2.ellipse(solid,(cx,cy),(int(Wf*0.90),int(Hf*0.66)),0,0,360,255,-1)
left2=np.array([[x0-Wf*0.48,y0+Hf*0.10],[x0+Wf*0.10,y0+Hf*0.10],[x0+Wf*0.04,ybot],[x0-Wf*0.50,ybot]],np.int32)
right2=np.array([[x1-Wf*0.10,y0+Hf*0.10],[x1+Wf*0.48,y0+Hf*0.10],[x1+Wf*0.50,ybot],[x1-Wf*0.04,ybot]],np.int32)
cv2.fillPoly(solid,[left2,right2],255)
solid[((oval_er>0)&(yy>browy+Hf*0.01))]=0
center2=np.zeros((Hh,Ww),bool); center2[:,int(x0+Wf*0.16):int(x1-Wf*0.16)]=True
solid[((yy>chin-Hf*0.10)&center2)]=0
for ei in (234,454):
    ex,ey=pts[ei]; cv2.ellipse(solid,(int(ex),int(ey)),(int(Wf*0.07),int(Hf*0.08)),0,0,360,0,-1)
mf=solid.astype(np.float32); yfade0=ybot-int(Hf*0.18)
for yy_ in range(yfade0,ybot):
    mf[yy_,:]*=1.0-0.75*(yy_-yfade0)/max(1,(ybot-yfade0))
solid=np.clip(mf,0,255).astype(np.uint8)
solid=cv2.erode(solid,np.ones((3,3),np.uint8))
closed=cv2.morphologyEx(color9,cv2.MORPH_CLOSE,np.ones((25,25),np.uint8))
dil=cv2.dilate(closed,np.ones((41,41),np.uint8))
mask9=np.minimum(solid,dil)
cv2.imwrite('/tmp/hairmask8_crop9.png',mask9); cv2.imwrite('faces_output/masks/hairmask_crop9.png',mask9)
print("mask9 px>128",int((mask9>128).sum()))
